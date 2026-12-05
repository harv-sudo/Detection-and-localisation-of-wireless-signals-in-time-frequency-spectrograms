"""Score saved centre-trained or mixed-trained models on the same channel-activity test."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baseline_recreation.matched_experiment import boxes_to_masks
from UNet.deployment import load_deployed_model
from UNet.experiment import (
    SegmentationMetrics, choose_device, file_sha256, positive_int, seed_everything, write_json,
)
from UNet.native_backend import enable_native_batchnorm
from UNet.speed_benchmark import load_benchmark_model


RUNS = {
    "unet": "unet_bn_native_seed42",
    "evidence_axial": "evidence_axial_seed42",
    "fast_unet": "fast_unet_b8_seed42",
    "fcnn": "fcnn_matched_seed42",
}
MIXED = {"unet": "unet", "evidence_axial": "evidence", "fast_unet": "fast", "fcnn": "fcnn",
         "no_evidence": "no_evidence", "no_refinement": "no_refinement", "neither": "neither"}
SCENARIOS = ("centre", "left", "right", "all")
# Occupied columns within each 33-column channel block (guard columns excluded).
BANDS = {"left": slice(1, 32), "centre": slice(34, 65), "right": slice(67, 98)}


def load_models(device):
    models, metadata = {}, {}
    for name, dirname in RUNS.items():
        directory = ROOT / "runs" / dirname
        model, checkpoint = load_benchmark_model(directory)
        if checkpoint["config"]["model"] != name:
            raise ValueError(f"Unexpected architecture in {directory}")
        deployed = name == "fast_unet"
        report_file = "deployment_evaluation.json" if deployed else "evaluation.json"
        report = json.loads((directory / report_file).read_text())
        best_hash = file_sha256(directory / "best.pt")
        threshold = checkpoint.get("threshold")
        filename = "deploy.pt" if deployed else "best.pt"
        weight_hash = best_hash
        if deployed:
            model, threshold = load_deployed_model(directory / filename)
            weight_hash = file_sha256(directory / filename)
            if (report["deployment_sha256"] != weight_hash
                    or report["source_checkpoint_sha256"] != best_hash
                    or checkpoint["threshold"] != threshold):
                raise ValueError("FastUNet export and original checkpoint do not match")
        if (report.get("threshold") != threshold or report["epoch"] != checkpoint["epoch"]
                or report["manifest_sha256"] != checkpoint["manifest_sha256"]
                or report.get("checkpoint_sha256", best_hash) != best_hash):
            raise ValueError(f"Checkpoint differs from the standardized evaluation for {name}")
        models[name] = model.to(device).eval()
        metadata[name] = dict(
            checkpoint=f"runs/{dirname}/{filename}", sha256=weight_hash, epoch=checkpoint["epoch"],
            threshold=threshold, architecture_check=checkpoint["benchmark_source_check"],
            original_test_macro_f1=report["overall"]["macro"]["f1"],
            parameters=sum(p.numel() for p in model.parameters()),
        )
    return models, metadata


def load_mixed_models(device, directory, subset):
    from experiments.channel_activity.train_mixed import make_model

    models, metadata = {}, {}
    for name in subset:
        variant = MIXED[name]
        deployed = variant == "fast"
        run = directory / variant
        path = run / ("deploy.pt" if deployed else "best.pt")
        summary = json.loads((run / "summary.json").read_text())
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        digest = file_sha256(path)
        config = checkpoint["config"]
        if (digest != summary["deploy_sha256" if deployed else "best_sha256"]
                or summary["config"] != config or config["model"] != variant
                or summary["threshold"] != checkpoint["threshold"]
                or summary["best_epoch"] != checkpoint["epoch"]):
            raise ValueError(f"Saved training summary and checkpoint disagree for {variant}")
        model = make_model(variant, deploy=deployed)
        model.load_state_dict(checkpoint["model_state_dict"])
        if sum(p.numel() for p in model.parameters()) != checkpoint["parameters"]:
            raise ValueError(f"Model size differs for {variant}")
        if name == "fcnn":
            model = torch.nn.Sequential(torch.nn.Flatten(1), model)
        models[name] = model.to(device).eval()
        metadata[name] = dict(
            checkpoint=str(path), sha256=digest, threshold=checkpoint["threshold"],
            epoch=checkpoint["epoch"], parameters=checkpoint["parameters"],
            training_data_manifest_sha256=config["data_manifest_sha256"],
        )
    return models, metadata


class Results:
    def __init__(self):
        self.metrics = SegmentationMetrics()
        self.image_f1 = []
        self.centre_fp = self.centre_negatives = 0
        self.band_counts = {band: [0, 0] for band in BANDS}

    def update(self, predictions, truth):
        overlap = predictions & truth
        tp = overlap.sum(axis=(1, 2))
        fp = predictions.sum(axis=(1, 2)) - tp
        fn = truth.sum(axis=(1, 2)) - tp
        for counts in zip(tp.tolist(), fp.tolist(), fn.tolist()):
            self.metrics.add(*counts)
        denominator = 2 * tp + fp + fn
        self.image_f1.extend(np.divide(2 * tp, denominator, out=np.ones(len(tp)),
                                       where=denominator > 0))
        for name, band in BANDS.items():
            predicted_correctly = int(overlap[:, :, band].sum())
            positives = int(truth[:, :, band].sum())
            self.band_counts[name][0] += predicted_correctly
            self.band_counts[name][1] += positives
            if name == "centre":
                self.centre_fp += int(predictions[:, :, band].sum()) - predicted_correctly
                self.centre_negatives += truth[:, :, band].size - positives

    def merge(self, other):
        for key in ("samples", "tp", "fp", "fn", "empty_targets"):
            setattr(self.metrics, key, getattr(self.metrics, key) + getattr(other.metrics, key))
        for key, value in other.metrics.sums.items():
            self.metrics.sums[key] += value
        self.centre_fp += other.centre_fp
        self.centre_negatives += other.centre_negatives
        for key, (tp, positives) in other.band_counts.items():
            self.band_counts[key][0] += tp
            self.band_counts[key][1] += positives

    def report(self):
        return {
            **self.metrics.result(),
            "centre_false_positive_rate": self.centre_fp / self.centre_negatives
            if self.centre_negatives else None,
            "centre_fp": self.centre_fp,
            "centre_negative_pixels": self.centre_negatives,
            "band_pixel_recall": {
                name: tp / positives if positives else None
                for name, (tp, positives) in self.band_counts.items()
            },
        }


@torch.inference_mode()
def evaluate(data_dir, output, device, batch_size, threads, mixed_dir=None, subset=None):
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if set(manifest["scenarios"]) != set(SCENARIOS):
        raise ValueError("Expected the centre, left, right and all-three scenarios")
    torch.set_num_threads(threads)
    seed_everything(42)
    if device.type == "cuda" and torch.version.hip:
        enable_native_batchnorm()
    models, metadata = (load_models(device) if mixed_dir is None
                        else load_mixed_models(device, mixed_dir, subset or list(MIXED)))
    overall = {scene: {model: Results() for model in models} for scene in SCENARIOS}
    results = {scene: {"models": {name: {"per_snr": {}} for name in models}}
               for scene in SCENARIOS}
    image_f1 = {f"{scene}_{name}": [] for scene in SCENARIOS for name in models}
    start = time.monotonic()
    for snr in manifest["snrs"]:
        path = data_dir / f"snr_{snr:+d}.npz"
        if file_sha256(path) != manifest["files"][path.name]:
            raise ValueError(f"Generated data changed: {path}")
        with np.load(path, allow_pickle=False) as arrays:
            for scene in SCENARIOS:
                noisy, clean = arrays[f"{scene}_noisy"], arrays[f"{scene}_clean"]
                expected = (manifest["samples_per_snr"], 50, 100)
                if noisy.shape != expected or clean.shape != expected:
                    raise ValueError(f"Unexpected spectrogram shape: {path}, {scene}")
                if noisy.max() > 1 or clean.max() > 1 or noisy.min() < 0 or clean.min() < 0:
                    raise ValueError(f"Non-binary data: {path}, {scene}")
                metrics = {name: Results() for name in models}
                for index in range(0, len(noisy), batch_size):
                    batch = slice(index, index + batch_size)
                    inputs = torch.from_numpy(noisy[batch]).unsqueeze(1).to(device, torch.float32)
                    truth = clean[batch].astype(bool)
                    for name, model in models.items():
                        values = model(inputs)
                        if name == "fcnn":
                            predictions = boxes_to_masks(values)
                        else:
                            if not torch.isfinite(values).all():
                                raise FloatingPointError(f"Non-finite {name} logits: {path}, {scene}")
                            predictions = (values.sigmoid() > metadata[name]["threshold"]).squeeze(1)
                        metrics[name].update(predictions.cpu().numpy(), truth)
                for name, accumulator in metrics.items():
                    overall[scene][name].merge(accumulator)
                    results[scene]["models"][name]["per_snr"][str(snr)] = accumulator.report()
                    image_f1[f"{scene}_{name}"].append(accumulator.image_f1)
        print(f"Scored {snr:+d} dB on four scenarios ({time.monotonic()-start:.0f}s)", flush=True)
    for scene in SCENARIOS:
        for name in models:
            results[scene]["models"][name]["overall"] = overall[scene][name].report()
    report = dict(
        models=metadata, seed=manifest["seed"], samples_per_snr=manifest["samples_per_snr"],
        snrs=manifest["snrs"], data_manifest_sha256=file_sha256(manifest_path),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        torch_version=str(torch.__version__), batch_size=batch_size, threads=threads,
        evaluator_sha256=file_sha256(Path(__file__)), training_layout="mixed" if mixed_dir else "centre",
        scoring="Mean per-image pixel F1/IoU/precision/recall; both masks empty score 1. "
                "FCNN uses the standardized rounded-box decoder. Segmentation thresholds are frozen.",
        scenarios=results,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    scores_path = output.with_name(output.stem + "_image_f1.npz")
    np.savez_compressed(scores_path, snrs=np.asarray(manifest["snrs"]),
                        **{key: np.asarray(values, dtype=np.float64)
                           for key, values in image_f1.items()})
    report["per_image_f1"] = scores_path.name
    write_json(output, report)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "runs/channel_activity/data")
    parser.add_argument("--mixed-models", type=Path, help="Folder containing mixed-training checkpoints")
    parser.add_argument("--mixed-subset", nargs="+", choices=MIXED, help="Score selected mixed models only")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--threads", type=positive_int, default=4)
    args = parser.parse_args()
    if args.mixed_subset and (not args.mixed_models or not args.output):
        parser.error("--mixed-subset requires --mixed-models and its own --output filename")
    filename = "mixed_evaluation.json" if args.mixed_models else "frozen_evaluation.json"
    output = args.output or ROOT / "runs/channel_activity" / filename
    evaluate(args.data_dir, output, choose_device(args.device), args.batch_size, args.threads,
             args.mixed_models, args.mixed_subset)
