"""Score fixed validation-selected checkpoints on familiar and unseen conditions."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import generate, new_conditions, repeat, train_mixed as base


HERE = Path(__file__).resolve().parent
OUTPUT = repeat.RUN / "eval"
SCENARIOS = (*generate.SCENARIOS, *new_conditions.SCENARIOS)
OLD_NAMES = {"unet": "unet", "fast": "fast_unet", "evidence": "evidence_axial",
             "no_refinement": "no_refinement", "neither": "neither"}


def check_data(directory, scenarios):
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    if (manifest["snrs"] != list(generate.SNRS) or list(scenarios) != manifest["scenarios"]
            or manifest["samples_per_snr"] != generate.SAMPLES_PER_SNR):
        raise ValueError(f"Unexpected test configuration in {path}")
    for snr in generate.SNRS:
        source = directory / f"snr_{snr:+d}.npz"
        if base.file_sha256(source) != manifest["files"][source.name]:
            raise ValueError(f"Changed test file {source}")
    return base.file_sha256(path)


@torch.inference_mode()
def image_scores(model, threshold, noisy, clean, device):
    parts = []
    for start in range(0, len(noisy), base.BATCH_SIZE):
        batch = slice(start, start + base.BATCH_SIZE)
        inputs = torch.from_numpy(noisy[batch]).unsqueeze(1).to(device, torch.float32)
        logits = model(inputs).squeeze(1)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite predictions")
        predicted = (logits.sigmoid() > threshold).cpu().numpy()
        target = clean[batch].astype(bool)
        numerator = 2 * (predicted & target).sum(axis=(1, 2))
        denominator = predicted.sum(axis=(1, 2)) + target.sum(axis=(1, 2))
        parts.append(np.divide(numerator, denominator, out=np.ones(len(target)), where=denominator > 0))
    return np.concatenate(parts)


def score_data(directory, scenarios, model, threshold, device):
    groups = {name: [] for name in scenarios}
    for snr in generate.SNRS:
        with np.load(directory / f"snr_{snr:+d}.npz", allow_pickle=False) as data:
            for name in scenarios:
                groups[name].append(image_scores(model, threshold, data[name + "_noisy"],
                                                data[name + "_clean"], device))
    return {name: np.stack(rows) for name, rows in groups.items()}


def existing_scores(name, digest, data_hash):
    report = json.loads((base.RUN / "mixed_evaluation.json").read_text())
    key = OLD_NAMES[name]
    if report["data_manifest_sha256"] != data_hash or report["models"][key]["sha256"] != digest:
        raise ValueError("Historical test or model changed")
    with np.load(base.RUN / report["per_image_f1"], allow_pickle=False) as data:
        result = {s: data[f"{s}_{key}"] for s in generate.SCENARIOS}
    for scenario, values in result.items():
        rows = report["scenarios"][scenario]["models"][key]["per_snr"]
        expected = [rows[str(snr)]["macro"]["f1"] for snr in generate.SNRS]
        np.testing.assert_allclose(values.mean(axis=1), expected, atol=1e-12, rtol=0)
    return result


def evaluate(seed, name, device, hashes):
    run = repeat.model_directory(seed, name)
    summary = json.loads((run / "summary.json").read_text())
    deployed = name == "fast"
    path = run / ("deploy.pt" if deployed else "best.pt")
    digest = base.file_sha256(path)
    config = summary["config"]
    if (digest != summary["deploy_sha256" if deployed else "best_sha256"]
            or config["seed"] != seed or config["model"] != name
            or config["data_manifest_sha256"] != hashes["training"]
            or len(summary["history"]) != base.EPOCHS):
        raise ValueError(f"Inconsistent training record: {run}")
    metadata = dict(seed=seed, model=name, weights=digest, data=hashes,
                    epoch=summary["best_epoch"], threshold=summary["threshold"])
    file = OUTPUT / f"{seed}_{name}.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as saved:
            if json.loads(saved["metadata"].item()) != metadata:
                raise ValueError(f"Stale scores at {file}")
            return {s: saved[s] for s in SCENARIOS}

    print(f"Scoring {seed} {name}", flush=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["config"] != config or checkpoint["epoch"] != metadata["epoch"]
            or checkpoint["threshold"] != metadata["threshold"]):
        raise ValueError(f"Checkpoint selection mismatch: {path}")
    model = repeat.make_model(name, deploy=deployed)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    threshold = metadata["threshold"]
    if seed == 42 and name in OLD_NAMES:
        scores = existing_scores(name, digest, hashes["familiar"])
    else:
        scores = score_data(generate.DEFAULT_OUTPUT, generate.SCENARIOS, model, threshold, device)
    scores.update(score_data(new_conditions.DEFAULT_OUTPUT, new_conditions.SCENARIOS,
                             model, threshold, device))
    temporary = file.with_suffix(".tmp")
    with temporary.open("wb") as out:
        np.savez_compressed(out, metadata=json.dumps(metadata), **scores)
    temporary.replace(file)
    print("  ".join(f"{key}={value.mean():.4f}" for key, value in scores.items()), flush=True)
    return scores


def write_table(results, destination):
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["seed", "model", "scenario", "snr_db", "images", "f1"])
        for (seed, name), scores in sorted(results.items()):
            for scenario, values in scores.items():
                if (values.shape != (len(generate.SNRS), generate.SAMPLES_PER_SNR)
                        or not np.all((0 <= values) & (values <= 1))):
                    raise ValueError(f"Invalid F1 values for {seed}/{name}/{scenario}")
                for snr, group in zip(generate.SNRS, values):
                    writer.writerow([seed, name, scenario, snr, len(group), group.mean()])
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--watch", action="store_true", help="Score each model as training finishes")
    args = parser.parse_args()
    device = base.choose_device(args.device)
    torch.set_num_threads(4)
    base.seed_everything(42)
    if device.type == "cuda" and torch.version.hip:
        base.enable_native_batchnorm()
    hashes = dict(training=base.file_sha256(base.RUN / "mixed_data/manifest.json"),
                  familiar=check_data(generate.DEFAULT_OUTPUT, generate.SCENARIOS),
                  unseen=check_data(new_conditions.DEFAULT_OUTPUT, new_conditions.SCENARIOS))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pending = [(seed, name) for seed in repeat.SEEDS for name in repeat.MODELS]
    results = {}
    deadline = time.monotonic() + 36 * 3600
    while pending:
        for seed, name in pending.copy():
            if not (repeat.model_directory(seed, name) / "summary.json").exists():
                continue
            results[seed, name] = evaluate(seed, name, device, hashes)
            pending.remove((seed, name))
            write_table(results, OUTPUT / "progress.csv")
            print(f"Completed {len(results)} of {len(results) + len(pending)}", flush=True)
        if pending:
            if not args.watch or time.monotonic() >= deadline:
                raise RuntimeError(f"Missing finished training runs: {pending}")
            time.sleep(30)
    write_table(results, HERE / "followup_scores.csv")
    print("All repeat evaluations finished.", flush=True)


if __name__ == "__main__":
    main()
