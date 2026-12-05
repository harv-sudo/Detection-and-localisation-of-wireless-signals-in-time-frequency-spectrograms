"""Train matched-budget models on fresh, balanced channel configurations.

Run from the repository root with python -m experiments.channel_activity.train_mixed.
Only training and validation arrays are opened here. The test pass is separate.
"""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import mse_loss

from baseline_recreation.model import DLANNBaseline
from UNet.experiment import (
    bce_dice_loss, choose_device, file_sha256, save_checkpoint, seed_everything, write_json,
)
from UNet.f1_metrics import threshold_counts
from UNet.fast_model import FastUNet
from UNet.model import UNet
from UNet.native_backend import enable_native_batchnorm
from UNet.structured_model import EvidenceAxialNet


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/channel_activity"
MODELS = ("fcnn", "fast", "unet", "evidence", "no_evidence", "no_refinement", "neither")
THRESHOLDS = [i / 100 for i in range(5, 100, 5)]
BATCH_SIZE, EPOCHS, SEED = 64, 8, 42


def make_model(name, deploy=False):
    if name == "fcnn":
        return DLANNBaseline()
    if name == "unet":
        return UNet()
    if name == "fast":
        return FastUNet(base_channels=8, deploy=deploy)
    if name not in MODELS:
        raise ValueError(f"Unknown architecture {name}")
    return EvidenceAxialNet(
        base_channels=16, refinement_steps=3,
        use_evidence=name not in ("no_evidence", "neither"),
        use_refinement=name not in ("no_refinement", "neither"),
    )


def load_split(directory, split, count, device):
    result = {}
    for kind in ("noisy", "clean", "boxes"):
        values = np.load(directory / f"{split}_{kind}.npy", allow_pickle=False)
        shape = (count, 80) if kind == "boxes" else (count, 50, 100)
        dtype = np.float32 if kind == "boxes" else np.uint8
        if values.shape != shape or values.dtype != dtype:
            raise ValueError(f"Unexpected shape or dtype for {split}/{kind}")
        result[kind] = torch.from_numpy(values).to(device)
    return result


def batches(data, name, order):
    for selected in order.split(BATCH_SIZE):
        images = data["noisy"][selected].float()
        if name == "fcnn":
            yield images.flatten(1), data["boxes"][selected]
        else:
            yield images.unsqueeze(1), data["clean"][selected].unsqueeze(1).float()


@torch.inference_mode()
def validation_loss(model, data, order, name, loss_function):
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=order.device)
    for inputs, target in batches(data, name, order):
        total += loss_function(model(inputs), target) * len(inputs)
    return total.item() / len(order)


@torch.inference_mode()
def select_threshold(model, data, order, name):
    model.eval()
    totals = torch.zeros(len(THRESHOLDS), dtype=torch.float64, device=order.device)
    for inputs, target in batches(data, name, order):
        tp, fp, fn = threshold_counts(model(inputs).sigmoid(), target, THRESHOLDS).unbind(-1)
        denom = 2 * tp + fp + fn
        totals += torch.where(denom > 0, (2 * tp).double() / denom.clamp_min(1), 1.0).sum(1)
    sweep = (totals / len(order)).tolist()
    index = max(range(len(sweep)), key=lambda i: (
        sweep[i], -abs(THRESHOLDS[i] - .5), -THRESHOLDS[i]
    ))
    return THRESHOLDS[index], dict(zip(map(str, THRESHOLDS), sweep))


def run_model(name, train, val, config, directory, device, model_factory=make_model):
    directory.mkdir(parents=True, exist_ok=True)
    completion = directory / "summary.json"
    if completion.exists():
        saved = json.loads(completion.read_text())
        if (saved["config"] != config or saved["best_sha256"] != file_sha256(directory / "best.pt")
                or (name == "fast" and saved["deploy_sha256"] != file_sha256(directory / "deploy.pt"))):
            raise ValueError(f"Existing run differs in {directory}")
        print(f"Verified finished {name}", flush=True)
        return

    seed_everything(config["seed"])
    model = model_factory(name).to(device)
    loss_function = mse_loss if name == "fcnn" else bce_dice_loss
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    val_order = torch.arange(len(val["noisy"]), device=device)
    shuffle = torch.Generator().manual_seed(config["seed"])
    history = []
    best = None
    state_path = directory / "latest.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(f"Existing training configuration differs in {directory}")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        best, history = state["best"], state["history"]
        shuffle.set_state(state["shuffle_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["gpu_rng"], device)
        del state
    for epoch in range(len(history) + 1, EPOCHS + 1):
        model.train()
        start = time.perf_counter()
        train_order = torch.randperm(len(train["noisy"]), generator=shuffle).to(device)
        total = torch.zeros((), dtype=torch.float64, device=device)
        for inputs, target in batches(train, name, train_order):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(inputs), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(inputs)
        train_loss = total.item() / len(train_order)
        val_loss = validation_loss(model, val, val_order, name, loss_function)
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            raise FloatingPointError(f"Non-finite loss on {name}, epoch {epoch}")
        if best is None or val_loss < best["validation_loss"]:
            best = dict(epoch=epoch, validation_loss=val_loss,
                        model_state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss,
                            seconds=time.perf_counter() - start))
        save_checkpoint(state_path, dict(
            config=config, model_state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
            best=best, history=history, cpu_rng=torch.get_rng_state(), shuffle_rng=shuffle.get_state(),
            gpu_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        ))
        print(f"{name} {epoch}/{EPOCHS}  train={train_loss:.6f}  val={val_loss:.6f}"
              f"  {history[-1]['seconds']:.1f}s", flush=True)

    model.load_state_dict(best["model_state_dict"])
    model.eval()
    # Epoch selection depends only on validation loss. Sweeping the winning epoch
    # gives the same threshold as sweeping each epoch, with fewer forward passes.
    threshold, sweep = (None, {}) if name == "fcnn" else select_threshold(model, val, val_order, name)
    parameters = sum(p.numel() for p in model.parameters())
    checkpoint = dict(**best, threshold=threshold, parameters=parameters, config=config)
    save_checkpoint(directory / "best.pt", checkpoint)
    summary = dict(config=config, history=history, best_epoch=best["epoch"],
                   validation_loss=best["validation_loss"], threshold=threshold,
                   validation_f1_by_threshold=sweep, parameters=parameters,
                   best_sha256=file_sha256(directory / "best.pt"))
    if name == "fast":
        deployed = model.to_deploy().eval()
        with torch.inference_mode():
            probe, _ = next(batches(val, name, val_order))
            torch.testing.assert_close(deployed(probe), model(probe), atol=1e-4, rtol=1e-4)
        save_checkpoint(directory / "deploy.pt", {**checkpoint, "model_state_dict": deployed.state_dict(),
                                                 "parameters": sum(p.numel() for p in deployed.parameters())})
        summary["deploy_sha256"] = file_sha256(directory / "deploy.pt")
    write_json(completion, summary)
    print(f"Saved {name}: epoch {best['epoch']}, threshold {threshold}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-dir", type=Path, default=RUN / "mixed_data")
    parser.add_argument("--output", type=Path, default=RUN / "mixed_models")
    args = parser.parse_args()
    device = choose_device(args.device)
    torch.set_num_threads(4)
    if device.type == "cuda" and torch.version.hip:
        enable_native_batchnorm()
    train = load_split(args.data_dir, "train", 62400, device)
    val = load_split(args.data_dir, "val", 20800, device)
    sources = [Path(__file__), ROOT / "UNet/experiment.py", ROOT / "UNet/f1_metrics.py",
               ROOT / "UNet/model.py", ROOT / "UNet/structured_model.py", ROOT / "UNet/fast_model.py",
               ROOT / "UNet/native_backend.py", ROOT / "baseline_recreation/model.py"]
    settings = dict(seed=SEED, epochs=EPOCHS, batch_size=BATCH_SIZE, optimizer="Adam", lr=.001,
                    train_images=62400, validation_images=20800, precision="float32",
                    selection="minimum validation loss; then maximum validation mean per-image F1",
                    torch_version=str(torch.__version__),
                    device=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    data_manifest_sha256=file_sha256(args.data_dir / "manifest.json"),
                    sources={p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sources})
    for name in args.models:
        run_model(name, train, val, {**settings, "model": name}, args.output / name, device)


if __name__ == "__main__":
    main()
