"""Train both architectures on the varied-width data with the original budget."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.channel_activity import train_mixed as base
from experiments.channel_activity.repeat import SEEDS
from . import prepare


RUN = base.ROOT / "runs/bandwidth"
MODELS = ("fast", "unet")
SIZES = {"train": 62400, "val": 20800}


def load_split(directory, manifest, split, device):
    count = SIZES[split]
    if manifest["splits"][split]["samples"] != count:
        raise ValueError(f"Wrong {split} budget")
    data = {}
    for kind in ("noisy", "clean"):
        path = directory / f"{split}_{kind}.npy"
        if base.file_sha256(path) != manifest["files"][path.name]:
            raise ValueError(f"Data changed in {path}")
        array = np.load(path, allow_pickle=False)
        if array.shape != (count, 50, 100) or array.dtype != np.uint8 or array.max() > 1:
            raise ValueError(f"Expected binary uint8 images in {path}")
        data[kind] = torch.from_numpy(array).to(device)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    device = base.choose_device(args.device)
    torch.set_num_threads(4)
    if device.type == "cuda" and torch.version.hip:
        base.enable_native_batchnorm()

    data = RUN / "data"
    path = data / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest["widths"] != list(prepare.WIDTHS)
            or manifest["preparation_sha256"] != base.file_sha256(Path(prepare.__file__))
            or manifest["generator_sha256"] != base.file_sha256(base.ROOT / manifest["generator"])):
        raise ValueError("The data manifest does not match the generator")
    sources = [Path(__file__), Path(base.__file__), *(
        base.ROOT / "UNet" / filename for filename in
        ("experiment.py", "f1_metrics.py", "model.py", "fast_model.py", "native_backend.py")
    )]
    config = dict(
        widths=manifest["widths"], epochs=base.EPOCHS, batch_size=base.BATCH_SIZE,
        optimizer="Adam", lr=.001, precision="float32", loss="BCE + soft Dice",
        train_images=SIZES["train"], validation_images=SIZES["val"],
        selection="minimum validation loss, then maximum validation mean per-image F1",
        torch_version=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        data_manifest_sha256=base.file_sha256(path),
        sources={p.relative_to(base.ROOT).as_posix(): base.file_sha256(p) for p in sources},
    )
    print(f"Loading varied-width data on {config['device']}", flush=True)
    train = load_split(data, manifest, "train", device)
    val = load_split(data, manifest, "val", device)
    for seed in args.seeds:
        for name in args.models:
            print(f"Training seed {seed}, {name}", flush=True)
            base.run_model(name, train, val, dict(config, seed=seed, model=name),
                           RUN / "models" / str(seed) / name, device)
    print("Finished requested training runs.", flush=True)


if __name__ == "__main__":
    main()
