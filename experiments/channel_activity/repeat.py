"""Repeat the mixed-layout experiment and isolate the two evidence directions."""

import argparse
import json
from pathlib import Path

import torch

from . import train_mixed as base
from UNet.structured_model import EvidenceAxialNet


RUN = base.ROOT / "runs/channel_followup"
SEEDS = (42, 43, 44)
MODELS = ("unet", "fast", "evidence", "no_refinement", "neither", "time_only", "frequency_only")
NEW = ("time_only", "frequency_only")


class TimeEvidence(EvidenceAxialNet):
    FREQUENCY_SPANS = ()


class FrequencyEvidence(EvidenceAxialNet):
    TIME_SPANS = ()


def make_model(name, deploy=False):
    if name == "time_only":
        return TimeEvidence(use_refinement=False)
    if name == "frequency_only":
        return FrequencyEvidence(use_refinement=False)
    return base.make_model(name, deploy=deploy)


def model_directory(seed, name):
    if seed == 42 and name not in NEW:
        return base.RUN / "mixed_models" / name
    return RUN / "models" / str(seed) / name


def settings(device):
    reference = json.loads((model_directory(42, "evidence") / "summary.json").read_text())
    config = reference["config"].copy()
    data = base.RUN / "mixed_data"
    if base.file_sha256(data / "manifest.json") != config["data_manifest_sha256"]:
        raise ValueError("Training manifest differs from seed 42")
    for filename, digest in json.loads((data / "manifest.json").read_text())["files"].items():
        if base.file_sha256(data / filename) != digest:
            raise ValueError(f"Training array changed: {filename}")
    sources = dict(config["sources"])
    trainer = Path(base.__file__).relative_to(base.ROOT).as_posix()
    for filename, digest in sources.items():
        if filename != trainer and base.file_sha256(base.ROOT / filename) != digest:
            raise ValueError(f"Reference model or scoring source changed: {filename}")
    sources[trainer] = base.file_sha256(Path(base.__file__))
    sources[Path(__file__).relative_to(base.ROOT).as_posix()] = base.file_sha256(Path(__file__))
    config.update(sources=sources, torch_version=str(torch.__version__),
                  device=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    device = base.choose_device(args.device)
    torch.set_num_threads(4)
    if device.type == "cuda" and torch.version.hip:
        base.enable_native_batchnorm()
    config = settings(device)
    train = base.load_split(base.RUN / "mixed_data", "train", 62400, device)
    val = base.load_split(base.RUN / "mixed_data", "val", 20800, device)
    for seed in SEEDS:
        for name in (NEW if seed == 42 else MODELS):
            print(f"Training seed {seed}, {name}", flush=True)
            base.run_model(name, train, val, dict(config, seed=seed, model=name),
                           model_directory(seed, name), device, model_factory=make_model)
    print("All repeat training runs finished.", flush=True)


if __name__ == "__main__":
    main()
