"""Prepare balanced variable-width masks and observations for training and validation.

Run from the repository root with python -m experiments.bandwidth.prepare.
"""

import argparse
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.channel_activity import generate as gen


DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "runs/bandwidth/data"
WIDTHS = (13, 19, 25, 31)
SPLITS = {"train": (2026120401, 150), "val": (2026120402, 50)}
ENABLED = {"centre": (1,), "left": (0,), "right": (2,), "all": (0, 1, 2)}


def generate_cell(snr, scenario, width, seed, count):
    """Return (noisy, clean) uint8 masks for one SNR, layout and width."""
    if snr not in gen.SNRS or scenario not in ENABLED or count < 1:
        raise ValueError("Unknown SNR or layout, or nonpositive sample count")
    if not 1 <= width <= min(b.stop - b.start for b in gen.BANDS):
        raise ValueError("Width must fit within each channel footprint")
    stream = np.random.SeedSequence([seed, snr - gen.SNRS[0], gen.SCENARIOS.index(scenario), width])
    placement, noise, *schedules = map(np.random.default_rng, stream.spawn(5))
    clean = np.zeros((count, gen.HEIGHT, gen.WIDTH), dtype=np.uint8)
    for index in ENABLED[scenario]:
        band = gen.BANDS[index]
        # Each band's start stays fixed through all bursts in one image.
        start = placement.integers(band.start, band.stop - width + 1, size=(count, 1))
        bins = np.arange(band.start, band.stop)
        occupied = (start <= bins) & (bins < start + width)
        rows = gen.activity(schedules[index], count)
        clean[:, :, band] = rows[:, :, None] * occupied[:, None, :]
    draws = noise.random(clean.shape)
    noisy = np.where(clean, draws >= 1 - gen.detection_probability(snr), draws < gen.PFA)
    return noisy.astype(np.uint8), clean


def check_masks(clean, scenario, width):
    """Check exact contiguous footprints, fixed across bursts, and empty guard bins."""
    seen = np.zeros(gen.WIDTH, dtype=bool)
    for index in ENABLED[scenario]:
        band = gen.BANDS[index]
        seen[band] = True
        block = clean[:, :, band]
        footprint = block.any(axis=1)
        first = footprint.argmax(axis=1)[:, None]
        bins = np.arange(footprint.shape[1])
        expected = (first <= bins) & (bins < first + width)
        if (np.any(footprint.sum(axis=1) != width)
                or not np.array_equal(footprint, expected)
                or not np.array_equal(block, block.any(axis=2, keepdims=True) & expected[:, None, :])):
            raise ValueError(f"Invalid {scenario} mask for width {width}")
    if clean[:, :, ~seen].any():
        raise ValueError("Activity outside the enabled bands")


def write_split(stage, split, seed, count):
    total = len(gen.SNRS) * len(gen.SCENARIOS) * len(WIDTHS) * count
    arrays = {
        kind: np.lib.format.open_memmap(
            stage / f"{split}_{kind}.npy", mode="w+", dtype=np.uint8,
            shape=(total, gen.HEIGHT, gen.WIDTH),
        )
        for kind in ("noisy", "clean")
    }
    for i, (snr, scenario, width) in enumerate(product(gen.SNRS, gen.SCENARIOS, WIDTHS)):
        rows = slice(i * count, (i + 1) * count)
        noisy, clean = generate_cell(snr, scenario, width, seed, count)
        check_masks(clean, scenario, width)
        arrays["noisy"][rows] = noisy
        arrays["clean"][rows] = clean
    for array in arrays.values():
        array.flush()
    print(f"Prepared and checked {total:,} {split} images", flush=True)


def prepare(output=DEFAULT_OUTPUT):
    output = Path(output)
    files = [f"{split}_{kind}.npy" for split in SPLITS for kind in ("noisy", "clean")]
    settings = {
        "format_version": 1,
        "generator": "experiments/channel_activity/generate.py",
        "generator_sha256": gen.file_hash(Path(gen.__file__)),
        "preparation_sha256": gen.file_hash(Path(__file__)),
        "numpy_version": np.__version__,
        "rng": "PCG64, SeedSequence([split seed, SNR index, scenario index, width])",
        "snrs": list(gen.SNRS), "scenarios": list(gen.SCENARIOS), "widths": list(WIDTHS),
        "row_order": "SNR, scenario, width (each in listed order), then sample",
        "axis_order": ["image", "time", "frequency"], "dtype": "uint8",
        "shape": [gen.HEIGHT, gen.WIDTH], "values": [0, 1],
        "column_slices": [[b.start, b.stop] for b in gen.BANDS],
        "placement": "One width per image. Independent uniform starts inside each enabled "
                     "zero-based half-open slice, fixed for the duration of the image.",
        "activity": "Independent schedules per band. Initial busy probability 0.5. "
                    "Durations are 10 (busy) or 5 (idle) plus floor(Exponential(mean=2)).",
        "pfa": gen.PFA, "sensing_samples": gen.SENSING_SAMPLES,
        "splits": {
            split: {
                "seed": seed, "samples_per_snr_per_scenario_per_width": count,
                "samples_per_snr_per_scenario": count * len(WIDTHS),
                "samples": count * len(WIDTHS) * len(gen.SNRS) * len(gen.SCENARIOS),
            }
            for split, (seed, count) in SPLITS.items()
        },
    }
    manifest = output / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if (all(saved.get(key) == value for key, value in settings.items())
                and all((output / name).is_file() and saved.get("files", {}).get(name)
                        == gen.file_hash(output / name) for name in files)):
            print(f"Verified existing dataset in {output}")
            return
        raise ValueError(f"Existing dataset at {output} differs. Choose a fresh directory.")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} contains files. Choose a fresh or empty directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="bandwidth_data_") as temporary:
        stage = Path(temporary)
        for split, (seed, count) in SPLITS.items():
            write_split(stage, split, seed, count)
        hashes = {name: gen.file_hash(stage / name) for name in files}
        (stage / manifest.name).write_text(
            json.dumps({**settings, "files": hashes}, indent=2) + "\n", encoding="utf-8"
        )
        output.mkdir(exist_ok=True)
        for name in [*files, manifest.name]:
            (stage / name).replace(output / name)
    print(f"Saved dataset in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    prepare(parser.parse_args().output)
