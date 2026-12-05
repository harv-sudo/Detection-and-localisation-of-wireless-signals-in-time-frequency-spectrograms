"""Generate paired tests for unseen channel pairs, longer bursts and wider gaps."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import generate as original


DEFAULT_OUTPUT = original.DEFAULT_OUTPUT.parents[1] / "channel_followup/data"
SEED = 20261203
WIDE_FRACTION = 0.20
WIDE_GUARD = math.floor(original.WIDTH / 3 * WIDE_FRACTION / 2 + 0.5)
WIDE_BANDS = tuple(slice(i * original.CHANNEL_WIDTH + WIDE_GUARD,
                         (i + 1) * original.CHANNEL_WIDTH - WIDE_GUARD) for i in range(3))
OMITTED = {"left_centre": 2, "centre_right": 0, "left_right": 1}
SCENARIOS = ("all_standard", *OMITTED, "all_long_bursts", "all_wide_guards")


def paired_activity(rng, count):
    """Share the initial state and each exponential draw across duration settings.

    The longer trace fills first, so the standard trace controls the number
    of draws and exactly reproduces the original activity generator's stream.
    """
    standard = np.zeros((count, original.HEIGHT), dtype=np.uint8)
    longer = np.zeros_like(standard)
    for short_row, long_row in zip(standard, longer):
        busy = rng.random() < 0.5
        start = long_start = 0
        while start < original.HEIGHT:
            duration = (10 if busy else 5) + int(rng.exponential(scale=2.0))
            long_duration = duration + (10 if busy else 0)
            if busy:
                short_row[start:start + duration] = 1
                long_row[long_start:long_start + long_duration] = 1
            start += duration
            long_start += long_duration
            busy = not busy
    return standard, longer


def generate_snr(snr_db, count=original.SAMPLES_PER_SNR, seed=SEED):
    if snr_db not in original.SNRS or count < 1 or seed < 0:
        raise ValueError("Invalid SNR, sample count or seed")
    stream = np.random.SeedSequence([seed, snr_db - original.SNRS[0]])
    centre, left, right, noise = map(np.random.default_rng, stream.spawn(4))
    standard = np.zeros((count, original.HEIGHT, original.WIDTH), dtype=np.uint8)
    longer = np.zeros_like(standard)
    wider = np.zeros_like(standard)
    for rng, band, narrow in zip((left, centre, right), original.BANDS, WIDE_BANDS):
        activity, long_activity = paired_activity(rng, count)
        standard[:, :, band] = activity[:, :, None]
        longer[:, :, band] = long_activity[:, :, None]
        wider[:, :, narrow] = activity[:, :, None]

    masks = {"all_standard": standard}
    for name, index in OMITTED.items():
        pair = standard.copy()
        pair[:, :, original.BANDS[index]] = 0
        masks[name] = pair
    masks.update(all_long_bursts=longer, all_wide_guards=wider)
    uniforms = noise.random(standard.shape)
    idle_hits = uniforms < original.PFA
    busy_hits = uniforms >= 1 - original.detection_probability(snr_db)
    arrays = {}
    for name, clean in masks.items():
        arrays[f"{name}_clean"] = clean
        arrays[f"{name}_noisy"] = np.where(clean, busy_hits, idle_hits).astype(np.uint8)
    return arrays


def write_dataset(output=DEFAULT_OUTPUT, seed=SEED, count=original.SAMPLES_PER_SNR):
    if seed == original.SEED:
        raise ValueError("Choose a fresh seed for the follow-up test")
    settings = {
        "format_version": 1, "seed": seed, "samples_per_snr": count,
        "snrs": list(original.SNRS), "scenarios": list(SCENARIOS),
        "shape": [original.HEIGHT, original.WIDTH], "axis_order": ["image", "time", "frequency"],
        "numpy_version": np.__version__, "bit_generator": "PCG64",
        "generator_sha256": original.file_hash(Path(__file__)),
        "base_generator_sha256": original.file_hash(Path(original.__file__)),
        "pfa": original.PFA, "sensing_samples": original.SENSING_SAMPLES,
        "min_on": 10, "min_off": 5, "lambda_on": 0.5, "lambda_off": 0.5,
        "guard_band_fraction": original.GUARD_FRACTION,
        "column_slices": [[band.start, band.stop] for band in original.BANDS],
        "omitted_band_zero_based": OMITTED,
        "overrides": {
            "all_long_bursts": {"min_on": 20},
            "all_wide_guards": {
                "guard_band_fraction": WIDE_FRACTION,
                "column_slices": [[band.start, band.stop] for band in WIDE_BANDS],
            },
        },
        "pairing": "Each SNR and row shares initial states, exponential draws and noise uniforms across layouts.",
    }
    manifest = output / "manifest.json"
    names = [f"snr_{snr:+d}.npz" for snr in original.SNRS]
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if (all(saved.get(k) == v for k, v in settings.items())
                and all((output / name).is_file()
                        and original.file_hash(output / name) == saved.get("files", {}).get(name)
                        for name in names)):
            print(f"Verified existing test set in {output}")
            return
        raise ValueError(f"Existing data differ at {output}. Choose a fresh output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Expected an empty or new output directory at {output}")
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "data"
        stage.mkdir()
        hashes = {}
        for snr, name in zip(original.SNRS, names):
            path = stage / name
            np.savez_compressed(path, **generate_snr(snr, count, seed))
            hashes[name] = original.file_hash(path)
            print(f"Wrote {snr:+d} dB", flush=True)
        (stage / manifest.name).write_text(
            json.dumps({**settings, "files": hashes}, indent=2) + "\n", encoding="utf-8"
        )
        if output.exists():
            output.rmdir()
        stage.rename(output)
    print(f"Saved {count * len(original.SNRS) * len(SCENARIOS):,} images to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--samples-per-snr", type=int, default=original.SAMPLES_PER_SNR)
    args = parser.parse_args()
    write_dataset(args.output, args.seed, args.samples_per_snr)
