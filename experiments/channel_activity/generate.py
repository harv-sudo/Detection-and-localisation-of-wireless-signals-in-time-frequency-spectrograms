"""Generate fresh, paired channel-activity test sets for the frozen models.

The low-resolution occupancy and CFAR laws follow generate_unet_local_dataset.m,
create_test_image_channelised_modified.m and add_noise_to_image.m. This is a
NumPy implementation of their distributions, with new random draws.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory

import numpy as np


HEIGHT = 50
WIDTH = 100
CHANNEL_WIDTH = WIDTH // 3
GUARD_FRACTION = 0.05
GUARD = math.floor(WIDTH / 3 * GUARD_FRACTION / 2 + 0.5)
BANDS = tuple(slice(i * CHANNEL_WIDTH + GUARD, (i + 1) * CHANNEL_WIDTH - GUARD)
              for i in range(3))
SAMPLES_PER_SNR = 800
SEED = 20261130
SNRS = tuple(range(-20, 6))
SCENARIOS = ("centre", "left", "right", "all")
PFA = 0.01
SENSING_SAMPLES = 100
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "runs/channel_activity/data"


def detection_probability(snr_db):
    gamma = 10 ** (snr_db / 10)
    threshold = NormalDist().inv_cdf(1 - PFA)
    z = (threshold - math.sqrt(SENSING_SAMPLES) * gamma) / (1 + gamma)
    return 0.5 * math.erfc(z / math.sqrt(2))


def activity(rng, count):
    """Draw independent on/off schedules per image for one enabled channel."""
    rows = np.zeros((count, HEIGHT), dtype=np.uint8)
    for row in rows:
        busy = rng.random() < 0.5
        start = 0
        while start < HEIGHT:
            minimum = 10 if busy else 5
            stop = start + minimum + int(rng.exponential(scale=2.0))
            if busy:
                row[start:stop] = 1
            start = stop
            busy = not busy
    return rows


def swap_with_centre(images, side):
    # Swap whole 33-column slots (including guards). MATLAB leaves col 100 idle.
    centre_slot = slice(CHANNEL_WIDTH, 2 * CHANNEL_WIDTH)
    side_slot = slice(side * CHANNEL_WIDTH, (side + 1) * CHANNEL_WIDTH)
    shifted = images.copy()
    shifted[:, :, side_slot] = images[:, :, centre_slot]
    shifted[:, :, centre_slot] = images[:, :, side_slot]
    return shifted


def generate_snr(snr_db, count=SAMPLES_PER_SNR, seed=SEED):
    """Return uint8 [image,time,frequency] arrays keyed by scenario and kind.

    Use a distinct seed for an independent dataset. Each SNR has independent
    streams, so it can be generated in isolation or in any order.
    """
    if snr_db not in SNRS or count < 1 or seed < 0:
        raise ValueError("Expected an integer SNR from -20 to +5, positive count and nonnegative seed")
    stream = np.random.SeedSequence([seed, snr_db - SNRS[0]])
    centre_rng, left_rng, right_rng, noise_rng = map(np.random.default_rng, stream.spawn(4))
    centre = np.zeros((count, HEIGHT, WIDTH), dtype=np.uint8)
    centre[:, :, BANDS[1]] = activity(centre_rng, count)[:, :, None]
    all_channels = centre.copy()
    for i, rng in ((0, left_rng), (2, right_rng)):
        all_channels[:, :, BANDS[i]] = activity(rng, count)[:, :, None]

    # Common random numbers keep noisy pixels identical wherever the paired
    # centre and all-channel masks agree. Within an image the draws are iid.
    noise_draws = noise_rng.random(centre.shape)
    idle_hits = noise_draws < PFA
    busy_hits = noise_draws >= 1 - detection_probability(snr_db)
    centre_noisy = np.where(centre, busy_hits, idle_hits).astype(np.uint8)
    all_noisy = np.where(all_channels, busy_hits, idle_hits).astype(np.uint8)
    return {
        "centre_clean": centre, "centre_noisy": centre_noisy,
        "left_clean": swap_with_centre(centre, 0),
        "left_noisy": swap_with_centre(centre_noisy, 0),
        "right_clean": swap_with_centre(centre, 2),
        "right_noisy": swap_with_centre(centre_noisy, 2),
        "all_clean": all_channels, "all_noisy": all_noisy,
    }


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_dataset(output, seed, count):
    if count < 1 or seed < 0:
        raise ValueError("Expected positive count and nonnegative seed")
    settings = {
        "format_version": 1, "seed": seed, "samples_per_snr": count,
        "snrs": list(SNRS), "scenarios": list(SCENARIOS),
        "shape": [HEIGHT, WIDTH], "axis_order": ["image", "time", "frequency"],
        "numpy_version": np.__version__, "bit_generator": "PCG64",
        "column_slices": [[band.start, band.stop] for band in BANDS],
        "pfa": PFA, "sensing_samples": SENSING_SAMPLES,
        "min_on": 10, "min_off": 5, "lambda_on": 0.5, "lambda_off": 0.5,
        "guard_band_fraction": GUARD_FRACTION,
        "pairing": "Single-channel cases swap whole slots. All-channel adds two independent schedules to the centre case and shares its CFAR uniforms.",
    }
    filenames = [f"snr_{snr:+d}.npz" for snr in SNRS]
    manifest = output / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if (all(saved.get(key) == value for key, value in settings.items())
                and all((output / name).is_file()
                        and file_hash(output / name) == saved.get("files", {}).get(name)
                        for name in filenames)):
            print(f"Verified existing dataset in {output}")
            return
        raise ValueError(f"Existing dataset at {output} differs. Select a fresh output directory.")

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} already contains files. Select a fresh or empty output directory.")
    with TemporaryDirectory(dir=output.parent, prefix="channel_data_") as temporary:
        stage = Path(temporary)
        hashes = {}
        for snr, name in zip(SNRS, filenames):
            path = stage / name
            np.savez_compressed(path, **generate_snr(snr, count, seed))
            hashes[name] = file_hash(path)
            print(f"Wrote {snr:+d} dB", flush=True)
        (stage / manifest.name).write_text(
            json.dumps({**settings, "files": hashes}, indent=2) + "\n", encoding="utf-8"
        )
        output.mkdir(exist_ok=True)
        for name in [*filenames, manifest.name]:
            (stage / name).replace(output / name)
    print(f"Saved {len(SNRS) * len(SCENARIOS) * count:,} images to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--samples-per-snr", type=int, default=SAMPLES_PER_SNR)
    args = parser.parse_args()
    write_dataset(args.output, args.seed, args.samples_per_snr)
