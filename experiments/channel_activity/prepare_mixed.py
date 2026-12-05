"""Prepare independent mixed-channel training and validation images and FCNN boxes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from baseline_recreation.matched_experiment import boxes_to_masks
from experiments.channel_activity import generate as gen


DEFAULT_OUTPUT = gen.DEFAULT_OUTPUT.parent / "mixed_data"
SPLITS = {"train": (41000, 600), "val": (42000, 200)}


def normalized_boxes(masks):
    """Emit MATLAB's ordering, visiting bands left-to-right and runs top-to-bottom."""
    boxes = np.zeros((len(masks), 20, 4), dtype=np.float32)
    used = np.zeros(len(masks), dtype=int)
    for band in gen.BANDS:
        activity = masks[:, :, band.start].astype(np.int8)
        edges = np.diff(np.pad(activity, ((0, 0), (1, 1))), axis=1)
        image, start = np.nonzero(edges == 1)
        _, end = np.nonzero(edges == -1)
        counts = np.bincount(image, minlength=len(masks))
        if np.any(used + counts > 20):
            raise ValueError("More occupied runs than the 20 available FCNN slots")
        first = np.cumsum(counts) - counts
        slot = used[image] + np.arange(len(start)) - first[image]
        boxes[image, slot, 0] = band.start
        boxes[image, slot, 1] = start
        boxes[image, slot, 2] = band.stop - band.start
        boxes[image, slot, 3] = end - start
        used += counts
    boxes /= np.array([gen.WIDTH, gen.HEIGHT, gen.WIDTH, gen.HEIGHT], dtype=np.float32)
    return boxes.reshape(-1, 80)


def write_split(stage, split, root_seed, per_cell):
    total = len(gen.SCENARIOS) * len(gen.SNRS) * per_cell
    arrays = {}
    for name, dtype, shape in (("clean", np.uint8, (gen.HEIGHT, gen.WIDTH)),
                               ("noisy", np.uint8, (gen.HEIGHT, gen.WIDTH)),
                               ("boxes", np.float32, (80,))):
        arrays[name] = np.lib.format.open_memmap(
            stage / f"{split}_{name}.npy", mode="w+", dtype=dtype, shape=(total, *shape)
        )
    offset = 0
    for snr in gen.SNRS:
        for index, scenario in enumerate(gen.SCENARIOS):
            # A distinct stream per scenario avoids training on permuted copies.
            data = gen.generate_snr(snr, per_cell, root_seed + index)
            masks = data[f"{scenario}_clean"]
            boxes = normalized_boxes(masks)
            decoded = boxes_to_masks(torch.from_numpy(boxes)).numpy()
            if not np.array_equal(decoded, masks):
                raise ValueError(f"FCNN box decoding failed at {split} {snr} dB {scenario}")
            rows = slice(offset, offset + per_cell)
            arrays["clean"][rows] = masks
            arrays["noisy"][rows] = data[f"{scenario}_noisy"]
            arrays["boxes"][rows] = boxes
            offset += per_cell
    for array in arrays.values():
        array.flush()
    print(f"Prepared and validated {total:,} {split} records", flush=True)


def prepare(output):
    files = [f"{split}_{kind}.npy" for split in SPLITS for kind in ("clean", "noisy", "boxes")]
    settings = {
        "generator_sha256": gen.file_hash(Path(gen.__file__)),
        "preparation_sha256": gen.file_hash(Path(__file__)),
        "numpy_version": np.__version__,
        "paired_test_seed": gen.SEED, "snrs": list(gen.SNRS), "scenarios": list(gen.SCENARIOS),
        "row_order": "SNR ascending, then scenario in listed order, then sample",
        "splits": {
            name: {"samples_per_snr_per_scenario": n, "samples": n * len(gen.SNRS) * len(gen.SCENARIOS),
                   "scenario_seeds": {scenario: seed + i for i, scenario in enumerate(gen.SCENARIOS)}}
            for name, (seed, n) in SPLITS.items()
        },
    }
    manifest = output / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if (all(saved.get(key) == value for key, value in settings.items())
                and all((output / name).is_file() and saved.get("files", {}).get(name)
                        == gen.file_hash(output / name) for name in files)):
            print(f"Verified existing mixed dataset in {output}")
            return
        raise ValueError(f"Existing dataset at {output} differs. Choose a fresh output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} already contains files. Choose an empty or fresh directory.")
    with TemporaryDirectory(dir=output.parent, prefix="mixed_data_") as temporary:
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
    print(f"Saved mixed dataset in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.output)
