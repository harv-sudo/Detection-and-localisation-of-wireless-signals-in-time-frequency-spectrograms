"""Score frozen fixed- and varied-width models on matched test observations.

Run from the repository root with python -m experiments.bandwidth.evaluate.
Use --wait during training. Rerunning resumes after the last complete SNR.
"""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.channel_activity import generate as gen, new_conditions, repeat, score_repeats
from experiments.channel_activity import train_mixed as base


HERE = Path(__file__).resolve().parent
RUN = base.ROOT / "runs/bandwidth"
TEST = RUN / "test"
CACHE = RUN / "eval"
SEED = 20261206
CENTRED = (9, 16, 22, 27, 31)
RANDOM = (16, 22, 27)
FRESH = {**{f"centred_{w}": w for w in CENTRED}, **{f"random_{w}": w for w in RANDOM}}
FOLLOWUP = (*new_conditions.OMITTED, "all_wide_guards", "all_standard")
# The reference mask holds the same on/off schedules at the original width.
GROUPS = (
    (gen.DEFAULT_OUTPUT, gen.SCENARIOS, None),
    (new_conditions.DEFAULT_OUTPUT, FOLLOWUP, "all_standard"),
    (TEST, tuple(FRESH), "centred_31"),
)
SCENARIOS = tuple(name for _, names, _ in GROUPS for name in names)
FIELDS = ("training", "seed", "model", "scenario", "snr_db", "images", "f1",
          "fp_pixels", "fn_pixels", "missed_fraction", "edge_overfill")


def generate_snr(snr, count=gen.SAMPLES_PER_SNR):
    """Use identical schedules and pixel uniforms at every width and placement."""
    stream = np.random.SeedSequence([SEED, snr - gen.SNRS[0]])
    centre, left, right, noise, placement = map(np.random.default_rng, stream.spawn(5))
    schedules = [gen.activity(rng, count) for rng in (left, centre, right)]
    draws = noise.random((count, gen.HEIGHT, gen.WIDTH))
    busy = draws >= 1 - gen.detection_probability(snr)
    idle = draws < gen.PFA
    arrays = {}
    for name, width in FRESH.items():
        clean = np.zeros(draws.shape, dtype=np.uint8)
        for band, rows in zip(gen.BANDS, schedules):
            spare = band.stop - band.start - width
            # For even widths the unavoidable extra idle bin goes on the right.
            start = (placement.integers(0, spare + 1, size=(count, 1))
                     if name.startswith("random_") else spare // 2)
            bins = np.arange(band.stop - band.start)
            keep = (start <= bins) & (bins < start + width)
            block = rows[:, :, None] * keep.reshape(-1, 1, len(bins))
            if not np.array_equal(block.sum(axis=2), rows * width):
                raise ValueError(f"Wrong active width or schedule for {name}")
            clean[:, :, band] = block
        arrays[name + "_clean"] = clean
        arrays[name + "_noisy"] = np.where(clean, busy, idle).astype(np.uint8)
    return arrays


def prepare_test():
    TEST.mkdir(parents=True, exist_ok=True)
    path = TEST / "manifest.json"
    settings = dict(seed=SEED, samples_per_snr=gen.SAMPLES_PER_SNR, snrs=list(gen.SNRS),
                    scenarios=list(FRESH), widths=FRESH, numpy_version=np.__version__,
                    generator_sha256=gen.file_hash(Path(gen.__file__)), format_version=1,
                    placement="Uniform legal starts per band and image, or centred with ties left.",
                    pairing="Same schedules and noise draws across widths and placements.")
    if path.exists():
        saved = json.loads(path.read_text())
        if any(saved.get(k) != v for k, v in settings.items()):
            raise ValueError(f"Unexpected test settings in {path}")
    else:
        hashes = {}
        for snr in gen.SNRS:
            target = TEST / f"snr_{snr:+d}.npz"
            temp = target.with_suffix(".tmp")
            with temp.open("wb") as out:
                np.savez_compressed(out, **generate_snr(snr))
            temp.replace(target)
            hashes[target.name] = gen.file_hash(target)
            print(f"Prepared paired tests at {snr:+d} dB", flush=True)
        base.write_json(path, dict(**settings, files=hashes))
    return score_repeats.check_data(TEST, tuple(FRESH))


def metrics(predicted, truth, standard=None):
    """Average F1 and error counts over images, pool pixels for the two rates."""
    truth = truth.astype(bool, copy=False)
    tp = (predicted & truth).sum(axis=(1, 2))
    fp = predicted.sum(axis=(1, 2)) - tp
    active = truth.sum(axis=(1, 2))
    fn = active - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.ones(len(tp)), where=denom > 0)
    overfill = None
    if standard is not None:
        if np.any(truth & ~standard.astype(bool)):
            raise ValueError("Signal outside the paired standard mask")
        edges = standard.astype(bool) & ~truth
        if not edges.any():
            raise ValueError("Narrow case has no newly idle pixels")
        overfill = float((predicted & edges).sum() / edges.sum())
    return dict(images=len(truth), f1=float(f1.mean()), fp_pixels=float(fp.mean()),
                fn_pixels=float(fn.mean()), missed_fraction=float(fn.sum() / active.sum()),
                edge_overfill=overfill)


@torch.inference_mode()
def predict(model, threshold, noisy, device):
    inputs = torch.from_numpy(noisy).unsqueeze(1).to(device, torch.float32)
    output = torch.cat([model(batch).squeeze(1) for batch in inputs.split(base.BATCH_SIZE)])
    if not torch.isfinite(output).all():
        raise FloatingPointError("Non-finite predictions")
    return (output.sigmoid() > threshold).cpu().numpy()


def score_snr(model, threshold, device, snr):
    for directory, names, reference in GROUPS:
        with np.load(directory / f"snr_{snr:+d}.npz", allow_pickle=False) as data:
            standard = data[reference + "_clean"] if reference else None
            for name in names:
                truth = data[name + "_clean"]
                noisy = data[name + "_noisy"]
                shape = (gen.SAMPLES_PER_SNR, gen.HEIGHT, gen.WIDTH)
                if truth.shape != shape or noisy.shape != shape or truth.max() > 1 or noisy.max() > 1:
                    raise ValueError(f"Unexpected test arrays for {name} at {snr}")
                narrow = name == "all_wide_guards" or FRESH.get(name, 31) < 31
                pred = predict(model, threshold, noisy, device)
                yield dict(scenario=name, snr_db=snr,
                           **metrics(pred, truth, standard if narrow else None))


def checkpoint(directory, seed, name, training_hash):
    summary = json.loads((directory / "summary.json").read_text())
    config = summary["config"]
    kind = "deploy" if name == "fast" else "best"
    path = directory / f"{kind}.pt"
    digest = gen.file_hash(path)
    if (digest != summary[kind + "_sha256"] or config["seed"] != seed or config["model"] != name
            or config["data_manifest_sha256"] != training_hash or len(summary["history"]) != base.EPOCHS
            or gen.file_hash(directory / "best.pt") != summary["best_sha256"]):
        raise ValueError(f"Inconsistent training record at {directory}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["config"] != config or state["epoch"] != summary["best_epoch"]
            or state["threshold"] != summary["threshold"] or not 0 < state["threshold"] < 1):
        raise ValueError(f"Checkpoint selection mismatch at {path}")
    model = repeat.make_model(name, deploy=kind == "deploy")
    model.load_state_dict(state["model_state_dict"])
    return model.eval(), dict(weights=digest, epoch=state["epoch"], threshold=state["threshold"])


def check_historical(rows, seed, name):
    """Catch any material change in the previously scored fixed-width baselines."""
    with (HERE.parent / "channel_activity/followup_scores.csv").open(newline="") as source:
        expected = {(r["scenario"], int(r["snr_db"])): float(r["f1"])
                    for r in csv.DictReader(source) if int(r["seed"]) == seed and r["model"] == name}
    delta = max(abs(row["f1"] - expected[row["scenario"], row["snr_db"]])
                for row in rows if row["scenario"] not in FRESH)
    print(f"Maximum historical F1 difference for {seed} {name}: {delta:.3g}", flush=True)
    if delta > 1e-4:
        raise ValueError("Fixed-width scores differ from the earlier evaluation")


def evaluate(training, seed, name, directory, device, hashes):
    train = base.RUN / "mixed_data" if training == "fixed" else RUN / "data"
    training_hash = gen.file_hash(train / "manifest.json")
    model, selection = checkpoint(directory, seed, name, training_hash)
    key = dict(training=training, seed=seed, model=name)
    metadata = dict(**key, **selection, training_hash=training_hash, hashes=hashes)
    path = CACHE / f"{training}_{seed}_{name}.json"
    rows = []
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["metadata"] != metadata:
            raise ValueError(f"Stale cached results at {path}")
        rows = saved["rows"]
        expected = [(s, n) for s in gen.SNRS[:len(rows) // len(SCENARIOS)] for n in SCENARIOS]
        if [(r["snr_db"], r["scenario"]) for r in rows] != expected:
            raise ValueError(f"Incomplete cached groups at {path}")
    model.to(device)
    for snr in gen.SNRS[len(rows) // len(SCENARIOS):]:
        rows.extend(score_snr(model, selection["threshold"], device, snr))
        base.write_json(path, dict(metadata=metadata, rows=rows))
        print(f"Scored {training} {seed} {name} at {snr:+d} dB", flush=True)
    if training == "fixed":
        check_historical(rows, seed, name)
    return [dict(**key, **row) for row in rows]


def write_table(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--wait", action="store_true", help="Wait for training summaries as needed")
    parser.add_argument("--prepare-only", action="store_true", help="Generate and verify tests only")
    args = parser.parse_args()
    hashes = dict(original=score_repeats.check_data(gen.DEFAULT_OUTPUT, gen.SCENARIOS),
                  followup=score_repeats.check_data(new_conditions.DEFAULT_OUTPUT, new_conditions.SCENARIOS),
                  paired=prepare_test(), evaluator=gen.file_hash(Path(__file__)))
    print("Verified all test file hashes.", flush=True)
    if args.prepare_only:
        return
    device = base.choose_device(args.device)
    torch.set_num_threads(4)
    base.seed_everything(42)
    if device.type == "cuda" and torch.version.hip:
        base.enable_native_batchnorm()
    print(f"Scoring on {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}",
          flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    pending = [(t, s, n) for t in ("fixed", "varied") for s in repeat.SEEDS for n in ("fast", "unet")]
    total = len(pending)
    rows = []
    while pending:
        for training, seed, name in pending.copy():
            directory = (repeat.model_directory(seed, name) if training == "fixed"
                         else RUN / "models" / str(seed) / name)
            if not (directory / "summary.json").exists():
                continue
            rows.extend(evaluate(training, seed, name, directory, device, hashes))
            pending.remove((training, seed, name))
            write_table(CACHE / "progress.csv", rows)
            print(f"Completed {total - len(pending)} of {total} models", flush=True)
        if pending:
            if not args.wait:
                raise RuntimeError(f"Missing training summaries for {pending}. Use --wait to poll.")
            time.sleep(20)
    if len(rows) != total * len(SCENARIOS) * len(gen.SNRS):
        raise ValueError("Incomplete scores")
    write_table(HERE / "scores.csv", rows)
    print(f"Saved {len(rows):,} rows to {HERE / 'scores.csv'}", flush=True)


if __name__ == "__main__":
    main()
