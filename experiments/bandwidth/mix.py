"""Compare 25%, 50% and 100% full-width training. Only the 50% arm needs training."""

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from experiments.channel_activity import generate as gen, new_conditions, repeat, score_repeats
from experiments.channel_activity import train_mixed as base
from . import evaluate, mix_results, mix_test_data, prepare, train


ROOT = train.RUN / "half"
DATA = train.RUN / "data"
ARMS = ("varied", "half", "fixed")
KEYS = tuple(product(ARMS, repeat.SEEDS, train.MODELS))
PER_WIDTH = prepare.SPLITS["train"][1]
REPLACE = 50


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def directory(arm, seed, name):
    if arm == "fixed":
        return repeat.model_directory(seed, name)
    return (ROOT if arm == "half" else train.RUN) / "models" / str(seed) / name


def widen(noisy, clean, snr, layout, width):
    """Widen the last 50 of 150 examples in place, preserving the original random draws."""
    if width not in (13, 19, 25) or len(clean) != PER_WIDTH or noisy.shape != clean.shape:
        raise ValueError("Expected one complete narrow training cell")
    # Replay the noise stream from prepare.generate_cell. Draw the full cell before
    # slicing so each pixel retains the uniform draw used in the original image.
    stream = np.random.SeedSequence([prepare.SPLITS["train"][0], snr - gen.SNRS[0],
                                    gen.SCENARIOS.index(layout), width])
    draws = np.random.default_rng(stream.spawn(5)[1]).random(clean.shape)[-REPLACE:]
    active_hits = draws >= 1 - gen.detection_probability(snr)
    old = clean[-REPLACE:]
    if not np.array_equal(noisy[-REPLACE:], np.where(old, active_hits, draws < gen.PFA)):
        raise ValueError("Cannot replay the original training noise")
    expanded = np.zeros_like(old)
    for band in gen.BANDS:
        expanded[:, :, band] = old[:, :, band].any(axis=2, keepdims=True)
    prepare.check_masks(expanded, layout, 31)
    added = (expanded == 1) & (old == 0)
    observations = noisy[-REPLACE:]
    observations[added] = active_hits[added]
    old[:] = expanded


def training_data(device):
    path = DATA / "manifest.json"
    source = read(path)
    if (source["widths"] != [13, 19, 25, 31] or source["snrs"] != list(gen.SNRS)
            or source["scenarios"] != list(gen.SCENARIOS)
            or source["splits"]["train"]["seed"] != prepare.SPLITS["train"][0]
            or source["splits"]["train"]["samples_per_snr_per_scenario_per_width"] != PER_WIDTH
            or source["preparation_sha256"] != base.file_sha256(Path(prepare.__file__))
            or source["generator_sha256"] != base.file_sha256(Path(gen.__file__))):
        raise ValueError("Expected the original balanced bandwidth dataset and generator")
    # load_split reads ordinary arrays. These NumPy views change only the in-memory copy.
    data = train.load_split(DATA, source, "train", torch.device("cpu"))
    noisy, clean = (data[k].numpy() for k in ("noisy", "clean"))
    for i, (snr, layout, width) in enumerate(product(gen.SNRS, gen.SCENARIOS, prepare.WIDTHS)):
        if width != 31:
            cell = slice(i * PER_WIDTH, (i + 1) * PER_WIDTH)
            widen(noisy[cell], clean[cell], snr, layout, width)
    val = train.load_split(DATA, source, "val", device)
    manifest = dict(
        parent_sha256=base.file_sha256(path), widths=list(prepare.WIDTHS),
        train_counts_per_snr_layout=[100, 100, 100, 300],
        transformation="Widen last 50 of each narrow cell with the same schedules and pixel draws",
        train_array_sha256={key: hashlib.sha256(value.numpy()).hexdigest() for key, value in data.items()},
        validation_files={k: v for k, v in source["files"].items() if k.startswith("val_")},
    )
    target = ROOT / "manifest.json"
    if target.exists() and read(target) != manifest:
        raise ValueError(f"Existing training data differ at {target}")
    base.write_json(target, manifest)
    return {key: value.to(device) for key, value in data.items()}, val


def fit(device):
    print("Preparing 50% full-width training with the original validation set.", flush=True)
    data, val = training_data(device)
    parent_hash = base.file_sha256(DATA / "manifest.json")
    for seed, name in product(repeat.SEEDS, train.MODELS):
        config = read(directory("varied", seed, name) / "summary.json")["config"]
        if (config["data_manifest_sha256"] != parent_hash or config["seed"] != seed
                or config["model"] != name or config["epochs"] != base.EPOCHS
                or config["batch_size"] != base.BATCH_SIZE):
            raise ValueError("The original 25% training setup differs")
        for filename, digest in config["sources"].items():
            if base.file_sha256(base.ROOT / filename) != digest:
                raise ValueError(f"Original training code changed in {filename}")
        config.update(full_width_fraction=.5, data_manifest_sha256=base.file_sha256(ROOT / "manifest.json"),
                      torch_version=str(torch.__version__),
                      device=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
        config["sources"][Path(__file__).relative_to(base.ROOT).as_posix()] = base.file_sha256(Path(__file__))
        print(f"Training {name}, seed {seed}", flush=True)
        base.run_model(name, data, val, config, directory("half", seed, name), device)


def previous_hashes():
    return dict(
        original=score_repeats.check_data(gen.DEFAULT_OUTPUT, gen.SCENARIOS),
        followup=score_repeats.check_data(new_conditions.DEFAULT_OUTPUT, new_conditions.SCENARIOS),
        paired=score_repeats.check_data(evaluate.TEST, tuple(evaluate.FRESH)),
        evaluator=base.file_sha256(Path(evaluate.__file__)),
    )


def check_baselines():
    """Catch missing reference weights before committing to six training runs."""
    for arm, folder in (("fixed", base.RUN / "mixed_data"), ("varied", DATA)):
        digest = base.file_sha256(folder / "manifest.json")
        for seed, name in product(repeat.SEEDS, train.MODELS):
            evaluate.checkpoint(directory(arm, seed, name), seed, name, digest)


def load_models(device, hashes):
    """Reuse historical rows only when the weights, thresholds and test files match."""
    training = {arm: base.file_sha256(folder / "manifest.json") for arm, folder in
                (("fixed", base.RUN / "mixed_data"), ("varied", DATA), ("half", ROOT))}
    models, previous, records = {}, {}, []
    for key in KEYS:
        arm, seed, name = key
        model, selection = evaluate.checkpoint(directory(*key), seed, name, training[arm])
        models[key] = model.to(device), selection["threshold"]
        info = dict(training=arm, seed=seed, model=name, **selection, training_hash=training[arm])
        records.append(info)
        cache = evaluate.CACHE / f"{arm}_{seed}_{name}.json"
        if arm != "half" and cache.exists():
            saved = read(cache)
            if saved["metadata"] == dict(**info, hashes=hashes):
                expected = list(product(gen.SNRS, evaluate.SCENARIOS))
                if [(r["snr_db"], r["scenario"]) for r in saved["rows"]] == expected:
                    previous[key] = saved["rows"]
    return models, previous, records


def fresh_rows(model, threshold, arrays, snr, device):
    standard = arrays["centred_31_clean"]
    results = {}
    for name in mix_test_data.SCENARIOS:
        # The same full-width three-channel control appears in both groups.
        if name == "centred_31" and "all" in results:
            stats = results["all"]
        else:
            narrow = evaluate.FRESH.get(name, 31) < 31
            pred = evaluate.predict(model, threshold, arrays[name + "_noisy"], device)
            stats = evaluate.metrics(pred, arrays[name + "_clean"], standard if narrow else None)
        results[name] = stats
        yield dict(scenario=name, snr_db=snr, **stats)


def score(device, hashes):
    models, previous, records = load_models(device, hashes)
    provenance = dict(previous=hashes, models=records, fresh_seed=mix_test_data.SEED,
                      numpy=np.__version__, torch=str(torch.__version__), device=str(device),
                      sources={Path(p).name: base.file_sha256(Path(p)) for p in
                               (__file__, mix_test_data.__file__, gen.__file__)})
    cache = ROOT / "eval"
    cache.mkdir(exist_ok=True)
    manifest = cache / "manifest.json"
    if manifest.exists() and read(manifest) != provenance:
        raise ValueError(f"Scoring inputs changed. Preserve the existing results separately at {cache}.")
    base.write_json(manifest, provenance)
    print(f"Scoring 18 checkpoints. Reusing verified earlier scores for {len(previous)}.", flush=True)
    rows = []
    for i, snr in enumerate(gen.SNRS):
        path = cache / f"snr_{snr:+d}.json"
        if path.exists():
            rows.extend(read(path))
            continue
        print(f"Testing {snr:+d} dB ({i + 1}/{len(gen.SNRS)})", flush=True)
        arrays = mix_test_data.generate_snr(snr)
        group = []
        for key, (model, threshold) in models.items():
            labels = dict(zip(("training", "seed", "model"), key))
            old = ([r for r in previous[key] if r["snr_db"] == snr] if key in previous
                   else evaluate.score_snr(model, threshold, device, snr))
            fresh = fresh_rows(model, threshold, arrays, snr, device)
            for panel, values in (("previous", old), ("fresh", fresh)):
                group.extend(dict(panel=panel, **labels, **row) for row in values)
        base.write_json(path, group)
        rows.extend(group)
    return rows


def save(rows):
    summary = mix_results.summarize(rows)
    target = ROOT / "scores.csv"
    temp = target.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("panel", *evaluate.FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(target)
    (ROOT / "results.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"Finished. Results saved in {ROOT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    device = base.choose_device(args.device)
    torch.set_num_threads(4)
    if device.type == "cuda" and torch.version.hip:
        base.enable_native_batchnorm()
    ROOT.mkdir(parents=True, exist_ok=True)
    print("Checking the earlier test sets and 12 saved checkpoints.", flush=True)
    hashes = previous_hashes()
    check_baselines()
    fit(device)
    save(score(device, hashes))


if __name__ == "__main__":
    main()
