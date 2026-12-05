"""Summarize frozen, mixed-training and paired ablation results on the shared test images."""

import argparse
import csv
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs/channel_activity"
MODELS = ("unet", "evidence_axial", "fast_unet", "fcnn")
ABLATIONS = ("no_evidence", "no_refinement", "neither")
SCENARIOS = ("centre", "left", "right", "all")


def load_scores(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    snrs = report["snrs"]
    with np.load(path.with_name(report["per_image_f1"]), allow_pickle=False) as archive:
        if not np.array_equal(archive["snrs"], snrs):
            raise ValueError(f"Different SNR ordering in {path} and its per-image file")
        images = {}
        for scene, entry in report["scenarios"].items():
            for model, scores in entry["models"].items():
                image_scores = archive[f"{scene}_{model}"]
                expected = [scores["per_snr"][str(snr)]["macro"]["f1"] for snr in snrs]
                if image_scores.shape != (len(snrs), report["samples_per_snr"]):
                    raise ValueError(f"Unexpected image-score shape for {scene}/{model}")
                np.testing.assert_allclose(image_scores.mean(axis=1), expected, atol=1e-12, rtol=0)
                images[scene, model] = image_scores
    return report, images


def paired_row(comparison, scenario, model, baseline, reference, candidate):
    """Equal weight per SNR. Images pair across scenarios and training conditions."""
    delta = 100 * (candidate - reference)
    groups, count = delta.shape
    if count < 2:
        raise ValueError("At least two images per SNR are required for uncertainty estimates")
    mean = float(delta.mean())
    # For the equally weighted mean of independent SNR strata, add the
    # within-stratum sampling variances of the paired differences.
    se = float(np.sqrt((delta.var(axis=1, ddof=1) / count).sum()) / groups)
    margin = NormalDist().inv_cdf(0.975) * se
    return {
        "comparison": comparison, "scenario": scenario, "model": model, "reference": baseline,
        "images": delta.size, "mean_delta_f1_points": mean,
        "ci95_low_points": mean - margin, "ci95_high_points": mean + margin,
    }


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(frozen_path, mixed_path, output):
    frozen, before = load_scores(frozen_path)
    phases = [("centre_only", frozen)]
    pairs = [paired_row("change_test_channels", scene, model, "centre", before["centre", model], before[scene, model])
             for scene in SCENARIOS[1:] for model in MODELS]
    if mixed_path:
        mixed, after = load_scores(mixed_path)
        for key in ("snrs", "samples_per_snr", "data_manifest_sha256"):
            if mixed[key] != frozen[key]:
                raise ValueError(f"Cannot pair the two evaluations: {key} differs")
        phases.append(("mixed", mixed))
        for scene in SCENARIOS:
            for model in MODELS:
                pairs.append(paired_row("change_training_data", scene, model, "centre_only_training",
                                        before[scene, model], after[scene, model]))
            for model in ABLATIONS:
                pairs.append(paired_row("remove_components", scene, model, "evidence_axial",
                                        after[scene, "evidence_axial"], after[scene, model]))
        # Average the four scenarios within each paired draw; treating them as
        # independent images would give the wrong uncertainty for this contrast.
        ablations = []
        full = np.mean([after[scene, "evidence_axial"] for scene in SCENARIOS], axis=0)
        for model in ("evidence_axial", *ABLATIONS):
            combined = np.mean([after[scene, model] for scene in SCENARIOS], axis=0)
            difference = paired_row("remove_components", "equal_scenario_mean", model,
                                    "evidence_axial", full, combined)
            ablations.append({
                "model": model, "directional_means": model not in ("no_evidence", "neither"),
                "refinement": model not in ("no_refinement", "neither"),
                "parameters": mixed["models"][model]["parameters"],
                **{f"{scene}_f1": after[scene, model].mean() for scene in SCENARIOS},
                "equal_scenario_mean_f1": combined.mean(),
                "paired_draws": difference["images"],
                **{k: difference[k] for k in ("mean_delta_f1_points", "ci95_low_points", "ci95_high_points")},
            })
    scores = []
    for training, report in phases:
        for scene in SCENARIOS:
            for model, result in report["scenarios"][scene]["models"].items():
                overall = result["overall"]
                scores.append({
                    "training": training, "scenario": scene, "model": model, "images": overall["samples"],
                    **overall["macro"], "centre_false_positive_rate": overall["centre_false_positive_rate"],
                    **{f"{band}_pixel_recall": value for band, value in overall["band_pixel_recall"].items()},
                })
    output.mkdir(exist_ok=True, parents=True)
    write_table(output / "overall_scores.csv", scores)
    write_table(output / "paired_f1_differences.csv", pairs)
    if mixed_path:
        write_table(output / "ablation.csv", ablations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=RUN / "frozen_evaluation.json")
    parser.add_argument("--mixed", type=Path, help="Include mixed training results and the EvidenceAxialNet ablation")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    summarize(args.frozen, args.mixed, args.output)
