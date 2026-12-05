"""Plot the frozen models' F1 curves. Pass --evaluation to refresh the saved table."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SCENARIOS = {
    "centre": "Centre channel only",
    "left": "Left channel only",
    "right": "Right channel only",
    "all": "All three channels",
}
MODELS = {
    "unet": ("Original U-Net", "#163A75", "--", "o"),
    "evidence_axial": ("EvidenceAxialNet", "#D55E00", ":", "s"),
    "fast_unet": ("FastUNet", "#008577", "-", "^"),
    "fcnn": ("FCNN", "#56236D", "-.", "D"),
}


def extract_scores(evaluation):
    rows = []
    for scenario in SCENARIOS:
        models = evaluation["scenarios"][scenario]["models"]
        scores = {name: models[name]["per_snr"] for name in MODELS}
        snr_keys = set(scores["unet"])
        if any(set(model) != snr_keys for model in scores.values()):
            raise ValueError(f"Models have different SNR groups for {scenario}")
        for snr in sorted(snr_keys, key=int):
            sample_counts = {model[snr]["samples"] for model in scores.values()}
            if len(sample_counts) != 1 or min(sample_counts) <= 0:
                raise ValueError(f"Check sample counts for {scenario} at {snr} dB")
            rows.append({
                "scenario": scenario, "snr_db": int(snr), "images": sample_counts.pop(),
                **{name: model[snr]["macro"]["f1"] for name, model in scores.items()},
            })
    return rows


def make_figure(rows, destination, title):
    snrs = sorted({int(row["snr_db"]) for row in rows})
    if not snrs:
        raise ValueError("Empty F1 table")
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "channel_activity"})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, (scenario, panel_title) in zip(axes.flat, SCENARIOS.items()):
        panel = sorted((row for row in rows if row["scenario"] == scenario),
                       key=lambda row: int(row["snr_db"]))
        if [int(row["snr_db"]) for row in panel] != snrs:
            raise ValueError(f"Missing or duplicate SNR groups for {scenario}")
        for offset, (name, (label, colour, style, marker)) in enumerate(MODELS.items()):
            f1 = [float(row[name]) for row in panel]
            if not all(math.isfinite(score) and 0 <= score <= 1 for score in f1):
                raise ValueError(f"Invalid F1 score for {name} in {scenario}")
            ax.plot(snrs, f1, label=label, color=colour, linestyle=style, linewidth=1.8,
                    marker=marker, markevery=(offset, 4), markersize=4.5,
                    markerfacecolor="white", markeredgewidth=1, clip_on=False)
        ax.set_title(panel_title, loc="left", fontsize=12, fontweight="bold", color="#172B42")
        ax.set_ylim(-0.015, 1.025)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="y", color="#DDE3E8", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9AA7B2")
        ax.tick_params(colors="#334655", labelsize=10)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.11, top=0.81, wspace=0.13, hspace=0.34)
    fig.text(0.10, 0.94, title, fontsize=19, weight="bold", color="#172B42")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="center left",
               bbox_to_anchor=(0.09, 0.89), ncol=4, frameon=False, handlelength=3)
    fig.supxlabel("Signal-to-noise ratio (dB)", y=0.035, fontsize=11)
    fig.supylabel("Mean per-image pixel F1", x=0.018, fontsize=11)
    fig.savefig(destination, metadata={"Date": None})
    plt.close(fig)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, help="Full frozen_evaluation.json from the evaluator")
    parser.add_argument("--training", choices=("centre", "mixed"), default="centre")
    parser.add_argument("--table", type=Path, help="Override the default table for this training configuration")
    parser.add_argument("--figure", type=Path, help="Override the default figure for this training configuration")
    args = parser.parse_args()
    mixed = args.training == "mixed"
    stem = "mixed_f1_by_snr" if mixed else "f1_by_snr"
    table = args.table or HERE / f"{stem}.csv"
    figure = args.figure or HERE / f"{stem}.svg"
    title = "Detection after mixed-channel training" if mixed else "Detection after centre-only training"
    if args.evaluation:
        report = json.loads(args.evaluation.read_text(encoding="utf-8"))
        if report.get("training_layout", "centre") != args.training:
            raise ValueError("The evaluation does not match the requested training configuration")
        rows = extract_scores(report)
    else:
        with table.open(encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
    make_figure(rows, figure, title)
    if args.evaluation:
        with table.open("w", encoding="utf-8", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=["scenario", "snr_db", "images", *MODELS])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
