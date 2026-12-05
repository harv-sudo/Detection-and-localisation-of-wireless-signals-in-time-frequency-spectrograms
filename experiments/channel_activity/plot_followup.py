"""Plot mean F1 and variation across the three repeat training runs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


SEEDS = (42, 43, 44)
SNRS = tuple(range(-20, 6))
FAMILIAR = ("centre", "left", "right", "all")
PAIRS = ("left_centre", "centre_right", "left_right")
SCENARIOS = (*FAMILIAR, *PAIRS, "all_standard", "all_long_bursts", "all_wide_guards")
MAIN = {
    "unet": ("Original U-Net", "#163A75"),
    "fast": ("FastUNet", "#008577"),
    "evidence": ("EvidenceAxialNet", "#D55E00"),
    "no_refinement": ("Without refinement", "#674497"),
}
MODELS = (*MAIN, "time_only", "frequency_only", "neither")
CONDITIONS = [
    ("Four familiar layouts", FAMILIAR),
    ("Three unseen pairs", PAIRS),
    ("Left and centre", ("left_centre",)),
    ("Centre and right", ("centre_right",)),
    ("Left and right", ("left_right",)),
    ("Three bands, standard settings", ("all_standard",)),
    ("Three bands, longer bursts", ("all_long_bursts",)),
    ("Three bands, wider gaps", ("all_wide_guards",)),
]


def read_scores(path):
    scores = np.full((len(MODELS), len(SEEDS), len(SCENARIOS), len(SNRS)), np.nan)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            index = (MODELS.index(row["model"]), SEEDS.index(int(row["seed"])),
                     SCENARIOS.index(row["scenario"]), SNRS.index(int(row["snr_db"])))
            value = float(row["f1"])
            if not np.isnan(scores[index]) or int(row["images"]) != 800 or not 0 <= value <= 1:
                raise ValueError(f"Duplicate or invalid result: {row}")
            scores[index] = value
    missing = int(np.isnan(scores).sum())
    if missing:
        raise ValueError(f"Need the complete repeat experiment. Missing {missing} scores.")
    return dict(zip(MODELS, scores))


def averages(scores, scenarios, snrs=slice(None)):
    """Give each layout and SNR equal weight, retaining each training seed."""
    indices = [SCENARIOS.index(name) for name in scenarios]
    return {name: values[:, indices, snrs].mean(axis=(1, 2)) for name, values in scores.items()}


def draw(panels, labels, heading, note, xlabel, destination, *, differences=False):
    rows = len(panels) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, 2.12 * rows + 2))
    fig.subplots_adjust(top=1 - 1.55 / fig.get_figheight(), bottom=.76 / fig.get_figheight(),
                        left=.17, right=.915, wspace=.88, hspace=.58)
    fig.text(.035, .96, heading, weight="bold", color="#172B42", fontsize=19, va="top")
    fig.text(.035, .96 - .40 / fig.get_figheight(), note, fontsize=11, color="#334655", va="top")
    fig.text(.035, .96 - .68 / fig.get_figheight(),
             "Dots and labels show the mean across three training runs. Lines span the lowest to highest run.",
             fontsize=10, color="#526173", va="top")
    extent = np.stack([values for _, values in panels])
    low, high = float(extent.min()), float(extent.max())
    if differences:
        low, high = min(low, 0), max(high, 0)
    padding = max((high - low) * .08, .001)
    for ax, (title, values) in zip(axes.flat, panels):
        ax.set_xlim(low - padding, high + padding)
        ax.set_ylim(len(labels) - .45, -.55)
        ax.set_title(title, loc="left", weight="bold", color="#172B42", fontsize=12, pad=7)
        ax.set_yticks(range(len(labels)), [label for label, _ in labels])
        ax.tick_params(axis="y", length=0, pad=8, labelsize=10)
        ax.tick_params(axis="x", length=0, labelsize=9)
        ax.tick_params(colors="#334655")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DDE3E8", lw=.75)
        if differences:
            ax.axvline(0, color="#64778A", lw=1.2)
        for y, ((_, colour), runs) in enumerate(zip(labels, values)):
            mean = float(runs.mean())
            ax.hlines(y, runs.min(), runs.max(), color=colour, lw=2.2)
            ax.plot([runs.min(), runs.max()], [y, y], "|", color=colour, ms=8)
            ax.plot(mean, y, "o", color=colour, ms=7, zorder=4)
            number = f"{mean:+.3f}" if differences else f"{mean:.4f}"
            ax.text(1.04, y, number, transform=ax.get_yaxis_transform(), va="center",
                    fontsize=10, color=colour, weight="bold")
    fig.supxlabel(xlabel, y=.025, fontsize=11, color="#172B42")
    fig.savefig(destination, metadata={"Date": None})
    plt.close(fig)


def plot(scores, output):
    panels = []
    for title, layouts in CONDITIONS:
        means = averages(scores, layouts)
        panels.append((title, [means[name] for name in MAIN]))
    draw(panels, list(MAIN.values()), "Can the models handle unfamiliar channel activity?",
         "The first two panels average layouts. The other six show individual tests. All include −20 to +5 dB.",
         "Mean per-image pixel F1", output / "followup_generalisation.svg")

    # Compare matched seeds before measuring variation. Each direction-only
    # model and the two-direction baseline omit neighbour refinement.
    effects = [
        ("Time only", "#163A75", "time_only", "neither"),
        ("Frequency only", "#008577", "frequency_only", "neither"),
        ("Both directions", "#D55E00", "no_refinement", "neither"),
        ("Add refinement", "#674497", "evidence", "no_refinement"),
    ]
    panels = []
    comparisons = [(title, layouts, slice(None)) for title, layouts in CONDITIONS
                   if layouts in (FAMILIAR, PAIRS) or layouts[0].startswith("all_")]
    comparisons.append(("Unseen pairs at −20 to −15 dB", PAIRS, slice(0, SNRS.index(-15) + 1)))
    for title, layouts, snrs in comparisons:
        means = averages(scores, layouts, snrs)
        panels.append((title, [100 * (means[a] - means[b]) for _, _, a, b in effects]))
    draw(panels, [(label, colour) for label, colour, _, _ in effects],
         "Which parts of EvidenceAxialNet improve detection?",
         "The first three rows add local averages to the basic model. The last adds refinement to both directions.",
         "Change in F1 percentage points for the same training seed   ·   Positive values favour the addition",
         output / "followup_ablation.svg", differences=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=Path(__file__).with_name("followup_scores.csv"))
    args = parser.parse_args()
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "channel_followup"})
    plot(read_scores(args.table), args.table.parent)
