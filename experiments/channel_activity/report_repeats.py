"""Summarise variation between training runs and paired changes in mean F1."""

import csv
from pathlib import Path
from statistics import mean, stdev


HERE = Path(__file__).resolve().parent
NAMES = {
    "unet": "Original U-Net",
    "fast": "FastUNet",
    "evidence": "Full EvidenceAxialNet",
    "no_refinement": "Both directions, no refinement",
    "time_only": "Time only",
    "frequency_only": "Frequency only",
    "neither": "Neither direction",
}
GROUPS = {
    "Familiar": ("centre", "left", "right", "all"),
    "Two bands": ("left_centre", "centre_right", "left_right"),
    "Three bands": ("all_standard",),
    "Longer bursts": ("all_long_bursts",),
    "Wider gaps": ("all_wide_guards",),
}
SEEDS = (42, 43, 44)
SNRS = range(-20, 6)


def load():
    scores = {}
    with (HERE / "followup_scores.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = int(row["seed"]), row["model"], row["scenario"], int(row["snr_db"])
            score = float(row["f1"])
            if key in scores or int(row["images"]) != 800 or not 0 <= score <= 1:
                raise ValueError(f"Invalid record {key}")
            scores[key] = score
    if len(scores) != len(SEEDS) * len(NAMES) * sum(map(len, GROUPS.values())) * len(SNRS):
        raise ValueError("Expected all three training seeds, seven models and ten conditions")
    return scores


def main():
    scores = load()

    def by_seed(model, group, snrs=SNRS):
        return [mean(scores[seed, model, scene, snr] for scene in GROUPS[group] for snr in snrs)
                for seed in SEEDS]

    lines = [
        "# What happens when two channels carry signals?",
        "",
        "The models learned from images with one or three active bands. The two-band tests cover"
        " left and centre, centre and right, and left and right. Each band switches independently.",
        "",
        "[Channel comparisons](followup_generalisation.svg) · "
        "[Time and frequency comparisons](followup_ablation.svg) · [Scores by SNR](followup_scores.csv)",
        "",
        "FastUNet and U-Net handled the unseen channel pairs well. Their average F1 scores differed by "
        "only 0.0022, and the leader changed between runs. The clearest shared problem appeared when "
        "the signals became narrower. All four main models drew the edges too far apart, even at high SNR.",
        "",
        "Removing EvidenceAxialNet's final neighbour correction made little difference across the three runs. "
        "The local time and frequency averages helped on familiar layouts, but their benefit depended on "
        "the test. Using both lowered mean F1 on unseen pairs by 0.55 percentage points compared with "
        "using neither, with the direction of the change varying between runs.",
    ]
    for title, snrs in (("All SNRs, −20 to +5 dB", SNRS), ("Weak signals, −20 to −15 dB", range(-20, -14))):
        lines.extend(["", "## " + title, "",
                      "Each cell gives mean pixel F1 ± the sample standard deviation across three training seeds.",
                      "", "| Model | " + " | ".join(GROUPS) + " |", "|---|" + "---:|" * len(GROUPS)])
        for model, label in NAMES.items():
            cells = []
            for group in GROUPS:
                values = by_seed(model, group, snrs)
                cells.append(f"{mean(values):.4f} ± {stdev(values):.4f}")
            lines.append("| " + label + " | " + " | ".join(cells) + " |")

    lines.extend(["", "## Did the same change help in each run?", "",
                  "Each number is a change in F1 percentage points on the two-band tests. "
                  "Positive values favour the change. Each comparison uses the same training seed and test images.",
                  "", "| Change | Seed 42 | Seed 43 | Seed 44 | Mean |", "|---|---:|---:|---:|---:|"])
    for label, first, second in [
        ("Replace U-Net with FastUNet", "unet", "fast"),
        ("Remove refinement from the full model", "evidence", "no_refinement"),
        ("Add time averages alone", "neither", "time_only"),
        ("Add frequency averages alone", "neither", "frequency_only"),
        ("Add both sets of averages", "neither", "no_refinement"),
        ("Add time averages to frequency averages", "frequency_only", "no_refinement"),
    ]:
        changes = [100 * (b - a) for a, b in zip(by_seed(first, "Two bands"), by_seed(second, "Two bands"))]
        lines.append("| " + label + " | " + " | ".join(f"{d:+.3f}" for d in [*changes, mean(changes)]) + " |")

    with (HERE / "gap_scores.csv").open(newline="", encoding="utf-8") as source:
        gaps = list(csv.DictReader(source))
    lines.extend(["", "## Where the models made mistakes", "",
        "At +5 dB we narrowed each signal from 31 to 27 frequency bins, leaving two extra empty "
        "columns on each side. The table averages the three runs on the same 800 images. The last column "
        "shows how often a model still labelled those newly empty pixels as occupied during transmissions. "
        "[Individual runs](gap_scores.csv)", "",
        "| Model | True signal pixels recovered | Newly empty edge pixels marked as signal |",
        "|---|---:|---:|"])
    for model in ("unet", "fast", "evidence", "no_refinement"):
        rows = [row for row in gaps if row["model"] == model]
        if sorted(int(row["seed"]) for row in rows) != list(SEEDS):
            raise ValueError(f"Missing or repeated edge measurements for {model}")
        recall = mean(float(row["recall"]) for row in rows)
        edge_fill = mean(float(row["edge_fill"]) for row in rows)
        lines.append(f"| {NAMES[model]} | {recall:.3%} | {edge_fill:.1%} |")
    lines.extend([
        "", "![Orange marks extra predicted pixels](narrower_signals.png)",
        "", "## How to read the comparisons", "",
        "The familiar score averages the original four layouts equally. Compare longer bursts and wider gaps "
        "with the fresh three-band control. Longer bursts raise the minimum on-time from 10 to 20 rows. "
        "Wider gaps narrow each usable band from 31 to 27 columns. These changes also affect how much of "
        "each image contains a signal, which can change F1.",
        "",
        "The direction tests use EvidenceAxialNet with refinement removed. Time averages look for activity "
        "before and after a pixel at the same frequency. Frequency averages look across nearby frequencies "
        "at the same time. The original design uses two time windows and four frequency windows, so changing "
        "the direction also changes the number of input features.",
        "",
        "All runs use the same 62,400 training and 20,800 validation images, eight epochs and batches of 64. "
        "Seeds change initial weights and example order. Validation selects the checkpoint and threshold. "
        "Each test condition has 800 images at each of 26 SNRs on a simulated 50 × 100 grid. "
        "The new conditions share random draws within each example. Three seeds give an initial estimate "
        "of variation on this fixed dataset.",
        "",
        "## Reproduce", "",
        "Start with the saved mixed-training experiment, including its seed 42 checkpoints, test scores "
        "and data. Run from the repository root. The plotting step requires Matplotlib.",
        "", "```powershell",
        "python -m experiments.channel_activity.new_conditions",
        "python -m experiments.channel_activity.repeat --device cuda",
        "python -m experiments.channel_activity.score_repeats --device cuda",
        "python -m experiments.channel_activity.inspect_gaps measure",
        "python -m experiments.channel_activity.inspect_gaps draw",
        "python -m experiments.channel_activity.plot_followup",
        "python -m experiments.channel_activity.report_repeats",
        "```", ""])
    (HERE / "followup.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
