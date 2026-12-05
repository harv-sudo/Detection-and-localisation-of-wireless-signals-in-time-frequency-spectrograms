"""Rebuild the one-page comparison and results from scores.csv alone."""

import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs/bandwidth"
MODELS = {"fast": "FastUNet", "unet": "U-Net"}
TRAINING = ("fixed", "varied")
SEEDS = (42, 43, 44)
ALL = range(-20, 6)
WEAK = range(-20, -14)
INTERMEDIATE = (16, 22, 27)
CENTRED = {f"{w} bins, centred": (f"centred_{w}",) for w in (9, *INTERMEDIATE, 31)}
SHIFTED = {f"{w} bins, random": (f"random_{w}",) for w in INTERMEDIATE}
PREVIOUS = {
    "Four original layouts": ("centre", "left", "right", "all"),
    "Three channel pairs": ("left_centre", "centre_right", "left_right"),
    "31 bins, earlier test": ("all_standard",),
    "27 bins, earlier test": ("all_wide_guards",),
}
GROUPS = {**CENTRED, **SHIFTED, **PREVIOUS}
EDGES = {label: cases for label, cases in GROUPS.items()
         if (label in CENTRED and cases != ("centred_31",)) or label in SHIFTED
         or cases == ("all_wide_guards",)}


def load(path):
    """Reject incomplete or mixed runs before writing a report."""
    cases = [case for group in GROUPS.values() for case in group]
    remaining = set(product(MODELS, TRAINING, SEEDS, cases, ALL))
    data = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            case = row["scenario"]
            key = row["model"], row["training"], int(row["seed"]), case, int(row["snr_db"])
            if key not in remaining or int(row["images"]) != 800:
                raise ValueError(f"Unexpected or duplicate row, or incorrect image count at {key}")
            remaining.remove(key)
            fields = ["f1", "missed_fraction"]
            if (case,) in EDGES.values():
                fields.append("edge_overfill")
            data[key] = {name: float(row[name]) for name in fields}
            if not all(0 <= value <= 1 for value in data[key].values()):
                raise ValueError(f"Invalid fraction at {key}")
    if remaining:
        raise ValueError(f"Missing {len(remaining)} rows, including {min(remaining)}")
    return data


def scores(data, model, cases, snrs=ALL, metric="f1"):
    """Average equally within each seed before measuring variation across seeds."""
    return [
        [mean(data[model, training, seed, case, snr][metric]
              for case, snr in product(cases, snrs)) for seed in SEEDS]
        for training in TRAINING
    ]


def markdown(data):
    between = tuple(f"{p}_{w}" for p, w in product(("centred", "random"), INTERMEDIATE))

    def change(model, cases):
        fixed, varied = scores(data, model, cases)
        return f"{100 * (mean(varied) - mean(fixed)):+.2f}"

    lines = [
        "# Detecting narrower signals",
        "", "[One-page comparison](comparison.pdf) · [Scores by seed and SNR](scores.csv) · "
        "[Protocol and timing](README.md)", "",
        "Fixed training used 31-bin signals. Varied training used 13, 19, 25 and 31 bins "
        "and randomised each signal’s position within its channel. The comparison measures "
        "both changes together. The 16-, 22- and 27-bin tests fall between training widths. "
        "The 9-bin signals are narrower than any training example.",
        "",
        "Across all SNRs, changing the training data shifted mean F1 by the following percentage "
        "points. The 16–27 column averages the three intermediate widths and both placements equally.",
        "",
        "| Model | 16–27 bins | 9 bins | Original layouts | Channel pairs |",
        "|---|---:|---:|---:|---:|",
        *(f"| {name} | {change(model, between)} | {change(model, ('centred_9',))} | "
          f"{change(model, PREVIOUS['Four original layouts'])} | {change(model, PREVIOUS['Three channel pairs'])} |"
          for model, name in MODELS.items()),
        "",
        "Detailed tables below give the mean ± sample standard deviation across training seeds 42, 43 "
        "and 44 on the same simulated tests. This spread describes variation between runs. "
        "Each scenario has 800 images per signal-to-noise ratio (SNR).",
        "",
        "## Pixel F1", "",
        "Higher is better. We average F1 per image, weighting SNRs and layouts equally within "
        "each seed. Changes are varied minus fixed in F1 percentage points, paired by seed. "
        "The first eight rows use fresh three-channel images. The remaining rows reuse the "
        "earlier tests. The four original layouts use left, centre, right or all channels. "
        "Neither training set includes two-channel layouts.",
    ]
    for title, snrs in [("All SNRs (−20 to +5 dB)", ALL), ("Weak signals (−20 to −15 dB)", WEAK)]:
        lines.extend(["", f"### {title}", "",
                      "| Test | FastUNet fixed | Varied | Change (pp) | U-Net fixed | Varied | Change (pp) |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for label, cases in GROUPS.items():
            cells = [label]
            for model in MODELS:
                fixed, varied = scores(data, model, cases, snrs)
                diff = [100 * (v - f) for f, v in zip(fixed, varied)]
                cells += [f"{mean(s):.4f} ± {stdev(s):.4f}" for s in (fixed, varied)]
                cells.append(f"{mean(diff):+.2f} ± {stdev(diff):.2f}")
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "", "## Edge errors at +5 dB", "",
        "Lower is better for both percentages. **Overfill** measures the share of newly empty "
        "pixels inside the original 31-bin span that the detector marked occupied while that "
        "channel was transmitting. **Missed** measures the share of true signal pixels it left "
        "empty. Each rate pools pixels within a run. A full-width signal has no newly empty edges.",
        "", "| Test | Model | Overfill % fixed | Varied | Missed % fixed | Varied |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for label, cases in EDGES.items():
        for model, name in MODELS.items():
            cells = [label, name]
            for metric in ("edge_overfill", "missed_fraction"):
                for s in scores(data, model, cases, [5], metric):
                    cells.append(f"{100 * mean(s):.3f} ± {100 * stdev(s):.3f}")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def chart(data, pdf, png):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcParams["pdf.fonttype"] = 42
    ink, muted, grid = "#162e43", "#465b6c", "#d4dfe5"
    colours = ("#a34712", "#006d79")
    fig = plt.figure(figsize=(10, 11.5))

    def text(x, y, value, size=10, colour=ink, bold=False, align="left"):
        fig.text(x, y, value, fontsize=size, color=colour, ha=align, va="center",
                 weight="bold" if bold else "normal")

    def rule(y):
        fig.add_artist(Line2D([.05, .95], [y, y], color=grid, lw=.8))

    def pair(x, y, samples, percent=False):
        text(x, y, "→", 9, muted, align="center")
        for s, colour, dx, align in zip(samples, colours, (-.011, .011), ("right", "left")):
            value = mean(s)
            label = f"{100 * value:.2f}" if percent else f"{value:.3f}"
            if percent and 0 < 100 * value < .005:
                label = "<0.01"
            text(x + dx, y, label, 9, colour, align=align)

    text(.05, .956, "Can the models follow a narrower signal?", 22, bold=True)
    text(.05, .919, "Training used simulated spectrograms with one or three channels enabled. "
         "Each comparison uses the same test images.", 10, muted)
    text(.05, .888, "●   Fixed training used 31 bins", 11, colours[0], True)
    text(.361, .888, "◆   Varied training used 13, 19, 25 and 31 bins at random positions", 11, colours[1], True)
    rule(.861)
    text(.05, .832, "How closely did the predictions match the signal?", 15, bold=True)
    text(.05, .804, "Higher F1 is better. All SNRs cover −20 to +5 dB. Weak signals cover −20 to −15 dB. "
         "Arrows read from fixed to varied training.", 10, muted)
    text(.05, .779, "The first eight tests use three channels. Widths of 16, 22 and 27 bins fall between training widths. "
         "The 9-bin test goes below the training range.", 9, muted)
    ys = [.691 - .026 * i - .012 * (i >= 5) - .012 * (i >= 8) for i in range(len(GROUPS))]
    text(.05, .719, "Test", 10, bold=True)
    for i, (label, y) in enumerate(zip(GROUPS, ys)):
        if i in (5, 8):
            rule(y + .019)
        text(.05, y, label)

    for model, x in zip(MODELS, (.22, .605)):
        text(x + .172, .747, MODELS[model], 13, bold=True, align="center")
        text(x + .068, .719, "F1 at all SNRs", 9, muted, align="center")
        text(x + .184, .719, "All SNRs", 9, muted, align="center")
        text(x + .299, .719, "Weak signals", 9, muted, align="center")
        ax = fig.add_axes([x, ys[-1] - .014, .133, ys[0] - ys[-1] + .028])
        ax.set(xlim=(-.03, 1.03), ylim=(ys[-1] - .014, ys[0] + .014),
               yticks=[], xticks=[0, .5, 1], xticklabels=["0", "0.5", "1"])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=muted, labelsize=8)
        ax.grid(axis="x", color=grid, lw=.7)
        for cases, y in zip(GROUPS.values(), ys):
            both = scores(data, model, cases)
            pair(x + .184, y, both)
            pair(x + .299, y, scores(data, model, cases, WEAK))
            ax.plot(list(map(mean, both)), [y, y], lw=1.6, color="#91a5b1")
            for s, colour, marker, size in zip(both, colours, ("o", "D"), (7, 4.7)):
                ax.errorbar(mean(s), y, xerr=stdev(s), fmt=marker, color=colour, ms=size,
                            mec="white", mew=.6, lw=1, capsize=2)
    text(.05, .344, "The four original layouts and three channel pairs use 31 bins. "
         "The two earlier three-channel tests compare full and narrower signals.", 9, muted)
    rule(.322)
    text(.05, .295, "Where did the models make mistakes at +5 dB?", 15, bold=True)
    text(.05, .268, "Overfill measures newly empty edges marked occupied during transmission. "
         "Missed measures true signal pixels left empty. Lower is better.", 9, muted)
    text(.05, .236, "Test", bold=True)
    for i, label in enumerate(EDGES):
        text(.05, .210 - .021 * i, label, 9)
    for model, x in zip(MODELS, (.22, .605)):
        for offset, metric, label in [(.084, "edge_overfill", "overfill"), (.262, "missed_fraction", "missed")]:
            text(x + offset, .236, f"{MODELS[model]} {label} (%)", 9, bold=True, align="center")
            for i, cases in enumerate(EDGES.values()):
                pair(x + offset, .210 - .021 * i, scores(data, model, cases, [5], metric), percent=True)
    rule(.045)
    text(.05, .025, "Means across three training seeds. Whiskers show ±1 sample SD and may be smaller than the markers. "
         "F1 averages images equally, with 800 per test and SNR.", 8, muted)
    fig.savefig(pdf, metadata={"Title": "Detecting narrower signals", "CreationDate": None})
    fig.savefig(png, dpi=180)
    plt.close(fig)


def report(directory=HERE, run=RUN):
    data = load(directory / "scores.csv")
    run.mkdir(parents=True, exist_ok=True)
    chart(data, directory / "comparison.pdf", run / "comparison.png")
    (directory / "results.md").write_text(markdown(data), encoding="utf-8")


if __name__ == "__main__":
    report()
