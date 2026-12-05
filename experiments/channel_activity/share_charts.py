"""Export the saved channel experiment as concise performance and speed PDFs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .plot_results import HERE, MODELS, SCENARIOS, make_figure


ROOT = HERE.parents[1]
OUTPUT = ROOT / "output/pdf"
PREVIEWS = ROOT / "tmp/pdfs/channel_activity"
EXTRA_MODELS = {
    "no_evidence": ("Evidence without evidence maps", "#A76F19"),
    "no_refinement": ("Evidence without refinement", "#4B7EBD"),
    "neither": ("Evidence without either", "#7F8995"),
}
STYLE = {name: (value[0], value[1]) for name, value in MODELS.items()} | EXTRA_MODELS
MAIN = ("unet", "fast_unet", "evidence_axial", "fcnn")
ALL = (*MAIN, *EXTRA_MODELS)


def read_table(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def canvas(title, subtitle):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=.26, right=.96, top=.80, bottom=.12, wspace=1.35, hspace=.47)
    fig.text(.06, .95, title, fontsize=21, weight="bold", color="#172B42")
    fig.text(.06, .90, subtitle, fontsize=10.5, color="#526173")
    for ax in axes.flat:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9AA7B2")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.tick_params(colors="#334655", labelsize=9)
        ax.grid(axis="x", color="#E1E6EA", linewidth=.6)
        ax.set_axisbelow(True)
    return fig, axes


def bars(ax, names, values, title, xlabel, digits=3, maximum=None):
    if not all(np.isfinite(values)) or min(values) < 0:
        raise ValueError(f"Invalid values for {title}")
    y = np.arange(len(names))
    ax.barh(y, values, height=.57, color=[STYLE[name][1] for name in names])
    ax.set_yticks(y, [STYLE[name][0] for name in names], fontsize=8.6)
    ax.invert_yaxis()
    limit = maximum or max(values) * 1.30
    ax.set_xlim(0, limit)
    for row, value in enumerate(values):
        ax.text(value + limit * .025, row, f"{value:.{digits}f}", va="center",
                fontsize=9, color="#172B42")
    ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#172B42", pad=12)
    ax.set_xlabel(xlabel, fontsize=10)


def save_page(pdf, fig, preview):
    pdf.savefig(fig)
    fig.savefig(PREVIEWS / preview, dpi=130, facecolor="white")
    plt.close(fig)


def performance():
    with PdfPages(OUTPUT / "Channel Activity - Performance.pdf") as pdf:
        for filename, title, preview in (
            ("mixed_f1_by_snr.csv", "Detection after mixed-channel training", "mixed_snr.png"),
            ("f1_by_snr.csv", "Detection after centre-only training", "original_snr.png"),
        ):
            fig = make_figure(read_table(filename), PREVIEWS / preview, title)
            pdf.savefig(fig)

        scores = {(row["scenario"], row["model"]): float(row["f1"])
                  for row in read_table("overall_scores.csv") if row["training"] == "mixed"}
        if set(scores) != {(scene, name) for scene in SCENARIOS for name in ALL}:
            raise ValueError("Expected all seven mixed models in all four scenarios")
        fig, axes = canvas("All seven models after mixed training",
                           "Mean per-image pixel F1 across -20 to +5 dB  |  20,800 test images per layout")
        for ax, (scene, title) in zip(axes.flat, SCENARIOS.items()):
            bars(ax, ALL, [scores[scene, name] for name in ALL], title, "F1 score",
                 digits=4, maximum=1.16)
            ax.set_xticks([0, .25, .5, .75, 1])
        save_page(pdf, fig, "all_models_f1.png")


def latency():
    main = json.loads((HERE / "model_latency.json").read_text(encoding="utf-8"))
    ablation = json.loads((HERE / "ablation_latency.json").read_text(encoding="utf-8"))
    with PdfPages(OUTPUT / "Channel Activity - Inference Speed.pdf") as pdf:
        fig, axes = canvas("Inference speed after mixed training",
                           "Median milliseconds per batch  |  FP32  |  4 CPU threads / AMD RX 9070 XT")
        for ax, profile, title in zip(
            axes.flat,
            ("cpu1_prepared", "gpu1", "cpu1", "gpu64"),
            ("CPU - 1 image, prepared graph", "GPU - 1 image",
             "CPU - 1 image, ordinary execution", "GPU - 64 images together"),
        ):
            models = main["profiles"][profile]["variants"]
            bars(ax, MAIN, [models[name]["median_batch_ms"] for name in MAIN],
                 title, "Milliseconds per batch (lower is faster)")
        fig.text(.06, .025, "Forward pass only. Data transfers, mask thresholding and FCNN box-to-mask decoding excluded.",
                 color="#526173", fontsize=9)
        save_page(pdf, fig, "main_model_speed.png")

        variants = ("evidence_axial", *EXTRA_MODELS)
        fig, axes = canvas("Which EvidenceAxialNet components cost time?",
                           "Four variants timed together in a separate session  |  FP32  |  4 CPU threads / AMD RX 9070 XT")
        for ax, profile, title in zip(
            list(axes.flat)[:3], ("cpu1", "gpu1", "gpu64"),
            ("CPU - 1 image, ordinary execution", "GPU - 1 image", "GPU - 64 images together"),
        ):
            models = ablation["profiles"][profile]["variants"]
            values = [models["evidence" if name == "evidence_axial" else name]["median_batch_ms"]
                      for name in variants]
            bars(ax, variants, values, title, "Milliseconds per batch (lower is faster)")
        sizes = {row["model"]: int(row["parameters"]) for row in read_table("ablation.csv")}
        bars(axes.flat[3], variants, [sizes[name] / 1000 for name in variants],
             "Model size", "Parameters (thousands)", digits=2)
        fig.text(.06, .025, "Forward pass timings exclude data transfers and prediction postprocessing.",
                 color="#526173", fontsize=9)
        save_page(pdf, fig, "ablation_speed.png")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.unicode_minus": False})
    performance()
    latency()
    print("Saved performance and inference speed PDFs.")


if __name__ == "__main__":
    main()
