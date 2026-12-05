"""Check where predictions spill into newly idle pixels at +5 dB across training seeds."""

import argparse
import csv
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs/channel_followup"
EXAMPLES = RUN / "gap_examples.npz"
MODELS = {"unet": "Original U-Net", "fast": "FastUNet", "evidence": "EvidenceAxialNet",
          "no_refinement": "Without refinement"}


def measure():
    import torch
    from .repeat import SEEDS, make_model, model_directory

    torch.set_num_threads(2)
    with np.load(RUN / "data/snr_+5.npz") as data:
        old = data["all_standard_clean"].astype(bool)
        truth = data["all_wide_guards_clean"].astype(bool)
        inputs = torch.from_numpy(data["all_wide_guards_noisy"]).float().unsqueeze(1)
    added_gap = old & ~truth
    if (truth & ~old).any() or len(truth) != 800:
        raise ValueError("Expected paired narrow and standard signals")
    result = {"truth": truth[0], "standard": old[0]}
    rows = []
    for name in MODELS:
        deployed = name == "fast"
        rates = []
        for seed in SEEDS:
            path = model_directory(seed, name) / ("deploy.pt" if deployed else "best.pt")
            state = torch.load(path, map_location="cpu", weights_only=True)
            model = make_model(name, deploy=deployed)
            model.load_state_dict(state["model_state_dict"])
            model.eval()
            with torch.inference_mode():
                scores = torch.cat([model(batch).sigmoid() for batch in inputs.split(64)])
            predicted = (scores[:, 0] > state["threshold"]).numpy()
            if seed == 42:
                result[name] = predicted[0]
            false_positives = predicted & ~truth
            spill = (predicted & added_gap).sum()
            rate = spill / added_gap.sum()
            rates.append(rate)
            rows.append(dict(model=name, seed=seed, edge_fill=rate,
                             edge_share_of_false_positives=spill / max(1, false_positives.sum()),
                             recall=(predicted & truth).sum() / truth.sum()))
        result[name + "_edge_fill"] = np.mean(rates)
    with (HERE / "gap_scores.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(EXAMPLES, **result)


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    with np.load(EXAMPLES) as source:
        data = dict(source)
    truth = data["truth"]
    colours = ["#f1f4f8", "#143e66", "#d95c16", "#008b80"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.9))
    fig.subplots_adjust(left=.055, right=.95, top=.80, bottom=.17, wspace=.13, hspace=.38)
    fig.text(.055, .93, "Do the models follow a narrower signal?", fontsize=20, weight="bold", color="#172b42")
    fig.text(.055, .875, "First three-band example at +5 dB, seed 42. Frequency runs across the image and time runs down.",
             fontsize=11, color="#46586a")
    panels = [("Width used in training · 31 bins", data["standard"]),
              ("Actual narrower signal · 27 bins", truth)]
    for name, label in MODELS.items():
        predicted = data[name]
        image = np.zeros_like(truth, dtype=int)
        image[predicted & truth] = 1
        image[predicted & ~truth] = 2
        image[~predicted & truth] = 3
        panels.append((label, image))
    for ax, (title, pixels) in zip(axes.flat, panels):
        ax.imshow(pixels, cmap=ListedColormap(colours), vmin=0, vmax=3, interpolation="nearest")
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color="#172b42")
        ax.set_axis_off()
    labels = ["Idle", "Signal", "Extra predicted pixels", "Missed signal pixels"]
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#ccd4de", label=s) for c, s in zip(colours, labels)],
               loc="lower center", bbox_to_anchor=(.5, .09), ncol=4, frameon=False)
    rates = [data[name + "_edge_fill"] * 100 for name in MODELS]
    fig.text(.055, .048, f"Averaged across three runs on 800 images, the four models marked {min(rates):.1f}% to {max(rates):.1f}% "
             "of the newly idle edge pixels as signal.", color="#46586a", fontsize=11)
    fig.savefig(HERE / "narrower_signals.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("measure", "draw"))
    args = parser.parse_args()
    if args.step == "measure":
        measure()
    else:
        draw()
