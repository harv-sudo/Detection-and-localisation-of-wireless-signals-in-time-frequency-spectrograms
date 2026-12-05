"""Show the first image in each named test, using training seed 42 throughout."""

import argparse
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs"
CACHE = RUNS / "bandwidth/examples.npz"
CASES = (
    ("channel_followup/data", "all_wide_guards", 5, "27 bins, centred"),
    ("bandwidth/test", "random_16", 5, "16 bins, shifted"),
    ("bandwidth/test", "random_16", -16, "16 bins, shifted"),
)


def predict():
    import torch
    from experiments.channel_activity.evaluate import load_mixed_models

    torch.set_num_threads(4)
    samples = []
    for folder, scenario, snr, _ in CASES:
        with np.load(RUNS / folder / f"snr_{snr:+d}.npz") as data:
            samples.append([data[scenario + "_" + k][0].copy() for k in ("noisy", "clean")])
    noisy, clean = np.stack(samples).astype(bool).transpose(1, 0, 2, 3)
    inputs = torch.from_numpy(noisy).float().unsqueeze(1)
    result = {"noisy": noisy, "clean": clean}
    for training, folder in (("fixed", "channel_activity/mixed_models"),
                             ("varied", "bandwidth/models/42")):
        models, info = load_mixed_models(torch.device("cpu"), RUNS / folder, ("unet", "fast_unet"))
        with torch.inference_mode():
            for name, model in models.items():
                result[training + "_" + name] = (
                    model(inputs)[:, 0].sigmoid() > info[name]["threshold"]
                ).numpy()
    np.savez_compressed(CACHE, **result)


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    with np.load(CACHE) as source:
        arrays = dict(source)
    colours = ["#edf1f5", "#183e65", "#e67424", "#00a99d"]
    titles = ["Noisy input", "True signal", "U-Net · fixed", "U-Net · varied",
              "FastUNet · fixed", "FastUNet · varied"]
    keys = ["noisy", "clean", "fixed_unet", "varied_unet", "fixed_fast_unet", "varied_fast_unet"]
    fig, axes = plt.subplots(len(CASES), len(keys), figsize=(15, 6.7))
    fig.subplots_adjust(left=.025, right=.975, top=.81, bottom=.13, hspace=.58, wspace=.09)
    fig.text(.025, .92, "Where do the predicted edges fall?", fontsize=21, weight="bold", color="#172b42")
    fig.text(.025, .86, "The first column shows the noisy input. Frequency runs across each image and time runs down.",
             fontsize=12, color="#43566a")
    for row, (_, _, snr, label) in enumerate(CASES):
        truth = arrays["clean"][row]
        for col, key in enumerate(keys):
            ax = axes[row, col]
            pred = arrays[key][row]
            pixels = pred.astype(np.uint8)
            if col >= 2:
                pixels[pred & ~truth] = 2
                pixels[~pred & truth] = 3
            ax.imshow(pixels, cmap=ListedColormap(colours), vmin=0, vmax=3, interpolation="nearest")
            ax.set_axis_off()
            title = titles[col] if col else f"{snr:+d} dB · {label}"
            ax.set_title(title, loc="left", fontsize=10, color="#172b42", weight="bold")
    labels = ["Idle", "Occupied", "Extra prediction", "Missed signal"]
    fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(colours, labels)],
               loc="lower left", bbox_to_anchor=(.018, .015), ncol=4, frameon=False, fontsize=11)
    fig.text(.975, .046, "First test image per condition   /   Training seed 42",
             ha="right", color="#43566a", fontsize=10)
    fig.savefig(HERE / "edges.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("predict", "draw"))
    (predict if parser.parse_args().step == "predict" else draw)()
