# Can the models follow an unfamiliar signal width?

[Comparison PDF](comparison.pdf) · [Results across three runs](results.md) · [Per-SNR scores](scores.csv) · [Timing measurements](latency.json)

Previously, both models often filled the whole 31-bin channel footprint even when the signal occupied only 27 bins. This experiment changes the training examples and keeps both architectures intact. One bin is one column of the spectrogram.

## Main finding

Both models followed unfamiliar edges much more closely after varied training. On the earlier 27-bin test at +5 dB, FastUNet incorrectly filled **0.14%** of the newly empty edge pixels, down from **64.02%**. U-Net went from **94.80% to 0.12%**. Both still recovered over 99.99% of the true signal pixels in this test.

| Mean per-image F1 | FastUNet fixed | FastUNet varied | U-Net fixed | U-Net varied |
|---|---:|---:|---:|---:|
| Unseen 16, 22 and 27 bins, both placements | 0.7740 | 0.8569 | 0.7655 | 0.8592 |
| Unseen 9 bins, below training range | 0.5286 | 0.7564 | 0.5037 | 0.7541 |
| Original four layouts, 31 bins | 0.8853 | 0.8635 | 0.8872 | 0.8668 |
| Unseen channel pairs, 31 bins | 0.8963 | 0.8757 | 0.8941 | 0.8784 |
| Original four layouts, weak signals only | 0.5968 | 0.5189 | 0.6018 | 0.5233 |

The cost is concentrated at low SNR on full-width signals. From −20 to −15 dB on the original layouts, FastUNet predicted fewer extra pixels per image (607 down to 444) but missed more true pixels (526 up to 724). From −14 to +5 dB, its mean F1 on those same layouts fell by only 0.0051. The next experiment could increase the proportion of full-width examples from 25% to 50% and check both outcomes on fresh test draws.

![The same examples before and after varying the training data](edges.png)

Orange pixels show where a model drew too much signal. Green pixels show where it missed signal. These are the first images in three tests, using the seed 42 models. The first row revisits the [previous width experiment](../channel_activity/followup.md). The other rows show fresh examples at two noise levels. The tables average over all images and training seeds.

## What changed during training?

| Setting | Fixed training | Varied training |
|---|---|---|
| Signal widths in bins | 31 | 13, 19, 25 and 31 equally often |
| Position within each 31-bin region | Fills the region | Uniform among all starts that fit |
| Training images per SNR and layout | 600 | 150 per width, 600 total |
| Validation images per SNR and layout | 200 | 50 per width, 200 total |

Both experiments use 50 time steps × 100 frequency bins and the same simulated burst and noise distributions. The possible layouts are left, centre, right and all three channels. Each enabled channel switches on and off independently. Within an image the signals share one width, and each channel keeps its own position through all bursts. At 31 bins the original placement is preserved.

Both models train from scratch on 62,400 images for eight epochs, with 20,800 separate validation images. Each run uses batches of 64, FP32, Adam at 0.001 and binary cross-entropy plus soft Dice loss. Seeds 42, 43 and 44 change initial weights and shuffle order. Within a training condition all runs share the same data. Validation selects the epoch with the lowest loss and then the threshold with the highest mean per-image F1 on a grid from 0.05 to 0.95 in steps of 0.05. FastUNet uses its merged weights for testing.

## How to read the tests

- **Fresh widths.** Three channels carry signals. Widths 16, 22 and 27 lie between training widths. Each is tested both centred and randomly positioned. A random position can coincide with the centre. At even widths the centred placement leaves the extra idle bin on the right. The 9-bin centred test goes below the training range. The 31-bin case is a control. Within each SNR the eight conditions share burst schedules and noise draws.
- **Earlier tests.** We reuse exactly the same four familiar layouts, the three unseen channel pairs, and the matched 31- and 27-bin three-channel cases. The earlier 27-bin observation motivated this experiment. The fresh 27-bin test uses independent examples.
- **Scoring.** Every checkpoint sees the same 800 images per condition at each integer SNR from −20 to +5 dB. Pixel F1 is computed separately for each image and averaged. Each SNR contributes equally. Weak signals cover −20 through −15 dB. The spread across three seeds describes training variability on these fixed datasets.
- **Localisation.** The CSV reports extra and missed pixels per image. The missed fraction divides missed pixels by all true signal pixels. Edge overfill divides extra predictions in the newly empty part of the original 31-bin footprint by all such empty pixels, counting only rows where that channel transmits. Both fractions pool pixels within each condition and SNR. Full-width cases have no newly empty pixels, so the edge field is blank.

Width, position and the proportion of occupied pixels change together, and the two training sets use independent draws. This comparison measures their combined effect. The simulations keep the resolution, channel boundaries and activity law fixed. They do not establish performance on recorded radio traffic or on simultaneous signals of unequal widths.

## Inference

FastUNet has 120,681 deployed parameters, **93.74% fewer** than U-Net's 1,926,433. On the Ryzen 7 9800X3D, preparing the graph once was essential for the CPU speed advantage in these measurements. The GPU was a Radeon RX 9070 XT.

| Median forward time per batch | U-Net | FastUNet |
|---|---:|---:|
| CPU, one image, default execution | 10.378 ms | 64.015 ms |
| CPU, one image, prepared graph | 1.970 ms | 0.755 ms |
| GPU, one image | 1.874 ms | 1.195 ms |
| GPU, 64 images | 8.528 ms | 2.571 ms |

The timing comparison uses the new seed 42 checkpoints on the same computer after scoring finishes. Both models use FP32. Each profile uses three rounds of 30 warm-up calls and 100 measured calls per model. The median is time per whole batch with inputs already on the device. It excludes data transfer, graph preparation and mask thresholding. The prepared CPU path optimises each graph once before timing. Both CPU paths use four threads.

## Reproduce

Start from the [fixed-width mixed training runs and follow-up tests](../channel_activity/followup.md#reproduce). The evaluator needs the original test sets, both mixed-layout architectures at all three seeds, their training manifests and the earlier per-SNR table. Run from the repository root with NumPy, PyTorch and h5py. The report and drawing steps use Matplotlib and can run in a separate environment.

```powershell
python -m experiments.bandwidth.prepare
python -m experiments.bandwidth.train --device cuda
python -m experiments.bandwidth.evaluate --device cuda
python -m experiments.bandwidth.examples predict
python -m experiments.bandwidth.examples draw
python -m experiments.bandwidth.report
python -m experiments.channel_activity.benchmark_ablation --main-models --subset unet fast_unet --model-dir runs/bandwidth/models/42 --output experiments/bandwidth/latency.json
```

On this AMD system PyTorch calls the ROCm device `cuda`. Training and scoring also accept `--device cpu`. For CPU-only timing add `--profiles cpu1 cpu1_prepared`. Rerunning the training and evaluation commands resumes matching saved work. Pass `--wait` to evaluation to score checkpoints as they finish. Run timing separately after all other work has stopped.

Large arrays, model checkpoints and intermediate scores stay under `runs/bandwidth/`. Training and validation use separate simulation seeds 2026120401 and 2026120402. Fresh tests use 20261206. The comparison PDF and results tables can be rebuilt from the score CSV alone.
