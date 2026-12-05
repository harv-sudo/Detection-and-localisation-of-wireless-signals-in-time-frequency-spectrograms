# What happens when two channels carry signals?

The models learned from images with one or three active bands. The two-band tests cover left and centre, centre and right, and left and right. Each band switches independently.

[Channel comparisons](followup_generalisation.svg) · [Time and frequency comparisons](followup_ablation.svg) · [Scores by SNR](followup_scores.csv)

FastUNet and U-Net handled the unseen channel pairs well. Their average F1 scores differed by only 0.0022, and the leader changed between runs. The clearest shared problem appeared when the signals became narrower. All four main models drew the edges too far apart, even at high SNR.

Removing EvidenceAxialNet's final neighbour correction made little difference across the three runs. The local time and frequency averages helped on familiar layouts, but their benefit depended on the test. Using both lowered mean F1 on unseen pairs by 0.55 percentage points compared with using neither, with the direction of the change varying between runs.

## All SNRs, −20 to +5 dB

Each cell gives mean pixel F1 ± the sample standard deviation across three training seeds.

| Model | Familiar | Two bands | Three bands | Longer bursts | Wider gaps |
|---|---:|---:|---:|---:|---:|
| Original U-Net | 0.8872 ± 0.0011 | 0.8941 ± 0.0027 | 0.9095 ± 0.0007 | 0.9095 ± 0.0011 | 0.8416 ± 0.0020 |
| FastUNet | 0.8853 ± 0.0002 | 0.8963 ± 0.0008 | 0.9059 ± 0.0004 | 0.9086 ± 0.0013 | 0.8461 ± 0.0024 |
| Full EvidenceAxialNet | 0.8830 ± 0.0012 | 0.8689 ± 0.0035 | 0.9070 ± 0.0030 | 0.9206 ± 0.0044 | 0.8438 ± 0.0026 |
| Both directions, no refinement | 0.8829 ± 0.0013 | 0.8693 ± 0.0038 | 0.9065 ± 0.0032 | 0.9198 ± 0.0041 | 0.8429 ± 0.0020 |
| Time only | 0.8798 ± 0.0012 | 0.8723 ± 0.0056 | 0.9056 ± 0.0028 | 0.9193 ± 0.0044 | 0.8494 ± 0.0081 |
| Frequency only | 0.8820 ± 0.0006 | 0.8711 ± 0.0060 | 0.9068 ± 0.0023 | 0.9189 ± 0.0034 | 0.8448 ± 0.0012 |
| Neither direction | 0.8790 ± 0.0009 | 0.8747 ± 0.0054 | 0.9055 ± 0.0032 | 0.9174 ± 0.0076 | 0.8468 ± 0.0036 |

## Weak signals, −20 to −15 dB

Each cell gives mean pixel F1 ± the sample standard deviation across three training seeds.

| Model | Familiar | Two bands | Three bands | Longer bursts | Wider gaps |
|---|---:|---:|---:|---:|---:|
| Original U-Net | 0.6018 ± 0.0053 | 0.6295 ± 0.0083 | 0.6657 ± 0.0037 | 0.6779 ± 0.0050 | 0.5986 ± 0.0078 |
| FastUNet | 0.5968 ± 0.0022 | 0.6307 ± 0.0029 | 0.6581 ± 0.0020 | 0.6746 ± 0.0048 | 0.5956 ± 0.0025 |
| Full EvidenceAxialNet | 0.5868 ± 0.0042 | 0.6025 ± 0.0027 | 0.6882 ± 0.0116 | 0.7373 ± 0.0196 | 0.6265 ± 0.0086 |
| Both directions, no refinement | 0.5865 ± 0.0049 | 0.6020 ± 0.0041 | 0.6851 ± 0.0127 | 0.7352 ± 0.0189 | 0.6237 ± 0.0096 |
| Time only | 0.5817 ± 0.0012 | 0.6038 ± 0.0006 | 0.6869 ± 0.0143 | 0.7350 ± 0.0213 | 0.6264 ± 0.0111 |
| Frequency only | 0.5836 ± 0.0008 | 0.6015 ± 0.0049 | 0.6880 ± 0.0073 | 0.7343 ± 0.0120 | 0.6255 ± 0.0055 |
| Neither direction | 0.5786 ± 0.0033 | 0.6044 ± 0.0052 | 0.6853 ± 0.0144 | 0.7297 ± 0.0289 | 0.6251 ± 0.0103 |

## Did the same change help in each run?

Each number is a change in F1 percentage points on the two-band tests. Positive values favour the change. Each comparison uses the same training seed and test images.

| Change | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---:|---:|---:|---:|
| Replace U-Net with FastUNet | -0.139 | +0.410 | +0.387 | +0.219 |
| Remove refinement from the full model | +0.106 | -0.014 | +0.028 | +0.040 |
| Add time averages alone | -0.262 | -0.243 | -0.217 | -0.241 |
| Add frequency averages alone | -0.400 | -0.478 | -0.206 | -0.361 |
| Add both sets of averages | +0.227 | -1.258 | -0.619 | -0.550 |
| Add time averages to frequency averages | +0.627 | -0.780 | -0.413 | -0.188 |

## Where the models made mistakes

At +5 dB we narrowed each signal from 31 to 27 frequency bins, leaving two extra empty columns on each side. The table averages the three runs on the same 800 images. The last column shows how often a model still labelled those newly empty pixels as occupied during transmissions. [Individual runs](gap_scores.csv)

| Model | True signal pixels recovered | Newly empty edge pixels marked as signal |
|---|---:|---:|
| Original U-Net | 100.000% | 94.8% |
| FastUNet | 99.999% | 64.0% |
| Full EvidenceAxialNet | 100.000% | 79.2% |
| Both directions, no refinement | 100.000% | 80.8% |

![Orange marks extra predicted pixels](narrower_signals.png)

## How to read the comparisons

The familiar score averages the original four layouts equally. Compare longer bursts and wider gaps with the fresh three-band control. Longer bursts raise the minimum on-time from 10 to 20 rows. Wider gaps narrow each usable band from 31 to 27 columns. These changes also affect how much of each image contains a signal, which can change F1.

The direction tests use EvidenceAxialNet with refinement removed. Time averages look for activity before and after a pixel at the same frequency. Frequency averages look across nearby frequencies at the same time. The original design uses two time windows and four frequency windows, so changing the direction also changes the number of input features.

All runs use the same 62,400 training and 20,800 validation images, eight epochs and batches of 64. Seeds change initial weights and example order. Validation selects the checkpoint and threshold. Each test condition has 800 images at each of 26 SNRs on a simulated 50 × 100 grid. The new conditions share random draws within each example. Three seeds give an initial estimate of variation on this fixed dataset.

## Reproduce

Start with the saved mixed-training experiment, including its seed 42 checkpoints, test scores and data. Run from the repository root. The plotting step requires Matplotlib.

```powershell
python -m experiments.channel_activity.new_conditions
python -m experiments.channel_activity.repeat --device cuda
python -m experiments.channel_activity.score_repeats --device cuda
python -m experiments.channel_activity.inspect_gaps measure
python -m experiments.channel_activity.inspect_gaps draw
python -m experiments.channel_activity.plot_followup
python -m experiments.channel_activity.report_repeats
```
