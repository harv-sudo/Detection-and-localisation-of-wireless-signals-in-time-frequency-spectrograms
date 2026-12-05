# Detecting narrower signals

[One-page comparison](comparison.pdf) · [Scores by seed and SNR](scores.csv) · [Protocol and timing](README.md)

Fixed training used 31-bin signals. Varied training used 13, 19, 25 and 31 bins and randomised each signal’s position within its channel. The comparison measures both changes together. The 16-, 22- and 27-bin tests fall between training widths. The 9-bin signals are narrower than any training example.

Across all SNRs, changing the training data shifted mean F1 by the following percentage points. The 16–27 column averages the three intermediate widths and both placements equally.

| Model | 16–27 bins | 9 bins | Original layouts | Channel pairs |
|---|---:|---:|---:|---:|
| FastUNet | +8.29 | +22.78 | -2.18 | -2.06 |
| U-Net | +9.37 | +25.04 | -2.03 | -1.57 |

Detailed tables below give the mean ± sample standard deviation across training seeds 42, 43 and 44 on the same simulated tests. This spread describes variation between runs. Each scenario has 800 images per signal-to-noise ratio (SNR).

## Pixel F1

Higher is better. We average F1 per image, weighting SNRs and layouts equally within each seed. Changes are varied minus fixed in F1 percentage points, paired by seed. The first eight rows use fresh three-channel images. The remaining rows reuse the earlier tests. The four original layouts use left, centre, right or all channels. Neither training set includes two-channel layouts.

### All SNRs (−20 to +5 dB)

| Test | FastUNet fixed | Varied | Change (pp) | U-Net fixed | Varied | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 9 bins, centred | 0.5286 ± 0.0587 | 0.7564 ± 0.0067 | +22.78 ± 6.54 | 0.5037 ± 0.0630 | 0.7541 ± 0.0072 | +25.04 ± 5.70 |
| 16 bins, centred | 0.6906 ± 0.0146 | 0.8390 ± 0.0023 | +14.84 ± 1.44 | 0.6859 ± 0.0207 | 0.8400 ± 0.0029 | +15.41 ± 2.10 |
| 22 bins, centred | 0.7726 ± 0.0172 | 0.8645 ± 0.0035 | +9.19 ± 1.68 | 0.7646 ± 0.0093 | 0.8678 ± 0.0036 | +10.31 ± 1.12 |
| 27 bins, centred | 0.8462 ± 0.0022 | 0.8731 ± 0.0036 | +2.69 ± 0.53 | 0.8415 ± 0.0021 | 0.8769 ± 0.0049 | +3.54 ± 0.57 |
| 31 bins, centred | 0.9064 ± 0.0003 | 0.8826 ± 0.0041 | -2.38 ± 0.44 | 0.9098 ± 0.0008 | 0.8881 ± 0.0044 | -2.17 ± 0.50 |
| 16 bins, random | 0.6983 ± 0.0215 | 0.8313 ± 0.0019 | +13.30 ± 2.27 | 0.6788 ± 0.0170 | 0.8319 ± 0.0027 | +15.30 ± 1.77 |
| 22 bins, random | 0.7881 ± 0.0081 | 0.8601 ± 0.0030 | +7.20 ± 0.94 | 0.7771 ± 0.0081 | 0.8624 ± 0.0036 | +8.53 ± 1.13 |
| 27 bins, random | 0.8481 ± 0.0018 | 0.8732 ± 0.0037 | +2.51 ± 0.52 | 0.8451 ± 0.0022 | 0.8764 ± 0.0046 | +3.13 ± 0.68 |
| Four original layouts | 0.8853 ± 0.0002 | 0.8635 ± 0.0010 | -2.18 ± 0.12 | 0.8872 ± 0.0011 | 0.8668 ± 0.0008 | -2.03 ± 0.18 |
| Three channel pairs | 0.8963 ± 0.0008 | 0.8757 ± 0.0028 | -2.06 ± 0.32 | 0.8941 ± 0.0027 | 0.8784 ± 0.0036 | -1.57 ± 0.17 |
| 31 bins, earlier test | 0.9059 ± 0.0004 | 0.8820 ± 0.0042 | -2.39 ± 0.45 | 0.9095 ± 0.0007 | 0.8875 ± 0.0046 | -2.20 ± 0.50 |
| 27 bins, earlier test | 0.8461 ± 0.0024 | 0.8726 ± 0.0038 | +2.65 ± 0.56 | 0.8416 ± 0.0020 | 0.8766 ± 0.0053 | +3.50 ± 0.57 |

### Weak signals (−20 to −15 dB)

| Test | FastUNet fixed | Varied | Change (pp) | U-Net fixed | Varied | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 9 bins, centred | 0.2244 ± 0.0089 | 0.3356 ± 0.0040 | +11.12 ± 0.92 | 0.2163 ± 0.0201 | 0.3297 ± 0.0061 | +11.34 ± 2.10 |
| 16 bins, centred | 0.3799 ± 0.0061 | 0.4790 ± 0.0088 | +9.91 ± 1.11 | 0.3740 ± 0.0180 | 0.4758 ± 0.0103 | +10.18 ± 1.88 |
| 22 bins, centred | 0.5024 ± 0.0031 | 0.5445 ± 0.0127 | +4.21 ± 1.47 | 0.5010 ± 0.0127 | 0.5468 ± 0.0131 | +4.58 ± 1.83 |
| 27 bins, centred | 0.5953 ± 0.0020 | 0.5695 ± 0.0135 | -2.58 ± 1.54 | 0.5976 ± 0.0082 | 0.5749 ± 0.0170 | -2.27 ± 2.05 |
| 31 bins, centred | 0.6596 ± 0.0017 | 0.5735 ± 0.0151 | -8.61 ± 1.68 | 0.6666 ± 0.0040 | 0.5835 ± 0.0180 | -8.31 ± 1.88 |
| 16 bins, random | 0.3809 ± 0.0073 | 0.4487 ± 0.0078 | +6.77 ± 1.10 | 0.3760 ± 0.0157 | 0.4440 ± 0.0083 | +6.80 ± 1.67 |
| 22 bins, random | 0.5023 ± 0.0042 | 0.5290 ± 0.0114 | +2.66 ± 1.37 | 0.5018 ± 0.0122 | 0.5295 ± 0.0130 | +2.77 ± 1.88 |
| 27 bins, random | 0.5935 ± 0.0022 | 0.5650 ± 0.0134 | -2.85 ± 1.56 | 0.5968 ± 0.0075 | 0.5696 ± 0.0165 | -2.72 ± 1.94 |
| Four original layouts | 0.5968 ± 0.0022 | 0.5189 ± 0.0070 | -7.78 ± 0.75 | 0.6018 ± 0.0053 | 0.5233 ± 0.0097 | -7.85 ± 1.34 |
| Three channel pairs | 0.6307 ± 0.0029 | 0.5474 ± 0.0115 | -8.33 ± 1.37 | 0.6295 ± 0.0083 | 0.5501 ± 0.0151 | -7.95 ± 1.71 |
| 31 bins, earlier test | 0.6581 ± 0.0020 | 0.5714 ± 0.0155 | -8.68 ± 1.73 | 0.6657 ± 0.0037 | 0.5812 ± 0.0188 | -8.45 ± 1.91 |
| 27 bins, earlier test | 0.5956 ± 0.0025 | 0.5677 ± 0.0142 | -2.79 ± 1.64 | 0.5986 ± 0.0078 | 0.5740 ± 0.0182 | -2.46 ± 2.05 |

## Edge errors at +5 dB

Lower is better for both percentages. **Overfill** measures the share of newly empty pixels inside the original 31-bin span that the detector marked occupied while that channel was transmitting. **Missed** measures the share of true signal pixels it left empty. Each rate pools pixels within a run. A full-width signal has no newly empty edges.

| Test | Model | Overfill % fixed | Varied | Missed % fixed | Varied |
|---|---|---:|---:|---:|---:|
| 9 bins, centred | FastUNet | 21.816 ± 14.623 | 0.267 ± 0.352 | 0.625 ± 1.021 | 0.000 ± 0.000 |
| 9 bins, centred | U-Net | 31.669 ± 25.661 | 0.171 ± 0.180 | 0.023 ± 0.018 | 0.000 ± 0.000 |
| 16 bins, centred | FastUNet | 20.581 ± 10.395 | 0.032 ± 0.040 | 0.020 ± 0.029 | 0.000 ± 0.000 |
| 16 bins, centred | U-Net | 27.617 ± 18.749 | 0.010 ± 0.007 | 0.009 ± 0.009 | 0.000 ± 0.000 |
| 22 bins, centred | FastUNet | 43.582 ± 25.203 | 0.036 ± 0.036 | 0.004 ± 0.002 | 0.000 ± 0.000 |
| 22 bins, centred | U-Net | 58.635 ± 19.402 | 0.006 ± 0.006 | 0.008 ± 0.012 | 0.000 ± 0.000 |
| 27 bins, centred | FastUNet | 63.852 ± 9.008 | 0.146 ± 0.156 | 0.002 ± 0.001 | 0.000 ± 0.000 |
| 27 bins, centred | U-Net | 94.547 ± 0.769 | 0.120 ± 0.069 | 0.000 ± 0.000 | 0.001 ± 0.001 |
| 16 bins, random | FastUNet | 18.881 ± 11.595 | 0.033 ± 0.040 | 0.175 ± 0.192 | 0.000 ± 0.000 |
| 16 bins, random | U-Net | 34.004 ± 15.331 | 0.009 ± 0.005 | 0.078 ± 0.038 | 0.001 ± 0.001 |
| 22 bins, random | FastUNet | 24.758 ± 10.795 | 0.063 ± 0.073 | 0.085 ± 0.103 | 0.000 ± 0.000 |
| 22 bins, random | U-Net | 45.985 ± 12.900 | 0.014 ± 0.012 | 0.054 ± 0.041 | 0.000 ± 0.000 |
| 27 bins, random | FastUNet | 54.530 ± 6.116 | 0.147 ± 0.163 | 0.017 ± 0.018 | 0.000 ± 0.000 |
| 27 bins, random | U-Net | 78.627 ± 8.189 | 0.069 ± 0.048 | 0.004 ± 0.004 | 0.001 ± 0.001 |
| 27 bins, earlier test | FastUNet | 64.022 ± 9.009 | 0.141 ± 0.159 | 0.001 ± 0.000 | 0.000 ± 0.000 |
| 27 bins, earlier test | U-Net | 94.799 ± 0.737 | 0.121 ± 0.076 | 0.000 ± 0.000 | 0.001 ± 0.001 |
