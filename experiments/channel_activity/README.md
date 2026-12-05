# Can a detector follow a signal to another channel?

Each spectrogram has three frequency bands. The original training data placed all transmissions in the centre band. This experiment tests the same detectors on signals in the left, centre or right band, and on three bands that switch on and off independently.

The follow-up repeats training with three random seeds and tests unfamiliar channel pairs, longer transmissions and narrower signals. [Follow-up results and charts](followup.md)

## Results

[F1 by SNR after centre-only training](f1_by_snr.svg) · [F1 by SNR after mixed training](mixed_f1_by_snr.svg) · [All scenario scores](overall_scores.csv)

Each cell gives **centre-only training → mixed training** on exactly the same test images. The final column gives equal weight to the four layouts.

| Model | Centre only | Left only | Right only | All three | Four-layout mean |
|---|---:|---:|---:|---:|---:|
| Original U-Net | 0.944 → 0.901 | 0.307 → 0.867 | 0.292 → 0.868 | 0.711 → 0.908 | 0.564 → 0.886 |
| Deployed FastUNet | 0.943 → 0.908 | 0.080 → 0.862 | 0.074 → 0.866 | 0.544 → 0.905 | 0.411 → 0.885 |
| EvidenceAxialNet | 0.940 → 0.860 | 0.627 → 0.882 | 0.618 → 0.884 | 0.619 → 0.909 | 0.701 → 0.884 |
| FCNN recreation | 0.821 → 0.711 | 0.022 → 0.698 | 0.000 → 0.658 | 0.268 → 0.609 | 0.278 → 0.669 |

Moving a centre-trained detector's input to the left reduced FastUNet's F1 from 0.943 to 0.080. EvidenceAxialNet retained 0.627 on the left and 0.618 on the right, the highest scores for those layouts. On three independently active bands the original U-Net led at 0.711.

At −20 dB a rule that ignores the input and marks the middle 31 columns occupied at every time step scored **0.781** on the centre test, **0** on either side and **0.439** on the three-band test. Its F1 for each image is twice the number of genuinely occupied centre pixels divided by the sum of 1,550 and the total number of genuinely occupied pixels. The centre-trained U-Net scored **0.781** on the centre test at that SNR. Foreknowledge of the channel position alone can therefore produce that level of F1 under these simulation settings.

Mixed training improved side-channel detection for all four architectures, with a centre-only F1 cost for each. U-Net had the highest four-layout mean, 0.88597. FastUNet reached 0.88524 with 120,681 deployed parameters versus U-Net's 1,926,433. Among the four main models, EvidenceAxialNet led on each side individually and on the three-band layout. At −20 dB its mixed-training scores were 0.422 on the left and 0.437 on the right. At 0 dB both rounded to 1.000.

### Main model inference times

The four mixed-trained checkpoints ran on the same machine in FP32, with four CPU threads and an AMD Radeon RX 9070 XT. Each measurement used three rounds, each with 30 warm-up calls and 100 timed calls per model. Times are median milliseconds per batch with inputs already on the device. For FCNN the forward pass returns rectangle coordinates. For the segmentation models it returns pixel scores. The timings exclude converting either output to a binary mask. [Main model measurements](model_latency.json)

| Model | CPU, 1 image | CPU, 1 image, prepared graph | GPU, 1 image | GPU, 64 images |
|---|---:|---:|---:|---:|
| Original U-Net | 10.160 | 1.951 | 1.382 | 8.055 |
| Deployed FastUNet | 69.428 | 0.752 | 0.908 | 2.059 |
| EvidenceAxialNet | 1.794 | 1.767 | 2.184 | 9.926 |
| FCNN recreation | 0.270 | 0.276 | 0.727 | 0.704 |

Preparing the CPU inference graph once before timing gave FastUNet its CPU speed advantage. With that setting it processed one image in 0.752 ms, 2.59× as fast as the prepared original U-Net. On GPU it was 3.91× as fast as U-Net at batch 64. The CPU graph outputs agreed with the ordinary model outputs on the benchmark input within the numerical tolerance used by the standardised benchmark.

### Which parts of EvidenceAxialNet helped?

The evidence maps show the average activity in short windows along time and frequency. The refinement stage revises each pixel's prediction using its neighbours. Each version below was trained separately on the same mixed data. The four variants were timed together in a separate session, using the ordinary CPU inference path. Timings are median milliseconds per forward pass, including a full batch for the last column.

| EvidenceAxialNet version | Four-layout mean F1 | Parameters | CPU, 1 image | GPU, 1 image | GPU, 64 images |
|---|---:|---:|---:|---:|---:|
| Full model | 0.88398 | 37,347 | 2.55 | 3.18 | 14.44 |
| Without evidence maps | 0.88013 | 36,483 | 2.56 | 3.14 | 14.92 |
| Without refinement | 0.88398 | 36,801 | 1.80 | 2.20 | 12.16 |
| Without either | 0.88006 | 35,937 | 1.86 | 2.13 | 11.61 |

Removing refinement reduced single-image latency by 29% on CPU and 31% on GPU. The difference in mean F1 was +0.0000024 on the 0–1 scale. Its paired 95% interval was −0.000034 to +0.000039 across test draws. Removing the evidence maps with refinement retained cost 0.00385 F1, about 0.38 percentage points. [Ablation scores](ablation.csv) · [Timing measurements](ablation_latency.json) · [Paired differences](paired_f1_differences.csv)

The left- and right-only tests measure transfer to previously unseen band positions for the original centre-trained models. All four layouts are represented during mixed training, so the second evaluation measures performance on fresh examples of familiar layouts. Both phases use simulated data at one resolution and one training seed. A repeat across training seeds would help establish how consistently the small model-to-model differences recur.

## What changed between tests?

The grid is 50 time steps by 100 frequency bins. Each scenario has 800 images at each of 26 SNR levels from −20 to +5 dB, giving 20,800 images per scenario. The left- and right-only tests move exactly the same bursts **and noisy observations** as the centre test by swapping 33-column blocks. In the three-band test the centre burst schedule stays the same, the side bands get independent schedules and the noise uses shared random draws. This lets us compare the same underlying example across conditions.

The NumPy generator implements the local MATLAB burst-duration and CFAR noise formulas using fresh random draws. The 5% guard setting gives 31 usable columns per band. The minimum on/off durations are 10/5 time steps, both exponential rates are 0.5, the false-alarm probability is 0.01 and the sensing sample size is 100. The original data files remain available as the centre control. In the original holdout and fresh centre set respectively, 19.941% and 19.947% of pixels were occupied.

## Training and scoring

- **Centre-only training** uses the four saved checkpoints. The three mask-based models keep their original probability thresholds. The FCNN predicts rectangles and uses the same rounded-box decoder as the standardised experiment.
- **Mixed training** starts each model from scratch with the same 62,400 training and 20,800 validation images across models. Each SNR and scenario gets 600 training and 200 validation examples. Separate random streams supply the splits and layouts. Each run uses seed 42, eight epochs, batches of 64, FP32 and Adam at 0.001. The number of examples and optimiser updates matches the original budget.
- **EvidenceAxialNet ablation** trains four versions on the same mixed data and budget. The full model uses directional local averages (the evidence maps) and a learned neighbour-refinement step. Three variants remove the evidence maps, the refinement, or both.
- **Model selection** uses the lowest validation loss. The segmentation models use binary cross-entropy plus per-image soft Dice and select their mask threshold on validation F1. The FCNN uses mean squared error on its 20 normalised box slots. The mixed and centre-trained models are scored on identical test images.
- **F1** compares the predicted and true occupied pixels in each image, then averages the resulting scores. Each SNR contributes equally. The paired differences are percentage points of F1, with approximate 95% intervals for the finite test set. Those intervals apply to the fitted weights. Training-seed variability and performance on recorded radio signals require separate experiments.

## Reproduce

Run these commands from the repository root. The experiment uses PyTorch, NumPy and h5py. The two plotting commands also need Matplotlib, and can run in a separate Python environment.

```powershell
python -m experiments.channel_activity.generate
python -m experiments.channel_activity.evaluate --device cuda
python -m experiments.channel_activity.prepare_mixed
python -m experiments.channel_activity.train_mixed --device cuda
python -m experiments.channel_activity.evaluate --mixed-models runs/channel_activity/mixed_models --device cuda
python -m experiments.channel_activity.plot_results --evaluation runs/channel_activity/frozen_evaluation.json
python -m experiments.channel_activity.plot_results --training mixed --evaluation runs/channel_activity/mixed_evaluation.json
python -m experiments.channel_activity.summarize_results --mixed runs/channel_activity/mixed_evaluation.json
python -m experiments.channel_activity.benchmark_ablation
python -m experiments.channel_activity.benchmark_ablation --main-models
python -m experiments.channel_activity.share_charts
```

On this machine PyTorch uses the `cuda` device name for the AMD GPU through ROCm. The evaluator also accepts `--device cpu`. Data, checkpoints, image-level scores and detailed reports are stored under `runs/channel_activity/`. The frozen pass requires the saved standardised checkpoints under `runs/`. The two plots can be regenerated from their CSV files alone by omitting `--evaluation`.

The final chart export uses the saved CSV and timing JSON files. It writes separate performance and inference speed PDFs to `output/pdf/`, covering the four main architectures and the three EvidenceAxialNet variants.
