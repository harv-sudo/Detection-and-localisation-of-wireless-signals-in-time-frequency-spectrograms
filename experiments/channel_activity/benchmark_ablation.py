"""Time the four trained EvidenceAxialNet variants with the same warmed FP32 inputs.

Run from the repository root with python -m experiments.channel_activity.benchmark_ablation
after training and evaluation finish. Use --main-models for the four main architectures.
"""

import argparse
import math
import platform
import random
import statistics
import time
from pathlib import Path

import torch

from experiments.channel_activity.evaluate import load_mixed_models
from experiments.channel_activity.train_mixed import RUN
from UNet.benchmark import count_convolution_macs, synchronize
from UNet.experiment import choose_device, positive_int, write_json
from UNet.inference import prepare_cpu
from UNet.native_backend import enable_native_batchnorm
from UNet.speed_benchmark import count_linear_macs

VARIANTS = ("evidence_axial", "no_evidence", "no_refinement", "neither")
MAIN_MODELS = ("unet", "evidence_axial", "fast_unet", "fcnn")
PROFILES = {"cpu1": ("cpu", 1), "gpu1": ("cuda", 1), "gpu64": ("cuda", 64),
            "cpu1_prepared": ("cpu", 1)}


@torch.inference_mode()
def measure(profile, model_dir, rounds, warmup, repeats, main_models=False, subset=None):
    device_type, batch_size = PROFILES[profile]
    device = choose_device(device_type)
    torch.manual_seed(42)
    inputs = torch.randint(2, (batch_size, 1, 50, 100)).float().to(device)
    names = subset or (MAIN_MODELS if main_models else VARIANTS)
    models, metadata = load_mixed_models(device, model_dir, names)
    results = {}
    for name, model in models.items():
        results[name] = {
            "checkpoint_sha256": metadata[name]["sha256"], "parameters": metadata[name]["parameters"],
            "convolution_macs_per_image": count_convolution_macs(model, inputs[:1]),
            "round_medians_ms": [],
        }
        if main_models:
            results[name]["linear_macs_per_image"] = count_linear_macs(model, inputs[:1])
        if profile == "cpu1_prepared":
            prepared = prepare_cpu(model, inputs[:1])
            actual, expected = prepared(inputs), model(inputs)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
            results[name]["prepared_max_abs_error_on_timing_input"] = (actual - expected).abs().max().item()
            models[name] = prepared

    all_times = {name: [] for name in models}
    rng = random.Random(42)
    for _ in range(rounds):
        order = list(models)
        rng.shuffle(order)
        for name in order:
            model = models[name]
            for _ in range(warmup):
                model(inputs)
            synchronize(device)
            times = []
            for _ in range(repeats):
                start = time.perf_counter_ns()
                model(inputs)
                synchronize(device)
                times.append((time.perf_counter_ns() - start) / 1e6)
            all_times[name].extend(times)
            results[name]["round_medians_ms"].append(statistics.median(times))
    for name, times in all_times.items():
        results[name]["median_batch_ms"] = statistics.median(times)
        results[name]["p95_batch_ms"] = sorted(times)[math.ceil(0.95 * len(times)) - 1]
    if not main_models:
        results = {("evidence" if name == "evidence_axial" else name): value for name, value in results.items()}
    return {
        "device": str(device), "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda" else platform.processor(),
        "batch_size": batch_size, "variants": results,
        **({"cpu_preparation": "UNet.inference.prepare_cpu; graph built before timed forwards",
            "output_comparison": "torch.testing.assert_close vs eager with rtol=1e-4 and atol=1e-4 on timing input"}
           if profile == "cpu1_prepared" else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=RUN / "mixed_models")
    parser.add_argument("--main-models", action="store_true", help="Time U-Net, EvidenceAxialNet, deployed FastUNet and FCNN")
    parser.add_argument("--subset", nargs="+", choices=MAIN_MODELS,
                        help="Limit --main-models to selected checkpoints. Supply a separate --output.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES)
    parser.add_argument("--rounds", type=positive_int, default=3)
    parser.add_argument("--warmup", type=positive_int, default=30)
    parser.add_argument("--iterations", type=positive_int, default=100)
    args = parser.parse_args()
    if args.subset and (not args.main_models or args.output is None):
        parser.error("--subset requires --main-models and --output")
    torch.set_num_threads(4)
    profiles = {}
    selected = args.profiles or (list(PROFILES) if args.main_models else ["cpu1", "gpu1", "gpu64"])
    for profile in selected:
        original_bn = torch.nn.functional.batch_norm
        try:
            if args.main_models and PROFILES[profile][0] == "cuda" and torch.version.hip:
                enable_native_batchnorm()
            profiles[profile] = measure(profile, args.model_dir, args.rounds, args.warmup,
                                        args.iterations, main_models=args.main_models, subset=args.subset)
        finally:
            torch.nn.functional.batch_norm = original_bn
        print(f"Finished {profile}", flush=True)
    default_name = "model_latency.json" if args.main_models else "ablation_latency.json"
    write_json(args.output or Path(__file__).with_name(default_name), {
        "torch_version": str(torch.__version__), "hip_version": torch.version.hip,
        "threads": 4, "dtype": "float32", "input_shape_per_image": [1, 50, 100],
        "memory_format": "contiguous", "warmup_per_round": args.warmup,
        "iterations_per_round": args.iterations, "rounds": args.rounds,
        "timing": "Synchronized host-wall time per forward batch, excluding transfers, thresholding and box decoding.",
        "macs": "Layer multiply-accumulates exclude pooling, elementwise operations and memory traffic.",
        "native_batchnorm_on_rocm_gpu": bool(args.main_models and torch.version.hip),
        "profiles": profiles,
    })


if __name__ == "__main__":
    main()
