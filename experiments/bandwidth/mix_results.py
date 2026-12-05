"""Compare the three full-width training shares using only the score rows."""

from itertools import product
from statistics import mean, stdev


MODELS = {"fast": "FastUNet", "unet": "U-Net"}
TRAINING = ("fixed", "varied", "half")
SEEDS = (42, 43, 44)
SNRS = range(-20, 6)
WEAK = range(-20, -14)
ORIGINAL = ("centre", "left", "right", "all")
PAIRS = ("left_centre", "centre_right", "left_right")
INTERMEDIATE = tuple(f"{position}_{w}" for position in ("centred", "random") for w in (16, 22, 27))
COMMON = (*ORIGINAL, *PAIRS, *INTERMEDIATE, "centred_9", "centred_31")
PANELS = {"fresh": COMMON, "previous": (*COMMON, "all_wide_guards", "all_standard")}
NARROW = (*INTERMEDIATE, "centred_9", "all_wide_guards")


def _number(row, field, upper):
    value = float(row[field])
    if not 0 <= value <= upper:
        raise ValueError(f"Invalid {field} {value}")
    return value


def _index(rows):
    remaining = {
        (panel, *key) for panel, cases in PANELS.items()
        for key in product(MODELS, TRAINING, SEEDS, cases, SNRS)
    }
    data = {}
    for i, row in enumerate(rows, 1):
        try:
            case = row["scenario"]
            key = (row["panel"], row["model"], row["training"], float(row["seed"]),
                   case, float(row["snr_db"]))
            if key not in remaining:
                raise ValueError(f"Unexpected or duplicate result {key}")
            remaining.remove(key)
            if float(row["images"]) != 800:
                raise ValueError(f"Expected 800 images at {key}")
            metrics = {name: _number(row, name, 1) for name in ("f1", "missed_fraction")}
            for name in ("fp_pixels", "fn_pixels"):
                metrics[name] = _number(row, name, 50 * 100)
            if case in NARROW:
                metrics["edge_overfill"] = _number(row, "edge_overfill", 1)
            elif row["edge_overfill"] not in (None, ""):
                raise ValueError(f"Unexpected edge overfill for {case}")
            data[key] = metrics
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid score row {i} ({exc})") from exc
    if remaining:
        raise ValueError(f"Missing {len(remaining)} score rows, including {min(remaining)}")
    return data


def _measures(panel):
    yield "Weak original F1", ORIGINAL, WEAK, "f1"
    yield "Weak original missed %", ORIGINAL, WEAK, "missed_fraction"
    yield "Weak missed pixels/image", ORIGINAL, WEAK, "fn_pixels"
    yield "Weak extra pixels/image", ORIGINAL, WEAK, "fp_pixels"
    yield "Original F1", ORIGINAL, SNRS, "f1"
    yield "16, 22, 27 bins F1", INTERMEDIATE, SNRS, "f1"
    yield "9 bins F1", ("centred_9",), SNRS, "f1"
    yield "Channel pairs F1", PAIRS, SNRS, "f1"
    yield "27 centred +5 overfill %", ("centred_27",), (5,), "edge_overfill"
    yield "27 centred +5 missed %", ("centred_27",), (5,), "missed_fraction"
    if panel == "previous":
        yield "Earlier 27 +5 overfill %", ("all_wide_guards",), (5,), "edge_overfill"
        yield "Earlier 27 +5 missed %", ("all_wide_guards",), (5,), "missed_fraction"


def _cells(data, panel, model, cases, snrs, metric):
    scale = 100 if metric in ("missed_fraction", "edge_overfill") else 1
    places = 1 if metric in ("fp_pixels", "fn_pixels") else 4
    samples = [
        [scale * mean(data[panel, model, training, seed, case, snr][metric]
                      for case, snr in product(cases, snrs)) for seed in SEEDS]
        for training in TRAINING
    ]
    for values in samples:
        yield f"{mean(values):.{places}f} ({stdev(values):.{places}f})"
    for baseline in samples[:2]:
        changes = [half - old for half, old in zip(samples[2], baseline)]
        yield f"{mean(changes):+.{places}f} ({stdev(changes):.{places}f})"


def summarize(rows):
    """Validate both complete panels and return a printable comparison."""
    data = _index(rows)
    lines = [
        "Full-width training share (31 bins): fixed 100%, varied 25%, half 50%.",
        "Cells show mean (sample SD) across seeds 42, 43 and 44. Changes pair the same seed.",
        "Higher F1 and lower errors are better. Changes in % rows are percentage points.",
        "Weak covers -20 to -15 dB. Other rows span -20 to +5 dB unless marked +5.",
        "Each scenario and SNR counts equally within a seed (800 images per cell).",
        "Original covers four layouts. The 16, 22 and 27 bin average includes centred and random positions.",
    ]
    headings = ("Fixed 100%", "Varied 25%", "Half 50%", "50% minus 100%", "50% minus 25%")
    for panel, title in (("fresh", "Fresh tests (primary)"), ("previous", "Previous tests (secondary)")):
        lines.extend(["", title])
        for model, name in MODELS.items():
            lines.append(f"{name:<25}" + "".join(f"{h:>19}" for h in headings))
            for label, cases, snrs, metric in _measures(panel):
                cells = _cells(data, panel, model, cases, snrs, metric)
                lines.append(f"{label:<25}" + "".join(f"{cell:>19}" for cell in cells))
    return "\n".join(lines)
