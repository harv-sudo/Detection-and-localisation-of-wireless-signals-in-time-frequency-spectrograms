"""Fresh paired tests for comparing training mixtures on identical observations.

Each image has three independent channel schedules and one field of pixel
uniforms. Removing a channel or narrowing it preserves the other schedules
and every draw. The full-width control has two names, all and centred_31.
They refer to the same arrays and count as one condition in pooled results.
"""

import numpy as np

from experiments.channel_activity import generate as gen


SEED = 2026120701
LAYOUTS = {
    "centre": (1,), "left": (0,), "right": (2,), "all": (0, 1, 2),
    "left_centre": (0, 1), "centre_right": (1, 2), "left_right": (0, 2),
}
NARROW = {
    **{f"centred_{w}": w for w in (9, 16, 22, 27)},
    **{f"random_{w}": w for w in (16, 22, 27)},
}
SCENARIOS = (*LAYOUTS, *NARROW, "centred_31")


def generate_snr(snr, count=gen.SAMPLES_PER_SNR):
    """Return paired uint8 [image, time, frequency] clean and noisy masks."""
    if snr not in gen.SNRS or count < 1:
        raise ValueError("Expected an SNR from -20 to +5 and a positive image count")
    stream = np.random.SeedSequence([SEED, snr - gen.SNRS[0]])
    centre, left, right, noise, placement = map(np.random.default_rng, stream.spawn(5))
    schedules = [gen.activity(rng, count) for rng in (left, centre, right)]
    shape = (count, gen.HEIGHT, gen.WIDTH)
    draws = noise.random(shape)
    idle = (draws < gen.PFA).astype(np.uint8)
    busy = (draws >= 1 - gen.detection_probability(snr)).astype(np.uint8)
    arrays = {}

    for name in (*LAYOUTS, *NARROW):
        clean = np.zeros(shape, dtype=np.uint8)
        for index in LAYOUTS.get(name, LAYOUTS["all"]):
            band = gen.BANDS[index]
            rows = schedules[index][:, :, None]
            if name in LAYOUTS:
                clean[:, :, band] = rows
                continue

            width = NARROW[name]
            span = band.stop - band.start
            spare = span - width
            # One legal start per image and channel, fixed throughout its bursts.
            # When centring leaves an odd bin, keep that extra idle bin on the right.
            start = (placement.integers(spare + 1, size=(count, 1, 1))
                     if name.startswith("random_") else spare // 2)
            bins = np.arange(span)
            clean[:, :, band] = rows * ((start <= bins) & (bins < start + width))

        arrays[name + "_clean"] = clean
        arrays[name + "_noisy"] = np.where(clean, busy, idle)

    for kind in ("clean", "noisy"):
        arrays["centred_31_" + kind] = arrays["all_" + kind]
    return arrays
