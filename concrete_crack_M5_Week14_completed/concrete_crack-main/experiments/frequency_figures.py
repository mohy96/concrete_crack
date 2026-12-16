"""
Frequency figures (Week 12): spectrum BEFORE / AFTER filtering + ringing.
Saves experiments/figures/frequency_spectrum.png
Owner: M3
"""
import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import load_image, add_gaussian_noise
from src.frequency import (
    compute_spectrum, butterworth_filter_numpy, ideal_filter,
    gaussian_filter_freq, apply_frequency_filter,
)

SPLIT_PATH = "configs/splits.json"
OUT_PNG = "experiments/figures/frequency_spectrum.png"
SIZE = (256, 256)       # (width, height)
SIGMA = 20
D0 = 40
BW_ORDER = 2


def main():
    with open(SPLIT_PATH) as f:
        img_path = os.path.normpath(json.load(f)["dev"][0][0])
    clean = load_image(img_path, mode="gray", size=SIZE)
    noisy = add_gaussian_noise(clean, sigma=SIGMA, seed=0)

    mask = butterworth_filter_numpy(noisy.shape, D0, BW_ORDER, "low")
    filtered = apply_frequency_filter(noisy, mask)

    spec_before, _ = compute_spectrum(noisy)
    spec_after, _ = compute_spectrum(filtered)

    # Ringing: ideal vs Butterworth vs Gaussian on a sharp step edge
    edge = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    edge[:, SIZE[0] // 2:] = 255
    rings = [
        ("Ideal", ideal_filter(edge.shape, 20)),
        (f"Butterworth n={BW_ORDER}", butterworth_filter_numpy(edge.shape, 20, BW_ORDER)),
        ("Gaussian", gaussian_filter_freq(edge.shape, 20)),
    ]

    fig, ax = plt.subplots(2, 4, figsize=(15, 7.5))
    top = [
        (noisy, "Noisy image", "gray"),
        (spec_before, "Spectrum BEFORE", "magma"),
        (mask, f"Butterworth low-pass (D0={D0}, n={BW_ORDER})", "gray"),
        (spec_after, "Spectrum AFTER (high freqs removed)", "magma"),
    ]
    for a, (im, title, cmap) in zip(ax[0], top):
        a.imshow(im, cmap=cmap)
        a.set_title(title, fontsize=10)
        a.axis("off")

    ax[1][0].imshow(filtered, cmap="gray")
    ax[1][0].set_title("Filtered image", fontsize=10)
    ax[1][0].axis("off")
    for a, (name, m) in zip(ax[1][1:], rings):
        out = apply_frequency_filter(edge, m)
        a.plot(out[SIZE[1] // 2, :], lw=1.5)
        a.set_title(f"Ringing: {name}", fontsize=10)
        a.set_ylim(-40, 300)
        a.set_xlabel("column")
    fig.tight_layout()

    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    print("saved ->", OUT_PNG)


if __name__ == "__main__":
    main()
