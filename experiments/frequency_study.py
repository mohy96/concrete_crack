"""
Frequency study (Week 12): cutoff D0 x filter type -> PSNR, crack error, ringing.
Also compares the frequency low-pass with the spatial filters (Gaussian blur,
median) on the same noisy images.
Owner: M3
"""
import os
import sys
import json
import csv
import time

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import load_image, load_mask, add_gaussian_noise
from src.metrics import psnr
from src.restoration import median_filter_numpy
from src.frequency import (
    butterworth_filter_numpy, ideal_filter, gaussian_filter_freq,
    apply_frequency_filter,
)

SPLIT_PATH = "configs/splits.json"
OUT_CSV = "experiments/frequency_study.csv"
N_IMAGES = 5
SIZE = (256, 256)       # (width, height)
SEED = 0
SIGMA = 20              # Gaussian noise level
D0_LIST = [20, 40, 80]
BW_ORDER = 2

MASKS = {
    "ideal": lambda shape, d0: ideal_filter(shape, d0, "low"),
    "butterworth": lambda shape, d0: butterworth_filter_numpy(shape, d0, BW_ORDER, "low"),
    "gaussian": lambda shape, d0: gaussian_filter_freq(shape, d0, "low"),
}


def load_samples():
    with open(SPLIT_PATH) as f:
        dev = json.load(f)["dev"][:N_IMAGES]
    samples = []
    for img_path, mask_path in dev:
        img = load_image(os.path.normpath(img_path), mode="gray", size=SIZE)
        mask = load_mask(os.path.normpath(mask_path), size=SIZE) > 0
        samples.append((img, mask))
    return samples


def crack_mse(a, b, mask):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    return float(d[mask].mean()) if mask.any() else float("nan")


def ringing(mask_fn, d0):
    """Overshoot (gray levels) when low-passing a sharp 0/255 step edge.
    0 = no ringing. Computed on the float result (before clipping)."""
    edge = np.zeros((SIZE[1], SIZE[0]))
    edge[:, SIZE[0] // 2:] = 255.0
    F = np.fft.fftshift(np.fft.fft2(edge))
    out = np.fft.ifft2(np.fft.ifftshift(F * mask_fn(edge.shape, d0))).real
    return float(max(out.max() - 255.0, -out.min(), 0.0))


def run_study(samples):
    rows = []
    noisy = [(c, m, add_gaussian_noise(c, sigma=SIGMA, seed=SEED))
             for c, m in samples]

    def add(kind, param, flt, outs):
        rows.append({
            "kind": kind, "param": param, "filter": flt,
            "psnr": np.mean([psnr(o, c) for (c, _, _), o in zip(noisy, outs)]),
            "crack_mse": np.nanmean([crack_mse(o, c, m)
                                     for (c, m, _), o in zip(noisy, outs)]),
            "ringing": "",
        })

    add("baseline", "-", "none (noisy)", [n for _, _, n in noisy])

    for name, mask_fn in MASKS.items():
        for d0 in D0_LIST:
            mask = mask_fn(noisy[0][2].shape, d0)
            add("frequency", f"D0={d0}", name,
                [apply_frequency_filter(n, mask) for _, _, n in noisy])
            rows[-1]["ringing"] = ringing(mask_fn, d0)

    for d0 in D0_LIST:
        sigma_s = SIZE[0] / (2 * np.pi * d0)   # spatial twin of Gaussian D0
        add("spatial", f"sigma={sigma_s:.2f}", "gaussian_blur",
            [cv2.GaussianBlur(n, (0, 0), sigma_s) for _, _, n in noisy])
    add("spatial", "k=3", "median",
        [median_filter_numpy(n, 3) for _, _, n in noisy])
    return rows


def save_csv(rows):
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v)
                        for k, v in r.items()})


def print_table(rows):
    print(f"{'kind':11}{'param':>11} {'filter':14}{'PSNR':>8}"
          f"{'crackMSE':>10}{'ringing':>9}")
    for r in rows:
        ring = f"{r['ringing']:9.1f}" if r["ringing"] != "" else f"{'-':>9}"
        print(f"{r['kind']:11}{r['param']:>11} {r['filter']:14}"
              f"{r['psnr']:8.2f}{r['crack_mse']:10.1f}{ring}")


def main():
    t0 = time.time()
    samples = load_samples()
    print("images used:", len(samples))
    rows = run_study(samples)
    save_csv(rows)
    print(f"done in {time.time() - t0:.1f}s -> {OUT_CSV}\n")
    print_table(rows)


if __name__ == "__main__":
    main()
