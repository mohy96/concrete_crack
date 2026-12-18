"""
Restoration study (Week 11): noise type x level x filter -> MSE / PSNR.
Also measures error ON crack pixels vs background, to show that
median preserves the crack while mean smears it.
Owner: M3
"""
import os
import sys
import json
import csv
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import load_image, load_mask, add_gaussian_noise, add_salt_pepper
from src.metrics import mse, psnr
from src.restoration import (
    mean_filter, median_filter_numpy, max_filter,
    min_filter, midpoint_filter, alpha_trimmed_numpy,
)

SPLIT_PATH = "configs/splits.json"
OUT_CSV = "experiments/restoration_psnr.csv"
N_IMAGES = 5            # عدد صور الـ dev المستخدمة
SIZE = (256, 256)       # (width, height) عشان السرعة
SEED = 0
KSIZE = 3


NOISES = [
    ("gaussian", "sigma", [10, 20, 40]),
    ("salt_pepper", "amount", [0.01, 0.05, 0.10]),
]

FILTERS = {
    "mean": lambda x: mean_filter(x, KSIZE),
    "median": lambda x: median_filter_numpy(x, KSIZE),
    "max": lambda x: max_filter(x, KSIZE),
    "min": lambda x: min_filter(x, KSIZE),
    "midpoint": lambda x: midpoint_filter(x, KSIZE),
    "alpha_trimmed": lambda x: alpha_trimmed_numpy(x, KSIZE, 2),
}



def add_noise(img, kind, level, seed):
    if kind == "gaussian":
        return add_gaussian_noise(img, sigma=level, seed=seed)
    return add_salt_pepper(img, amount=level, seed=seed)


def masked_mse(a, b, region):
    """MSE only over pixels where region is True."""
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    return float(d[region].mean()) if region.any() else float("nan")



def load_samples():
    with open(SPLIT_PATH) as f:
        dev = json.load(f)["dev"][:N_IMAGES]

    samples = []
    for img_path, mask_path in dev:
        img_path = os.path.normpath(img_path)
        mask_path = os.path.normpath(mask_path)
        img = load_image(img_path, mode="gray", size=SIZE)
        mask = load_mask(mask_path, size=SIZE) > 0
        samples.append((os.path.basename(img_path), img, mask))
    return samples



def run_study(samples):
    rows = []
    for kind, pname, levels in NOISES:
        for level in levels:
            # "none" = الصورة المشوشة من غير فلتر (baseline)
            for fname in ["none"] + list(FILTERS):
                acc = {"mse": [], "psnr": [], "crack_mse": [], "bg_mse": []}
                for name, clean, mask in samples:
                    noisy = add_noise(clean, kind, level, SEED)
                    out = noisy if fname == "none" else FILTERS[fname](noisy)
                    acc["mse"].append(mse(out, clean))
                    acc["psnr"].append(psnr(out, clean))
                    acc["crack_mse"].append(masked_mse(out, clean, mask))
                    acc["bg_mse"].append(masked_mse(out, clean, ~mask))
                rows.append({
                    "noise": kind, "param": pname, "level": level,
                    "filter": fname,
                    "mse": np.nanmean(acc["mse"]),
                    "psnr": np.nanmean(acc["psnr"]),
                    "crack_mse": np.nanmean(acc["crack_mse"]),
                    "bg_mse": np.nanmean(acc["bg_mse"]),
                })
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
    print(f"{'noise':12}{'level':>7} {'filter':14}{'PSNR':>8}"
          f"{'crackMSE':>11}{'bgMSE':>9}")
    for r in rows:
        print(f"{r['noise']:12}{r['level']:>7} {r['filter']:14}"
              f"{r['psnr']:8.2f}{r['crack_mse']:11.1f}{r['bg_mse']:9.1f}")


def main():
    t0 = time.time()
    samples = load_samples()
    print("images used:", len(samples))
    _, _, m = samples[0]
    print("first mask: dtype/crack pixels ->", m.dtype, int(m.sum()))

    rows = run_study(samples)
    save_csv(rows)
    print(f"done in {time.time() - t0:.1f}s -> {OUT_CSV}\n")
    print_table(rows)


if __name__ == "__main__":
    main()