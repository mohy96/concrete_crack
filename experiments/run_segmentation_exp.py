("adaptive", "adaptive", {"block": 101, "C": 30}),

"""M4 experiment: compare segmentation methods by per-image IoU on the DEV split only.

Run from the repo root:
  python experiments/run_segmentation_exp.py --limit 30          # quick try
  python experiments/run_segmentation_exp.py                      # all dev images

Uses M1's src/data.py (load_split, load_image, load_mask) and configs/splits.json.
The TEST split is never touched here.
Appends one row per configuration to experiments/experiments.csv
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, csv, time, datetime
import numpy as np
import cv2
from src.data import load_split, load_image, load_mask
from src.segmentation import segment


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u


def fix_path(p):
    """splits.json was written on Windows ('\\'); make it work on Linux/Mac/Colab too."""
    return p.replace("\\", "/")


def load_pair(img_path, mask_path, max_size):
    gray = load_image(fix_path(img_path), mode="gray")
    h, w = gray.shape
    s = max_size / max(h, w)
    size = (int(round(w * s)), int(round(h * s))) if s < 1 else None
    if size:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    mask = load_mask(fix_path(mask_path), size=size if size else (w, h))
    return gray, mask > 127


CONFIGS = [
    # global threshold sweep (crack = darker than t)
    ("global",   "global",   {"t": 60}),
    ("global",   "global",   {"t": 80}),
    ("global",   "global",   {"t": 100}),
    ("global",   "global",   {"t": 127}),
    ("global",   "global",   {"t": 150}),
    # Otsu
    ("otsu",     "otsu",     {}),
    # adaptive: block size sweep at C=10, then C sweep at block=51 / 101
    ("adaptive", "adaptive", {"block": 31,  "C": 10}),
    ("adaptive", "adaptive", {"block": 51,  "C": 10}),
    ("adaptive", "adaptive", {"block": 101, "C": 10}),
    ("adaptive", "adaptive", {"block": 51,  "C": 15}),
    ("adaptive", "adaptive", {"block": 51,  "C": 20}),
    ("adaptive", "adaptive", {"block": 51,  "C": 30}),
    ("adaptive", "adaptive", {"block": 101, "C": 20}),
    ("adaptive", "adaptive", {"block": 101, "C": 30}),
    ("adaptive", "adaptive", {"block": 101, "C": 40}),
    ("adaptive", "adaptive", {"block": 101, "C": 50}),
    ("adaptive", "adaptive", {"block": 101, "C": 60}),
    ("adaptive", "adaptive", {"block": 151, "C": 40}),
    ("adaptive", "adaptive", {"block": 151, "C": 50}),
    # edge-based
    ("sobel",    "sobel",    {}),
    ("log",      "log",      {"sigma": 1.0}),
    ("log",      "log",      {"sigma": 1.5}),
    ("log",      "log",      {"sigma": 2.0}),
    ("log",      "log",      {"sigma": 2.5}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="configs/splits.json")
    ap.add_argument("--max-size", type=int, default=512, help="resize longest side")
    ap.add_argument("--limit", type=int, default=0, help="use only first N dev images")
    ap.add_argument("--csv", default="experiments/experiments.csv")
    ap.add_argument("--author", default="M4")
    ap.add_argument("--pipeline", default="seg-study")
    a = ap.parse_args()

    dev = load_split(a.splits)["dev"]          # DEV ONLY
    if a.limit:
        dev = dev[:a.limit]
    pairs, skipped = [], []
    for i, m in dev:
        try:
            pairs.append(load_pair(i, m, a.max_size))
        except Exception as e:                      # missing / corrupt file
            skipped.append(os.path.basename(fix_path(i)))
    print(f"{len(pairs)} dev images loaded (max side {a.max_size})")
    if skipped:
        print(f"WARNING: skipped {len(skipped)} missing/corrupt images: {skipped}")
        print("Re-run with the COMPLETE dataset before reporting final numbers.")

    new = not os.path.exists(a.csv)
    os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
    start = 1
    if not new:
        with open(a.csv) as f:
            start = sum(1 for _ in f)          # continue numbering
    with open(a.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow("run_id,date,author,pipeline,stage,method,params,seed,time_s,dev_iou".split(","))
        for k, (label, method, params) in enumerate(CONFIGS):
            t0 = time.time()
            scores = [iou(segment(g, method, **params), m) for g, m in pairs]
            dt = (time.time() - t0) / max(len(pairs), 1)
            mean, std = float(np.mean(scores)), float(np.std(scores))
            ptxt = ";".join(f"{k_}={v}" for k_, v in params.items()) or "-"
            w.writerow([f"seg_{start + k:02d}", datetime.date.today().isoformat(), a.author,
                        a.pipeline, "segmentation", label, ptxt, 42, f"{dt:.3f}", f"{mean:.4f}"])
            print(f"{label:9s} {ptxt:18s} IoU={mean:.4f} ± {std:.4f}   {dt:.2f}s/img")


if __name__ == "__main__":
    main()
