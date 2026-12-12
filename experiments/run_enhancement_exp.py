"""M2 experiments: enhancement ablation + smoothing kernel size (DEV split only).

Run from the repo root:
  python experiments/run_enhancement_exp.py --limit 20     # quick try, NOT logged
  python experiments/run_enhancement_exp.py                # all dev images, logged

Design (one factor at a time, everything else fixed):
  Downstream segmentation is fixed to M4's best dev setting
      segment(gray, "adaptive", block=151, C=40)      (cracks are dark)
  For black-hat the cracks become BRIGHT, so the fixed downstream is
      threshold_on_response()  (Otsu on the response map).
  Study 1  enhancement ablation : none | hist-eq | CLAHE | black-hat(15) | median(3)
  Study 2  smoothing kernel size: median ksize 3 / 5 / 7  (then adaptive)
  Study 3  black-hat SE size    : 9 / 15 / 25            (then Otsu on response)

Uses src/data.py (load_split, load_image, load_mask) and configs/splits.json.
The TEST split is never touched. Rows are appended to experiments/experiments.csv
(same columns as the other members).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, csv, time, datetime
import numpy as np
import cv2
from src.data import load_split, load_image, load_mask
from src.segmentation import segment, threshold_on_response
from src import enhancement as E

BLOCK, C = 151, 40          # M4's best dev setting (fixed for every run here)


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u


def fix_path(p):
    """splits.json was written on Windows ('\\'); make it work everywhere."""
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


# ---- the methods under test: gray -> binary mask ---------------------------
def seg_dark(x):
    return segment(x, "adaptive", block=BLOCK, C=C)


def m_none(g):            return seg_dark(g)
def m_histeq(g):          return seg_dark(E.histogram_equalization_numpy(g))
def m_clahe(g):           return seg_dark(E.clahe(g, 2.0, 8))
def m_median(k):          return lambda g: seg_dark(E.median_filter(g, k))
def m_blackhat(se):       return lambda g: threshold_on_response(E.black_hat(g, se))


# (study, stage, label, params text, function)
CONFIGS = [
    ("ablation", "enhancement", "none",        "-",       m_none),
    ("ablation", "enhancement", "hist-eq",     "numpy",   m_histeq),
    ("ablation", "enhancement", "clahe",       "clip=2;tile=8", m_clahe),
    ("ablation", "enhancement", "black-hat",   "se=15",   m_blackhat(15)),
    ("ablation", "enhancement", "median",      "k=3",     m_median(3)),
    ("kernel",   "smoothing",   "median",      "k=3",     m_median(3)),
    ("kernel",   "smoothing",   "median",      "k=5",     m_median(5)),
    ("kernel",   "smoothing",   "median",      "k=7",     m_median(7)),
    ("se-size",  "enhancement", "black-hat",   "se=9",    m_blackhat(9)),
    ("se-size",  "enhancement", "black-hat",   "se=15",   m_blackhat(15)),
    ("se-size",  "enhancement", "black-hat",   "se=25",   m_blackhat(25)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="configs/splits.json")
    ap.add_argument("--max-size", type=int, default=512, help="resize longest side")
    ap.add_argument("--limit", type=int, default=0,
                    help="use only first N dev images (quick try, results are NOT logged)")
    ap.add_argument("--force-log", action="store_true", help="log even when --limit is used")
    ap.add_argument("--csv", default="experiments/experiments.csv")
    ap.add_argument("--author", default="M2")
    a = ap.parse_args()

    dev = load_split(a.splits)["dev"]          # DEV ONLY
    if a.limit:
        dev = dev[:a.limit]
    pairs, skipped = [], []
    for i, m in dev:
        try:
            pairs.append(load_pair(i, m, a.max_size))
        except Exception:                       # missing / corrupt file
            skipped.append(os.path.basename(fix_path(i)))
    print(f"{len(pairs)} dev images loaded (max side {a.max_size})")
    if skipped:
        print(f"WARNING: skipped {len(skipped)} missing/corrupt images: {skipped}")
        print("Re-run with the COMPLETE dataset before reporting final numbers.")
    if not pairs:
        sys.exit("no images loaded - check data/raw/images and data/raw/masks")

    log = (not a.limit) or a.force_log
    rows = []
    for study, stage, label, ptxt, fn in CONFIGS:
        t0 = time.time()
        scores = [iou(fn(g), m) for g, m in pairs]
        dt = (time.time() - t0) / len(pairs)
        mean, std = float(np.mean(scores)), float(np.std(scores))
        rows.append((study, stage, label, ptxt, dt, mean))
        print(f"[{study:8s}] {label:10s} {ptxt:14s} IoU={mean:.4f} +- {std:.4f}   {dt:.2f}s/img")

    if not log:
        print("\n(quick try: nothing written to the CSV. Run without --limit to log.)")
        return

    new = not os.path.exists(a.csv)
    os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
    start = 1
    if not new:
        with open(a.csv) as f:
            start = sum(1 for r in csv.reader(f) if r and r[0].startswith("enh_")) + 1
    with open(a.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow("run_id,date,author,pipeline,stage,method,params,seed,time_s,dev_iou".split(","))
        for k, (study, stage, label, ptxt, dt, mean) in enumerate(rows):
            w.writerow([f"enh_{start + k:02d}", datetime.date.today().isoformat(), a.author,
                        "enh-study", stage, label, f"{study};{ptxt}", 42, f"{dt:.3f}", f"{mean:.4f}"])
    print(f"\nlogged {len(rows)} rows to {a.csv}")


if __name__ == "__main__":
    main()
