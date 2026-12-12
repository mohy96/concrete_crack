"""M2 experiments: enhancement ablation + smoothing kernel size + black-hat SE size.
DEV split only. (v2: fair comparison - the adaptive-threshold offset C is re-tuned
for every enhancement, because M4 tuned C=40 on UN-enhanced images.)

Run from the repo root:
  python experiments/run_enhancement_exp.py --limit 20     # quick try, NOT logged
  python experiments/run_enhancement_exp.py                # all dev images, logged

Design (one factor at a time):
  * Downstream for "dark crack" images = adaptive threshold, block=151,
    with C chosen as the best of C_GRID on the dev images (the chosen C is logged).
  * Black-hat makes cracks BRIGHT, so its downstream is threshold_on_response (Otsu).
  Study 1  enhancement ablation : none | hist-eq | CLAHE | black-hat(15) | median(3)
  Study 2  smoothing kernel size: median ksize 3 / 5 / 7
  Study 3  black-hat SE size    : 5 / 9 / 15

Uses src/data.py (load_split, load_image, load_mask) and configs/splits.json.
The TEST split is never touched. Rows are appended to experiments/experiments.csv.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, csv, time, datetime
import numpy as np
import cv2
from src.data import load_split, load_image, load_mask
from src.segmentation import segment, threshold_on_response
from src import enhancement as E

BLOCK = 151                  # M4's best block size (fixed)
C_GRID = [10, 20, 30, 40, 60, 80, 100, 120]   # adaptive offsets tried for every "dark crack" method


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


# ---- enhancement steps: gray -> gray -------------------------------------
def e_none(g):          return g
def e_histeq(g):        return E.histogram_equalization_numpy(g)
def e_clahe(g):         return E.clahe(g, 2.0, 8)
def e_median(k):        return lambda g: E.median_filter(g, k)
def e_blackhat(se):     return lambda g: E.black_hat(g, se)


# (study, stage, label, params text, enhancement fn, crack_is_dark)
CONFIGS = [
    ("ablation", "enhancement", "none",      "-",             e_none,      True),
    ("ablation", "enhancement", "hist-eq",   "numpy",         e_histeq,    True),
    ("ablation", "enhancement", "clahe",     "clip=2;tile=8", e_clahe,     True),
    ("ablation", "enhancement", "black-hat", "se=15",         e_blackhat(15), False),
    ("ablation", "enhancement", "median",    "k=3",           e_median(3), True),
    ("kernel",   "smoothing",   "median",    "k=3",           e_median(3), True),
    ("kernel",   "smoothing",   "median",    "k=5",           e_median(5), True),
    ("kernel",   "smoothing",   "median",    "k=7",           e_median(7), True),
    ("se-size",  "enhancement", "black-hat", "se=5",          e_blackhat(5),  False),
    ("se-size",  "enhancement", "black-hat", "se=9",          e_blackhat(9),  False),
    ("se-size",  "enhancement", "black-hat", "se=15",         e_blackhat(15), False),
]


def evaluate(pairs, enh_fn, crack_is_dark):
    """Returns (best_C or None, mean IoU, std IoU, seconds/img)."""
    t0 = time.time()
    enhanced = [enh_fn(g) for g, _ in pairs]
    masks = [m for _, m in pairs]
    if not crack_is_dark:
        s = [iou(threshold_on_response(x), m) for x, m in zip(enhanced, masks)]
        return None, float(np.mean(s)), float(np.std(s)), (time.time() - t0) / len(pairs)
    best = None
    for C in C_GRID:
        s = [iou(segment(x, "adaptive", block=BLOCK, C=C), m) for x, m in zip(enhanced, masks)]
        r = (float(np.mean(s)), float(np.std(s)), C)
        if best is None or r[0] > best[0]:
            best = r
    return best[2], best[0], best[1], (time.time() - t0) / len(pairs)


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

    crack = np.mean([m.mean() for _, m in pairs]) * 100
    print(f"mean crack area in the masks: {crack:.2f}%  (should be about 1-3%; "
          f"if it is above 10%, data/raw/masks is wrong)")
    if crack > 10:
        sys.exit("masks look wrong (too much 'crack'): check data/raw/masks contains the BW masks")

    log = (not a.limit) or a.force_log
    rows = []
    for study, stage, label, ptxt, fn, dark in CONFIGS:
        C, mean, std, dt = evaluate(pairs, fn, dark)
        ptxt_full = ptxt if C is None else f"{ptxt};C={C}" if ptxt != "-" else f"C={C}"
        rows.append((study, stage, label, ptxt_full, dt, mean))
        print(f"[{study:8s}] {label:10s} {ptxt_full:20s} IoU={mean:.4f} +- {std:.4f}   {dt:.2f}s/img")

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
