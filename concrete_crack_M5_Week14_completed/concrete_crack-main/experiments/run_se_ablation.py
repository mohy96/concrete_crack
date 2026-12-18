import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import iou
from enhancement import clahe, black_hat, median_filter
from segmentation import threshold_on_response
from morphology import closing, make_se, remove_small_objects_numpy, hole_filling
from run_experiments import load_dev_set

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments.csv")
HEADER = ["run_id", "date", "author", "pipeline", "stage", "method",
          "params", "seed", "time_s", "dev_iou"]
SEED = 42
AUTHOR = "M5"
PREFIX = "se_m5_"


def pipeline_c_se(gray, shape="ellipse", size=7, use_closing=True):
    enhanced = clahe(gray, clip_limit=2.0, tile_size=8)
    bh = black_hat(enhanced, se_size=15)
    smoothed = median_filter(bh, ksize=5)
    binary = threshold_on_response(smoothed)
    if use_closing:
        binary = closing(binary, make_se(shape, size))
    cleaned = remove_small_objects_numpy(binary, min_area=50)
    return hole_filling(cleaned)


def load_pair(image_path, mask_path):
    gray = cv2.resize(cv2.imread(image_path, cv2.IMREAD_GRAYSCALE), (512, 512))
    mask = cv2.resize(cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE), (512, 512))
    return gray, (mask > 127).astype(np.uint8) * 255


def build_runs():
    runs = [("no_closing", "closing=off", dict(use_closing=False))]
    for shape in ["ellipse", "rect", "cross", "hline", "vline"]:
        runs.append((f"shape_{shape}", f"shape={shape};size=7",
                     dict(shape=shape, size=7)))
    for size in [5, 11, 15]:
        runs.append((f"hline_size_{size}", f"shape=hline;size={size}",
                     dict(shape="hline", size=size)))
        runs.append((f"vline_size_{size}", f"shape=vline;size={size}",
                     dict(shape="vline", size=size)))
    return runs


def evaluate(examples, **kwargs):
    scores = []
    t0 = time.time()
    for gray, gt in examples:
        scores.append(iou(pipeline_c_se(gray, **kwargs), gt))
    return np.array(scores), time.time() - t0


def already_logged():
    if not os.path.exists(CSV_PATH):
        return False
    with open(CSV_PATH, newline="") as f:
        return any(row and row[0].startswith(PREFIX) for row in csv.reader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    pairs = load_dev_set()
    if not pairs:
        sys.exit("No dev images found. Run data/download.py first.")
    if args.limit:
        pairs = pairs[:args.limit]
    save = args.limit is None
    if save and already_logged() and not args.force:
        sys.exit("SE ablation rows already exist in experiments.csv. Use --force to add them again.")

    print(f"Loaded {len(pairs)} dev images")
    print("Saving to experiments.csv" if save else "DRY RUN: nothing is saved")
    examples = [load_pair(ip, mp) for ip, mp in pairs]

    writer = None
    if save:
        new_file = not os.path.exists(CSV_PATH)
        handle = open(CSV_PATH, "a", newline="")
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(HEADER)

    for n, (method, params, kwargs) in enumerate(build_runs(), start=1):
        scores, elapsed = evaluate(examples, **kwargs)
        if writer:
            writer.writerow([f"{PREFIX}{n:02d}", time.strftime("%Y-%m-%d"), AUTHOR,
                             "C", "se_study", method, params, SEED,
                             f"{elapsed:.3f}", f"{scores.mean():.4f}"])
            handle.flush()
        print(f"{method:18s} {params:24s} IoU={scores.mean():.4f} "
              f"std={scores.std():.4f} time={elapsed:.1f}s")

    if writer:
        handle.close()
    print("DONE")


if __name__ == "__main__":
    main()
