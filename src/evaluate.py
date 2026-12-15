import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from data import load_split
from metrics import iou
from pipeline import run as run_named
from run_pipeline import run_pipeline, prepare

ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
SPLIT_PATH = os.path.join(ROOT, "configs", "splits.json")
EXP_DIR = os.path.join(ROOT, "experiments")
LOCK_PATH = os.path.join(EXP_DIR, ".test_opened")
PIPELINE_NAMES = ["baseline_trivial", "baseline_simple", "A", "B", "C"]
SIZE = (512, 512)
TILE = 256


def load_pairs(split):
    entries = load_split(SPLIT_PATH)[split]
    pairs, missing = [], 0
    for img_rel, mask_rel in entries:
        ip = os.path.join(ROOT, img_rel.replace("\\", "/"))
        mp = os.path.join(ROOT, mask_rel.replace("\\", "/"))
        if os.path.exists(ip) and os.path.exists(mp):
            pairs.append((ip, mp))
        else:
            missing += 1
    return pairs, missing


def load_example(image_path, mask_path):
    gray = cv2.resize(cv2.imread(image_path, cv2.IMREAD_GRAYSCALE), SIZE)
    mask = cv2.resize(cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE), SIZE)
    return gray, (mask > 127).astype(np.uint8) * 255


def error_stats(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {
        "precision": precision,
        "recall": recall,
        "pred_pct": 100.0 * p.sum() / p.size,
        "gt_pct": 100.0 * g.sum() / g.size,
    }


def evaluate_pipeline(name, pairs, config=None):
    rows = []
    for ip, mp in pairs:
        gray, gt = load_example(ip, mp)
        t0 = time.perf_counter()
        pred = run_named(gray, name, config)
        elapsed = time.perf_counter() - t0
        row = {"pipeline": name, "image": os.path.basename(ip),
               "iou": float(iou(pred, gt)), "time_s": elapsed}
        row.update(error_stats(pred, gt))
        rows.append(row)
    return rows


def summarize(rows):
    scores = np.array([r["iou"] for r in rows])
    best = rows[int(scores.argmax())]
    worst = rows[int(scores.argmin())]
    return {
        "pipeline": rows[0]["pipeline"],
        "n": len(rows),
        "mean_iou": float(scores.mean()),
        "std_iou": float(scores.std()),
        "best": f'{best["image"]} ({best["iou"]:.4f})',
        "worst": f'{worst["image"]} ({worst["iou"]:.4f})',
        "mean_time_s": float(np.mean([r["time_s"] for r in rows])),
    }


def failure_hint(precision, recall):
    if recall < 0.3 and precision < 0.3:
        return "missed_and_false_positive"
    if recall < 0.3:
        return "mostly_missed_crack"
    if precision < 0.3:
        return "mostly_false_positive"
    return "partial_overlap"


def error_map(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    out = np.zeros(pred.shape + (3,), np.uint8)
    out[p & g] = (255, 255, 255)
    out[p & ~g] = (0, 0, 255)
    out[~p & g] = (255, 0, 0)
    return out


def make_tile(title, img):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    tile = cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(tile, (0, 0), (TILE, 18), (0, 0, 0), -1)
    cv2.putText(tile, title, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def make_panel(tiles, columns=4):
    blank = np.zeros((TILE, TILE, 3), np.uint8)
    while len(tiles) % columns:
        tiles.append(blank)
    rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    return np.vstack(rows)


def failure_analysis(rows, pairs_by_name, pipeline, config, count, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    worst = sorted(rows, key=lambda r: r["iou"])[:count]
    report = []
    for rank, row in enumerate(worst, start=1):
        ip, mp = pairs_by_name[row["image"]]
        gray, gt = load_example(ip, mp)
        tiles = [make_tile("input", gray), make_tile("ground truth", gt)]
        if pipeline == "C":
            result = run_pipeline(gray, config)
            for name, img in result["stages"].items():
                if name != "input":
                    tiles.append(make_tile(name, img))
            pred = result["mask"]
        else:
            pred = run_named(gray, pipeline, config)
            tiles.append(make_tile("prediction", pred))
        tiles.append(make_tile("error (red=FP blue=FN)", error_map(pred, gt)))
        stem = os.path.splitext(row["image"])[0]
        cv2.imwrite(os.path.join(out_dir, f"{rank:02d}_{stem}.png"),
                    make_panel(tiles))
        report.append({
            "rank": rank, "image": row["image"], "iou": round(row["iou"], 4),
            "precision": round(row["precision"], 4),
            "recall": round(row["recall"], 4),
            "gt_pct": round(row["gt_pct"], 3),
            "pred_pct": round(row["pred_pct"], 3),
            "hint": failure_hint(row["precision"], row["recall"]),
            "category": "", "cause": "", "fix": "",
        })
    path = os.path.join(out_dir, "failures.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0].keys()))
        writer.writeheader()
        writer.writerows(report)
    return path


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--pipelines", nargs="+", default=PIPELINE_NAMES)
    parser.add_argument("--final", default="C")
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--failures", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.split == "test":
        if args.limit:
            sys.exit("--limit is not allowed on the test split")
        if os.path.exists(LOCK_PATH) and not args.force:
            sys.exit("The test set was already opened once. "
                     "Use --force only if you are sure.")

    config = json.loads(args.config) if args.config else None
    pairs, missing = load_pairs(args.split)
    if not pairs:
        sys.exit("No images found. Run data/download.py first.")
    if args.limit:
        pairs = pairs[:args.limit]
    print(f"split={args.split} images={len(pairs)} missing={missing}")

    pairs_by_name = {os.path.basename(ip): (ip, mp) for ip, mp in pairs}
    os.makedirs(EXP_DIR, exist_ok=True)

    all_rows, summaries, final_rows = [], [], None
    for name in args.pipelines:
        rows = evaluate_pipeline(name, pairs, config if name in ("A", "B", "C") else None)
        all_rows.extend(rows)
        summary = summarize(rows)
        summaries.append(summary)
        if name == args.final:
            final_rows = rows
        print(f'{name:18s} IoU={summary["mean_iou"]:.4f} ± {summary["std_iou"]:.4f} '
              f'best={summary["best"]} worst={summary["worst"]} '
              f'time/img={summary["mean_time_s"]:.3f}s')

    write_csv(os.path.join(EXP_DIR, f"{args.split}_per_image.csv"), all_rows)
    write_csv(os.path.join(EXP_DIR, f"{args.split}_summary.csv"), summaries)

    if final_rows and args.failures > 0:
        folder = "failures" if args.split == "test" else "failures_dev"
        path = failure_analysis(final_rows, pairs_by_name, args.final, config,
                                args.failures, os.path.join(EXP_DIR, folder))
        print(f"failure analysis saved: {path}")

    if args.split == "test":
        with open(LOCK_PATH, "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
