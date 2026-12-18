"""Evaluate a frozen pipeline and baselines on complete, fixed splits."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CONFIGS, NAMES, final_config
from src.data import ROOT, SIZE, load_pair, resolve_pairs
from src.metrics import iou
from src.pipeline import build_stages
from src.run_pipeline import overlay_rgb

EXP = ROOT / "experiments"


def write_csv(path, rows):
    """Write a nonempty sequence of mappings as CSV."""
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(pred, gt):
    """Calculate overlap, precision, recall, and estimated crack area."""
    p, g = pred != 0, gt != 0
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    precision = tp / (tp + fp) if tp + fp else float(not g.any())
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {
        "iou": float(iou(pred, gt)),
        "precision": precision,
        "recall": recall,
        "pred_pct": float(p.mean() * 100),
        "gt_pct": float(g.mean() * 100),
        "area_error_pp": float(abs(p.mean() - g.mean()) * 100),
    }


def summarize(rows):
    """Summary including population standard deviation and extremes."""
    scores = np.array([r["iou"] for r in rows])
    best, worst = rows[int(scores.argmax())], rows[int(scores.argmin())]
    return {
        "pipeline": rows[0]["pipeline"],
        "n": len(rows),
        "mean_iou": float(scores.mean()),
        "std_iou": float(scores.std()),
        "best_image": best["image"],
        "best_iou": best["iou"],
        "worst_image": worst["image"],
        "worst_iou": worst["iou"],
        "mean_time_s": float(np.mean([r["time_s"] for r in rows])),
        "mean_area_error_pp": float(np.mean([r["area_error_pp"] for r in rows])),
    }


def classify(result, gt):
    """Evidence-based candidate category; visual confirmation is still required."""
    final = stats(result["mask"], gt)
    stages = result["stages"]
    seg = next(
        (v for k, v in reversed(list(stages.items())) if k in {"threshold", "otsu_opening"}),
        result["mask"],
    )
    before = stats(seg, gt)
    if before["iou"] - final["iou"] > 0.05:
        return (
            "refinement damage",
            "morphology",
            "Reduce closing/min-area or disable hole filling on development data.",
        )
    if final["recall"] < 0.3:
        return (
            "missed crack",
            "segmentation or smoothing",
            "Use a smaller kernel or reduce the response threshold on development data.",
        )
    if final["precision"] < 0.3:
        return (
            "false-positive texture",
            "enhancement or segmentation",
            "Compare a stronger response threshold or size/shape filtering on dev data.",
        )
    return (
        "partial overlap",
        "segmentation boundary",
        "Compare smaller structuring elements and preserve scale on development data.",
    )


def panel(result, gt, path):
    """Save all sequential images plus prediction overlay and colored error map."""
    p, g = result["mask"] != 0, gt != 0
    error = np.zeros(gt.shape + (3,), np.uint8)
    error[p & g] = (255, 255, 255)
    error[p & ~g] = (0, 0, 255)  # OpenCV BGR red
    error[~p & g] = (255, 0, 0)
    images = list(result["stages"].items()) + [
        ("ground truth", gt),
        (
            "overlay",
            cv2.cvtColor(
                overlay_rgb(result["stages"]["input"], result["mask"]), cv2.COLOR_RGB2BGR
            ),
        ),
        ("error red=FP blue=FN", error),
    ]
    tiles = []
    for title, img in images:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        tile = cv2.resize(img, (256, 256), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(tile, (0, 0), (255, 21), (0, 0, 0), -1)
        cv2.putText(
            tile,
            title,
            (4, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(path), np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)])
    )


def evaluate(split, source=None, out=EXP, limit=None):
    """Load dataset once; use identical inputs for every model and save reproducible evidence."""
    selected, cfg = final_config(source, require_frozen=(split == "test"))
    paths = resolve_pairs(split)
    if limit and split == "test":
        raise ValueError("Test evaluation cannot use a subset")
    if limit:
        paths = paths[:limit]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config_path = Path(source or CONFIGS / "final.yaml")
    fingerprint = hashlib.sha256(config_path.read_bytes()).hexdigest()
    freeze_path = out / ".test_opened"
    if split == "test" and freeze_path.exists():
        if freeze_path.read_text().strip() != fingerprint:
            raise ValueError("Test was opened with a different config. Do not retune on test.")
    cv2.setNumThreads(1)
    wall_start = perf_counter()
    names = list(NAMES)
    # Final is reported separately, even when its architecture is A, B, or C.
    runs = [(name, name, None) for name in names] + [("final", selected, cfg)]
    rows = {label: [] for label, _, _ in runs}
    stages = []
    measurements = []
    for i, (ip, mp) in enumerate(paths):
        t0 = perf_counter()
        gray, gt = load_pair(ip, mp)
        prep = perf_counter() - t0
        for label, name, params in runs:
            result = build_stages(gray, name, params, measurement=(label == "final"))
            score = stats(result["mask"], gt)
            row = {
                "pipeline": label,
                "image": ip.name,
                **score,
                "time_s": result["total_time"],
            }
            rows[label].append(row)
            if label == "final":
                m = result["measurement"]
                measurements.append(
                    {
                        "image": ip.name,
                        **{k: v for k, v in m.items() if k != "objects"},
                        "gt_pct": score["gt_pct"],
                        "area_error_pp": score["area_error_pp"],
                        "objects_json": json.dumps(m["objects"]),
                    }
                )
                for stage, elapsed in {
                    "load_image_and_mask": prep,
                    **result["timings"],
                    "measurement": result["measurement_time"],
                }.items():
                    stages.append({"image": ip.name, "stage": stage, "time_s": elapsed})
        if (i + 1) % 25 == 0:
            print(f"{split}: {i + 1}/{len(paths)}", flush=True)
    summaries = [summarize(v) for v in rows.values()]
    for row in summaries:
        print(f"{row['pipeline']:18} IoU {row['mean_iou']:.4f} ± {row['std_iou']:.4f}")
    write_csv(out / f"{split}_summary.csv", summaries)
    write_csv(out / f"{split}_per_image.csv", [r for v in rows.values() for r in v])
    write_csv(out / f"{split}_measurements.csv", measurements)
    write_csv(out / f"{split}_stage_times.csv", stages)
    # Save failure evidence, not fabricated visual diagnoses.
    by_name = {i.name: (i, m) for i, m in paths}
    failures = []
    for rank, row in enumerate(sorted(rows["final"], key=lambda r: r["iou"])[:20], 1):
        ip, mp = by_name[row["image"]]
        gray, gt = load_pair(ip, mp)
        result = build_stages(gray, selected, cfg, measurement=False)
        category, cause, fix = classify(result, gt)
        path = out / f"failures_{split}" / f"{rank:02d}_{ip.stem}.png"
        panel(result, gt, path)
        failures.append(
            {
                "rank": rank,
                **row,
                "candidate_category": category,
                "candidate_stage": cause,
                "proposed_fix": fix,
                "visual_confirmation": "PENDING TEAM REVIEW",
                "panel": path.name,
            }
        )
    write_csv(out / f"failures_{split}" / "failures.csv", failures)
    counts = Counter(f["candidate_category"] for f in failures)
    print("Failure candidates (requires visual review):", dict(counts))
    wall_elapsed = perf_counter() - wall_start
    write_csv(
        out / f"{split}_runtime.csv",
        [
            {
                "images": len(paths),
                "seconds": wall_elapsed,
                "includes": "all methods, load, failure panels",
            }
        ],
    )
    print(f"Full {split} evaluation: {wall_elapsed:.2f} seconds")
    # Reproduction with same hash is allowed; different hash is prohibited.
    if split == "test":
        freeze_path.write_text(fingerprint + "\n")
    return summaries


def main():
    """CLI for reproducible evaluation."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--config", help="Final YAML file", default=str(CONFIGS / "final.yaml"))
    p.add_argument("--out", type=Path, default=EXP)
    p.add_argument("--limit", type=int, help="Development smoke test only")
    a = p.parse_args()
    evaluate(a.split, a.config, a.out, a.limit)


if __name__ == "__main__":
    main()
