"""Benchmark the same frozen method on every held-out image without tuning or changing evidence."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import final_config, verify_frozen_marker
from src.data import resolve_pairs
from src.metrics import iou
from src.pipeline import build_stages


def benchmark(output):
    """Process all 134 fixed test pairs using a single CPU thread."""
    config_path = ROOT / "configs/final.yaml"
    fingerprint = verify_frozen_marker(config_path, ROOT / "experiments/.test_opened")
    name, cfg = final_config(config_path, require_frozen=True)
    paths = resolve_pairs("test")
    if len(paths) != 134:
        raise ValueError("Expected the original 134-image test set")
    cv2.setNumThreads(1)
    from src.data import load_pair
    rows = []
    start = perf_counter()
    for ip, mp in paths:
        t = perf_counter()
        image, mask = load_pair(ip, mp)
        result = build_stages(image, name, cfg)
        rows.append({"image": ip.name, "iou": float(iou(result["mask"], mask)),
                     "seconds": perf_counter() - t})
        if len(rows) % 25 == 0:
            print(f"Test images: {len(rows)}/{len(paths)}", flush=True)
    total = perf_counter() - start
    in_colab = "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ
    cpu_only = not os.environ.get("COLAB_GPU") or os.environ.get("COLAB_GPU") == "0"
    # OpenCV and NumPy use CPU in this benchmark, even if other devices are present.
    with (ROOT / "experiments/test_summary.csv").open(newline="") as f:
        reference = next(r for r in csv.DictReader(f) if r["pipeline"] == "final")
    mean = float(np.mean([r["iou"] for r in rows]))
    with (ROOT / "experiments/test_per_image.csv").open(newline="") as f:
        local = {r["image"]: float(r["iou"]) for r in csv.DictReader(f)
                 if r["pipeline"] == "final"}
    match = set(local) == {r["image"] for r in rows}
    max_abs_iou_difference = (
        max(abs(local[r["image"]] - r["iou"]) for r in rows) if match else None
    )
    report = {
        "utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
        "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
        "colab_detected": in_colab, "cpu_runtime_selected": cpu_only,
        "opencv_threads": cv2.getNumThreads(), "images": len(rows),
        "seconds": total, "under_600_seconds": total < 600,
        "includes": "disk decode, resize, full frozen method, measurement and IoU",
        "config_sha256_lf": fingerprint, "mean_iou": mean,
        "reference_mean_iou": float(reference["mean_iou"]),
        "per_image_max_abs_iou_difference": max_abs_iou_difference,
        "matches_original_iou": match and max_abs_iou_difference <= 1e-6,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "iou", "seconds"])
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(report, indent=2))
    print(f"Saved benchmark: {output}")
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/colab_benchmark.json")
    args = parser.parse_args()
    benchmark(args.out)
