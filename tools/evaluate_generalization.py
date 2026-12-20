"""External DeepCrack benchmark: reuse the frozen pipeline, with no learned model or tuning."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import final_config, verify_frozen_marker
from src.data import IMAGE_EXTENSIONS, load_pair
from src.metrics import iou
from src.pipeline import build_stages

SOURCE = "https://github.com/yhlleo/DeepCrack"
CITATION = (
    "Liu et al. (2019), DeepCrack, Neurocomputing 338:139-153. "
    "DOI 10.1016/j.neucom.2019.01.036; non-commercial research/educational use."
)

def index(directory):
    """Map each image filename stem to exactly one path."""
    result = {}
    for entry in sorted(Path(directory).iterdir()):
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
            key = entry.stem.casefold()
            if key in result:
                raise ValueError(f"Duplicate stem: {entry}")
            result[key] = entry
    return result

def evaluate(images, masks, output):
    """Evaluate all named test pairs with the original frozen method."""
    a, b = index(images), index(masks)
    if not a or set(a) != set(b):
        raise ValueError("External test images and labels must have identical named stems.")
    cfg_path = ROOT / "configs/final.yaml"
    fingerprint = verify_frozen_marker(cfg_path, ROOT / "experiments/.test_opened")
    name, cfg = final_config(cfg_path, require_frozen=True)
    cv2.setNumThreads(1)
    rows = []
    start = perf_counter()
    for key in sorted(a):
        g, gt = load_pair(a[key], b[key])
        r = build_stages(g, name, cfg)
        rows.append({"image": a[key].name, "iou": float(iou(r["mask"], gt)),
                     "pred_pct": float((r["mask"] > 0).mean() * 100),
                     "gt_pct": float((gt > 0).mean() * 100), "time_s": r["total_time"]})
    if not any(x["gt_pct"] > 0 for x in rows):
        raise ValueError("All external ground truths were empty; verify annotation format.")
    scores = [r["iou"] for r in rows]
    summary = {"dataset": "DeepCrack (official test_img/test_lab)", "source": SOURCE,
               "citation": CITATION, "utc": datetime.now(timezone.utc).isoformat(),
               "images": len(scores), "mean_iou": float(np.mean(scores)),
               "std_iou": float(np.std(scores)), "config_sha256_lf": fingerprint,
               "seconds": perf_counter() - start, "no_tuning": True}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "generalization_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "generalization_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "experiments")
    args = p.parse_args()
    evaluate(args.images, args.masks, args.out)
