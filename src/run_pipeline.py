"""CLI and shared raw-image entry point. No duplicated pipeline logic."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import final_config, pipeline_config
from src.data import prepare_image, SIZE
from src.pipeline import build_stages

DEFAULT_CONFIG = pipeline_config("C")


def prepare(image, size=SIZE):
    """Prepare a raw file or RGB array using project's shared loader."""
    return prepare_image(image, size)


def run_pipeline(image, config=None, size=SIZE, name=None):
    """Run saved final config by default; return mask, stages, measurements and times."""
    if name is None and (
        config is None or isinstance(config, (str, Path)) or "pipeline" in config
    ):
        name, cfg = final_config(config)
    else:
        name = name or "C"
        cfg = pipeline_config(name, config)
    t0 = perf_counter()
    gray = prepare(image, size)
    prep_time = perf_counter() - t0
    result = build_stages(gray, name, cfg)
    result["preparation_time"] = prep_time
    result["total_time"] += prep_time
    result["pipeline"] = name
    return result


def overlay_rgb(gray, mask, alpha=0.5):
    """Overlay predicted foreground in red."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float64)
    hit = mask > 0
    rgb[hit] = (1 - alpha) * rgb[hit] + alpha * np.array([255, 0, 0])
    return rgb.astype(np.uint8)


def main():
    """Run saved pipeline and optionally export mask, overlay and JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out")
    parser.add_argument("--config", help="Final YAML/JSON file")
    args = parser.parse_args()
    result = run_pipeline(args.image, args.config)
    report = dict(
        result["measurement"],
        pipeline=result["pipeline"],
        timings_s=result["timings"],
        preparation_time_s=result["preparation_time"],
        measurement_time_s=result["measurement_time"],
        total_time_s=result["total_time"],
    )
    print(json.dumps(report, indent=2))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(args.image).stem
        cv2.imwrite(str(out / f"{stem}_mask.png"), result["mask"])
        overlay = overlay_rgb(result["stages"]["input"], result["mask"])
        cv2.imwrite(str(out / f"{stem}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        (out / f"{stem}_measurements.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
