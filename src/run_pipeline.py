import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from enhancement import clahe, black_hat, median_filter
from segmentation import threshold_on_response
from morphology import (closing, remove_small_objects_numpy, hole_filling,
                        make_se, crack_measurement)

DEFAULT_CONFIG = {
    "clip_limit": 2.0,
    "tile_size": 8,
    "bh_size": 15,
    "med_k": 5,
    "close_shape": "ellipse",
    "close_size": 7,
    "min_area": 50,
}
SIZE = (512, 512)


def prepare(image, size=SIZE):
    if isinstance(image, str):
        gray = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Cannot read image: {image}")
    else:
        arr = np.asarray(image)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.ndim == 3 and arr.shape[2] == 4:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
        elif arr.ndim == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        else:
            gray = arr
        gray = gray.astype(np.uint8)
    return cv2.resize(gray, size)


def run_pipeline(image, config=None, size=SIZE):
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    gray = prepare(image, size)
    stages = OrderedDict([("input", gray)])
    timings = OrderedDict()
    current = gray

    def step(name, fn):
        nonlocal current
        t0 = time.perf_counter()
        current = fn(current)
        timings[name] = time.perf_counter() - t0
        stages[name] = current

    step("clahe", lambda x: clahe(x, clip_limit=cfg["clip_limit"],
                                  tile_size=cfg["tile_size"]))
    step("black_hat", lambda x: black_hat(x, se_size=cfg["bh_size"]))
    step("median", lambda x: median_filter(x, ksize=cfg["med_k"]))
    step("threshold", threshold_on_response)
    step("closing", lambda x: closing(
        x, make_se(cfg["close_shape"], cfg["close_size"])))
    step("remove_small", lambda x: remove_small_objects_numpy(
        x, min_area=cfg["min_area"]))
    step("fill_holes", hole_filling)

    return {
        "mask": current,
        "measurement": crack_measurement(current),
        "stages": stages,
        "timings": timings,
        "total_time": float(sum(timings.values())),
    }


def overlay_rgb(gray, mask, alpha=0.5):
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float64)
    red = np.array([255.0, 0.0, 0.0])
    hit = mask > 0
    rgb[hit] = (1 - alpha) * rgb[hit] + alpha * red
    return rgb.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = json.loads(args.config) if args.config else None
    result = run_pipeline(args.image, config)
    report = dict(result["measurement"])
    report["timings_s"] = {k: round(v, 4) for k, v in result["timings"].items()}
    report["total_time_s"] = round(result["total_time"], 4)
    print(json.dumps(report, indent=2))

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.image))[0]
        cv2.imwrite(os.path.join(args.out, f"{stem}_mask.png"), result["mask"])
        over = overlay_rgb(result["stages"]["input"], result["mask"])
        cv2.imwrite(os.path.join(args.out, f"{stem}_overlay.png"),
                    cv2.cvtColor(over, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
