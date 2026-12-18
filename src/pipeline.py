"""Single stage chain shared by baselines, pipelines A/B/C, evaluation and demo."""

from collections import OrderedDict
from time import perf_counter

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from src.config import NAMES, pipeline_config
from src.enhancement import (
    clahe,
    black_hat,
    median_filter,
    gaussian_filter,
    mean_filter,
    contrast_stretch,
    histogram_equalization_numpy,
)
from src.frequency import gaussian_filter_freq, apply_frequency_filter
from src.segmentation import segment, threshold_on_response
from src.morphology import make_se


def baseline_trivial(gray_img):
    """Fixed 127 inverse threshold: dark crack is foreground."""
    return cv2.threshold(gray_img, 127, 255, cv2.THRESH_BINARY_INV)[1]


def baseline_simple(gray_img):
    """Inverse Otsu followed by 3×3 rectangular opening."""
    binary = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, make_se("rect", 3))


def fast_remove_small(mask, min_area):
    """Production equivalent of NumPy small-object removal (8-connectivity)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255


def measure(mask):
    """8-connected count, pixel area and exclusive row/column bounding boxes."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    objects = []
    for x, y, width, height, area in stats[1:]:
        objects.append(
            {"area_px": int(area), "bbox": [int(y), int(x), int(y + height), int(x + width)]}
        )
    crack_pixels = int(np.count_nonzero(mask))
    return {
        "crack_pixels": crack_pixels,
        "total_pixels": int(mask.size),
        "area_ratio_percent": 100 * crack_pixels / mask.size,
        "num_cracks": n - 1,
        "objects": objects,
        "decision": "crack detected" if crack_pixels else "no crack detected",
    }


def build_stages(gray_img, name="C", config=None, measurement=True):
    """Execute a named chain on grayscale uint8 data; collect per-stage timings."""
    if gray_img.ndim != 2 or gray_img.dtype != np.uint8:
        raise ValueError("Expected 2-D uint8 grayscale image")
    cfg = pipeline_config(name, config)
    current = gray_img
    stages = OrderedDict(input=current)
    timings = OrderedDict()

    def step(label, fn):
        nonlocal current
        t0 = perf_counter()
        current = fn(current)
        timings[label] = perf_counter() - t0
        stages[label] = current

    if name == "baseline_trivial":
        step("threshold", baseline_trivial)
    elif name == "baseline_simple":
        step("otsu_opening", baseline_simple)
    else:
        enhancer = cfg["enhancement"]
        if enhancer == "clahe":
            step("clahe", lambda x: clahe(x, cfg["clip_limit"], cfg["tile_size"]))
        elif enhancer == "stretch":
            step("stretch", contrast_stretch)
        elif enhancer == "equalize":
            step("equalize", histogram_equalization_numpy)
        elif enhancer != "none":
            raise ValueError(f"Unknown enhancement: {enhancer}")
        bright = name != "A" and cfg["black_hat"]
        if bright:
            step("black_hat", lambda x: black_hat(x, cfg["bh_size"]))
        if name != "A":
            smooth = cfg["smoothing"]
            funcs = {"mean": mean_filter, "gaussian": gaussian_filter, "median": median_filter}
            if smooth in funcs:
                step(smooth, lambda x: funcs[smooth](x, cfg["med_k"]))
            elif smooth == "frequency":
                step(
                    "frequency",
                    lambda x: apply_frequency_filter(
                        x, gaussian_filter_freq(x.shape, cfg["cutoff"])
                    ),
                )

        def threshold(x):
            # Black-hat yields bright ridges; never apply a dark-ridge threshold directly.
            method = cfg["threshold"]
            if bright:
                if method == "otsu":
                    return threshold_on_response(x)
                if method == "global":
                    return (x > cfg["t"]).astype(np.uint8) * 255
                x = 255 - x
            if method == "global":
                return segment(x, method, t=cfg["t"])
            if method == "adaptive":
                return segment(x, method, block=cfg["block"], C=cfg["C"])
            return segment(x, method)

        step("threshold", threshold)
        if name == "C" and cfg["morphology"]:
            step(
                "closing",
                lambda x: cv2.morphologyEx(
                    x, cv2.MORPH_CLOSE, make_se(cfg["close_shape"], cfg["close_size"])
                ),
            )
            step("remove_small", lambda x: fast_remove_small(x, cfg["min_area"]))
            if cfg["fill_holes"]:
                step("fill_holes", lambda x: binary_fill_holes(x != 0).astype(np.uint8) * 255)
    t0 = perf_counter()
    result = measure(current) if measurement else None
    measure_time = perf_counter() - t0 if measurement else 0.0
    return {
        "mask": current,
        "stages": stages,
        "timings": timings,
        "measurement": result,
        "measurement_time": measure_time,
        "total_time": sum(timings.values()) + measure_time,
    }


def run(gray_img, name="C", config=None):
    """Return just the mask (efficient for experiments)."""
    return build_stages(gray_img, name, config, measurement=False)["mask"]


def pipeline_a(gray_img, config=None):
    """Spatial enhancement + global/Otsu segmentation."""
    return run(gray_img, "A", config)


def pipeline_b(gray_img, config=None):
    """Add local enhancement, smoothing and response segmentation."""
    return run(gray_img, "B", config)


def pipeline_c(gray_img, config=None):
    """Add morphology and cleanup to Pipeline B."""
    return run(gray_img, "C", config)


PIPELINES = {
    "baseline_trivial": baseline_trivial,
    "baseline_simple": baseline_simple,
    "A": pipeline_a,
    "B": pipeline_b,
    "C": pipeline_c,
}
