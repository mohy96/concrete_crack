import numpy as np
import cv2
from enhancement import clahe, black_hat, median_filter, gaussian_filter
from restoration import median_filter_numpy
from segmentation import segment
from morphology import (opening, closing, remove_small_objects_numpy,
                        hole_filling, make_se, crack_measurement)


def baseline_trivial(gray_img):
    _, binary = cv2.threshold(gray_img, 127, 255, cv2.THRESH_BINARY)
    return binary


def baseline_simple(gray_img):
    _, binary = cv2.threshold(gray_img, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, se)


def pipeline_a(gray_img, config=None):
    cfg = config or {}
    clip = cfg.get("clip_limit", 2.0)
    tile = cfg.get("tile_size", 8)
    se_size = cfg.get("se_size", 3)

    enhanced = clahe(gray_img, clip_limit=clip, tile_size=tile)
    binary = segment(enhanced, method="otsu")
    se = make_se("rect", se_size)
    cleaned = opening(binary, se)
    return cleaned


def pipeline_b(gray_img, config=None):
    cfg = config or {}
    bh_size = cfg.get("bh_size", 15)
    med_k = cfg.get("med_k", 5)
    block = cfg.get("block", 51)
    C = cfg.get("C", 30)
    se_size = cfg.get("se_size", 3)

    bh = black_hat(gray_img, se_size=bh_size)
    smoothed = median_filter(bh, ksize=med_k)
    binary = segment(smoothed, method="adaptive", block=block, C=C)
    se = make_se("rect", se_size)
    cleaned = opening(binary, se)
    return cleaned


def pipeline_c(gray_img, config=None):
    cfg = config or {}
    clip = cfg.get("clip_limit", 2.0)
    tile = cfg.get("tile_size", 8)
    bh_size = cfg.get("bh_size", 15)
    med_k = cfg.get("med_k", 5)
    block = cfg.get("block", 101)
    C = cfg.get("C", 40)
    close_shape = cfg.get("close_shape", "ellipse")
    close_size = cfg.get("close_size", 7)
    min_area = cfg.get("min_area", 50)

    enhanced = clahe(gray_img, clip_limit=clip, tile_size=tile)
    bh = black_hat(enhanced, se_size=bh_size)
    smoothed = median_filter(bh, ksize=med_k)
    binary = segment(smoothed, method="adaptive", block=block, C=C)
    se_close = make_se(close_shape, close_size)
    closed = closing(binary, se_close)
    no_small = remove_small_objects_numpy(closed, min_area=min_area)
    filled = hole_filling(no_small)
    return filled


PIPELINES = {
    "baseline_trivial": baseline_trivial,
    "baseline_simple": baseline_simple,
    "A": pipeline_a,
    "B": pipeline_b,
    "C": pipeline_c,
}


def run(gray_img, name="C", config=None):
    fn = PIPELINES[name]
    if name in ("A", "B", "C"):
        return fn(gray_img, config)
    return fn(gray_img)
