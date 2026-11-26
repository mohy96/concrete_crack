"""
Baselines and Pipelines A, B, C.
Owner: M1 (Tech Lead)
"""
import numpy as np
import cv2


def baseline_trivial(gray_img):
    """Trivial baseline: fixed threshold = 127."""
    _, binary = cv2.threshold(gray_img, 127, 255,
                              cv2.THRESH_BINARY)
    return binary


def baseline_simple(gray_img):
    """Simple baseline: Otsu + 3x3 opening."""
    _, binary = cv2.threshold(gray_img, 0, 255,
                              cv2.THRESH_BINARY
                              + cv2.THRESH_OTSU)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, se)
    return opened


# TODO: Implement after all stages are built
def pipeline_a(gray_img, config=None):
    """Pipeline A: CLAHE -> Otsu -> basic opening."""
    pass


def pipeline_b(gray_img, config=None):
    """Pipeline B: + black-hat + median + adaptive."""
    pass


def pipeline_c(gray_img, config=None):
    """Pipeline C: + closing + small-obj removal + measure."""
    pass
