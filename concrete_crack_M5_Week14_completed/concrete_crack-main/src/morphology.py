"""
Morphological operations, measurement, object analysis.
Owner: M5 (Morphology + Evaluation Engineer)

NumPy implementations required:
  1. Erosion and dilation
  2. Small-object removal (by area)

Conventions used in this module
-------------------------------
* A binary image is either a bool array or a uint8 array with
  0 = background and 255 = crack (any non-zero value counts as crack).
  The output has the same "style" as the input: bool in -> bool out,
  anything else in -> uint8 0/255 out.
* A structuring element (SE) is a 2D array, non-zero = part of the SE.
  Its anchor (origin) is at (kh // 2, kw // 2), same as OpenCV.
* Borders match OpenCV's default: pixels outside the image never
  change the result (erosion treats them as 1, dilation as 0).
"""
import numpy as np
import cv2


# ---------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------
def _to_bool(img):
    """Any binary-like array -> bool array."""
    return np.asarray(img).astype(bool)


def _like_input(result_bool, original):
    """Return result in the same style as the input (bool or 0/255)."""
    if np.asarray(original).dtype == bool:
        return result_bool
    return result_bool.astype(np.uint8) * 255


def make_se(shape="rect", size=3):
    """Build a structuring element.

    shape: "rect", "ellipse", "cross" (all size x size),
           "hline" (1 x size), "vline" (size x 1).
    Linear SEs (hline / vline) are useful for bridging cracks that
    run in one direction.
    """
    if shape == "rect":
        return cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    if shape == "ellipse":
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    if shape == "cross":
        return cv2.getStructuringElement(cv2.MORPH_CROSS, (size, size))
    if shape == "hline":
        return np.ones((1, size), np.uint8)
    if shape == "vline":
        return np.ones((size, 1), np.uint8)
    raise ValueError(f"unknown SE shape: {shape}")


def _shifted_views(b, se, pad_value):
    """Yield, for every non-zero SE cell, the image shifted so that
    pixel (y, x) holds src(y + dy - ay, x + dx - ax).
    """
    se = np.asarray(se)
    kh, kw = se.shape
    ay, ax = kh // 2, kw // 2
    h, w = b.shape
    padded = np.pad(b, ((ay, kh - 1 - ay), (ax, kw - 1 - ax)),
                    mode="constant", constant_values=pad_value)
    for dy in range(kh):
        for dx in range(kw):
            if se[dy, dx]:
                yield padded[dy:dy + h, dx:dx + w]


# ---------------------------------------------------------------
# NumPy implementation 1a: erosion
# ---------------------------------------------------------------
def erode_numpy(binary_img, se):
    """Binary erosion using NumPy only.

    A pixel stays 1 only if EVERY pixel under the SE (placed on it)
    is 1. So erosion = logical AND of the shifted copies of the image.

    Hand-worked example (3x3 SE, all ones):

        input patch        output (eroded)
        0 0 0 0 0          0 0 0 0 0
        0 1 1 1 0          0 0 0 0 0
        0 1 1 1 0   --->   0 0 1 0 0     (only the centre pixel has
        0 1 1 1 0          0 0 0 0 0      all 9 neighbours = 1)
        0 0 0 0 0          0 0 0 0 0

    Must match cv2.erode output.
    """
    b = _to_bool(binary_img)
    out = np.ones_like(b)
    # Outside the image counts as 1, so the border never erodes.
    for view in _shifted_views(b, se, pad_value=True):
        out &= view
    return _like_input(out, binary_img)


# ---------------------------------------------------------------
# NumPy implementation 1b: dilation
# ---------------------------------------------------------------
def dilate_numpy(binary_img, se):
    """Binary dilation using NumPy only.

    A pixel becomes 1 if ANY pixel under the SE (placed on it) is 1.
    So dilation = logical OR of the shifted copies of the image.

    Hand-worked example (3x3 SE, all ones):

        input patch        output (dilated)
        0 0 0 0 0          0 0 0 0 0
        0 0 0 0 0          0 1 1 1 0
        0 0 1 0 0   --->   0 1 1 1 0     (the single pixel grows
        0 0 0 0 0          0 1 1 1 0      into the 3x3 shape of the SE)
        0 0 0 0 0          0 0 0 0 0

    Must match cv2.dilate output.
    """
    b = _to_bool(binary_img)
    out = np.zeros_like(b)
    # Outside the image counts as 0, so the border adds nothing.
    for view in _shifted_views(b, se, pad_value=False):
        out |= view
    return _like_input(out, binary_img)


def opening(img, se):
    """Opening = erosion then dilation. Removes small bright specks
    (surface-texture dots) smaller than the SE."""
    return dilate_numpy(erode_numpy(img, se), se)


def closing(img, se):
    """Closing = dilation then erosion. Bridges small gaps, which is
    what reconnects broken crack segments."""
    return erode_numpy(dilate_numpy(img, se), se)


# ---------------------------------------------------------------
# Connected components (NumPy + plain Python queue)
# ---------------------------------------------------------------
def connected_components(img, connectivity=1):
    """Label connected foreground components.

    connectivity=1 -> 4-neighbours, connectivity=2 -> 8-neighbours
    (same meaning as skimage.measure.label).

    Returns (labels, num): labels is int32 (0 = background, objects
    numbered 1..num in raster-scan order of their first pixel).
    """
    b = _to_bool(img)
    h, w = b.shape
    w2 = w + 2  # work on a 1-pixel zero border so we never go out of range
    padded = np.zeros((h + 2, w2), dtype=bool)
    padded[1:-1, 1:-1] = b
    flat = padded.ravel()
    labels = np.zeros(flat.size, dtype=np.int32)

    if connectivity == 1:
        offsets = (-1, 1, -w2, w2)
    elif connectivity == 2:
        offsets = (-1, 1, -w2, w2, -w2 - 1, -w2 + 1, w2 - 1, w2 + 1)
    else:
        raise ValueError("connectivity must be 1 or 2")

    num = 0
    for start in np.flatnonzero(flat):          # raster order
        if labels[start]:
            continue
        num += 1
        labels[start] = num
        stack = [start]
        while stack:
            p = stack.pop()
            for o in offsets:
                q = p + o
                if flat[q] and not labels[q]:
                    labels[q] = num
                    stack.append(q)

    labels = labels.reshape(h + 2, w2)[1:-1, 1:-1].copy()
    return labels, num


# ---------------------------------------------------------------
# NumPy implementation 2: small-object removal
# ---------------------------------------------------------------
def remove_small_objects_numpy(binary_img, min_area=50, connectivity=1):
    """Remove connected components smaller than min_area.

    Steps: (1) label components, (2) count pixels of each label with
    np.bincount, (3) keep only labels whose area >= min_area.
    An object with area exactly min_area is KEPT.

    Must match skimage.morphology.remove_small_objects
    (min_size = min_area, same connectivity).
    """
    b = _to_bool(binary_img)
    labels, num = connected_components(b, connectivity)
    if num == 0:
        return _like_input(b.copy(), binary_img)
    areas = np.bincount(labels.ravel(), minlength=num + 1)
    keep = areas >= min_area
    keep[0] = False                       # background is never foreground
    return _like_input(keep[labels], binary_img)


# ---------------------------------------------------------------
# Hole filling
# ---------------------------------------------------------------
def hole_filling(img):
    """Fill holes: background regions that do not touch the border.

    Background is labelled with 4-connectivity (the pair of
    8-connected foreground / 4-connected background), then every
    background component that does not touch the image border is
    turned into foreground.
    """
    b = _to_bool(img)
    bg_labels, num = connected_components(~b, connectivity=1)
    if num == 0:
        return _like_input(b.copy(), img)
    border = np.unique(np.concatenate([
        bg_labels[0, :], bg_labels[-1, :],
        bg_labels[:, 0], bg_labels[:, -1]]))
    is_hole = np.ones(num + 1, dtype=bool)
    is_hole[0] = False
    is_hole[border] = False               # touches border -> real background
    return _like_input(b | is_hole[bg_labels], img)


# ---------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------
def measure_objects(labeled_img):
    """Measure every labelled object.

    Returns a dict:
      count : number of objects
      areas : int array, areas[i] = pixel area of label i + 1
      bboxes: int array (count, 4) with (min_row, min_col, max_row,
              max_col); max_* are exclusive (same as skimage).
    """
    labels = np.asarray(labeled_img)
    num = int(labels.max()) if labels.size else 0
    if num == 0:
        return {"count": 0,
                "areas": np.zeros(0, dtype=np.int64),
                "bboxes": np.zeros((0, 4), dtype=np.int64)}

    areas = np.bincount(labels.ravel(), minlength=num + 1)[1:]

    rows, cols = np.nonzero(labels)
    lab = labels[rows, cols] - 1
    min_r = np.full(num, labels.shape[0], dtype=np.int64)
    min_c = np.full(num, labels.shape[1], dtype=np.int64)
    max_r = np.full(num, -1, dtype=np.int64)
    max_c = np.full(num, -1, dtype=np.int64)
    np.minimum.at(min_r, lab, rows)
    np.minimum.at(min_c, lab, cols)
    np.maximum.at(max_r, lab, rows)
    np.maximum.at(max_c, lab, cols)
    bboxes = np.stack([min_r, min_c, max_r + 1, max_c + 1], axis=1)
    return {"count": num, "areas": areas, "bboxes": bboxes}


def crack_measurement(binary_mask):
    """Cracked-area measurement for a binary mask.

    Returns a dict:
      crack_pixels, total_pixels,
      area_ratio_percent : crack pixels / total pixels * 100
                           (same formula as metrics.crack_area_ratio)
      num_cracks         : connected crack objects (8-connectivity)
    """
    b = _to_bool(binary_mask)
    crack = int(b.sum())
    _, n = connected_components(b, connectivity=2)
    return {
        "crack_pixels": crack,
        "total_pixels": int(b.size),
        "area_ratio_percent": 100.0 * crack / b.size,
        "num_cracks": n,
    }