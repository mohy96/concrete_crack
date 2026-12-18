"""
Evaluation metrics: MSE, PSNR, IoU, count error.
Owner: M1 (Tech Lead + Data/Baseline)
"""
import numpy as np


def mse(a, b):
    """Mean Squared Error between two images."""
    _same_shape(a, b)
    return np.mean((a.astype(np.float64)
                    - b.astype(np.float64)) ** 2)


def psnr(a, b):
    """Peak Signal-to-Noise Ratio.

    Formula: PSNR = 10 * log10(255^2 / MSE)
    """
    m = mse(a, b)
    if m == 0:
        return float("inf")
    return 10.0 * np.log10(255.0 ** 2 / m)


def iou(pred, gt):
    """Intersection over Union for binary masks.

    Formula: IoU = |A ∩ B| / |A ∪ B|

    Args:
        pred: Predicted binary mask (0/255 or bool).
        gt: Ground-truth binary mask (0/255 or bool).

    Returns:
        IoU score in [0, 1].
    """
    _same_shape(pred, gt)
    a = pred.astype(bool)
    b = gt.astype(bool)
    intersection = (a & b).sum()
    union = (a | b).sum()
    if union == 0:
        return 1.0  # Both empty = perfect match
    return intersection / union


def crack_area_ratio(mask):
    """Calculate cracked area as percentage.

    Args:
        mask: Binary mask (0/255 or bool).

    Returns:
        Percentage of cracked pixels.
    """
    binary = mask.astype(bool)
    return 100.0 * binary.sum() / binary.size


def count_error(pred_count, gt_count):
    """Absolute count error."""
    return abs(pred_count - gt_count)


def _same_shape(a, b):
    """Prevent accidental NumPy broadcasting or empty-image metrics."""
    if np.shape(a) != np.shape(b) or np.size(a) == 0:
        raise ValueError("Metrics require same-shaped nonempty arrays")
