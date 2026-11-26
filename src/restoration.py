"""
Noise models and restoration filters.
Owner: M3 (Restoration + Frequency Engineer)

NumPy implementations required:
  1. Median filter
  2. Alpha-trimmed mean filter
"""
import numpy as np
import cv2


def add_gaussian_noise(img, sigma=20, seed=0):
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount=0.05, seed=0):
    rng = np.random.default_rng(seed)
    noisy = img.copy()
    r = rng.random(img.shape)
    noisy[r < amount / 2] = 0
    noisy[r > 1 - amount / 2] = 255
    return noisy
    
# TODO: Implement median filter in NumPy
def median_filter_numpy(img, ksize=3):
    """Median filter using NumPy only.

    Hand-worked example: sort 9 values, pick middle.
    Must match cv2.medianBlur output.
    """
    pass


# TODO: Implement alpha-trimmed mean filter in NumPy
def alpha_trimmed_numpy(img, ksize=3, d=2):
    """Alpha-trimmed mean filter using NumPy only."""
    pass


# TODO: Add these functions:
# - mean_filter(img, ksize)
# - max_filter(img, ksize)
# - min_filter(img, ksize)
# - midpoint_filter(img, ksize)
