"""
Noise models and restoration filters.
Owner: M3 (Restoration + Frequency Engineer)

NumPy implementations required:
  1. Median filter
  2. Alpha-trimmed mean filter
"""
import numpy as np
import cv2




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
