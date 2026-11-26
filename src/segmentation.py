"""
Edge detection, thresholding, edge linking.
Owner: M4 (Segmentation Engineer)

NumPy implementations required:
  1. Sobel gradient magnitude
  2. Otsu threshold
"""
import numpy as np
import cv2


# TODO: Implement Sobel magnitude in NumPy
def sobel_magnitude_numpy(img):
    """Sobel gradient magnitude using NumPy only.

    Hand-worked example on 3x3 patch.
    Must match cv2.Sobel-based magnitude.
    """
    pass


# TODO: Implement Otsu threshold in NumPy
def otsu_threshold_numpy(img):
    """Otsu automatic threshold using NumPy only.

    Hand-worked: compute between-class variance for
    a small histogram.
    Must match cv2.threshold(..., THRESH_OTSU).
    """
    pass


# TODO: Add these functions:
# - roberts_magnitude(img)
# - prewitt_magnitude(img)
# - laplacian_edges(img)
# - log_edges(img, sigma)
# - global_threshold(img, T)
# - adaptive_threshold(img, block_size, C)
# - hough_lines(binary_img)  # if needed
