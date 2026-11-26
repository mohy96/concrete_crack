"""
Spatial enhancement: point transforms, histogram
processing, smoothing, sharpening.
Owner: M2 (Enhancement Engineer)

NumPy implementations required:
  1. Histogram equalization
  2. General convolution (correlation)
"""
import numpy as np
import cv2


# TODO: Implement histogram equalization in NumPy
def histogram_equalization_numpy(img):
    """Histogram equalization using NumPy only.

    Steps:
      1. Compute histogram
      2. Compute CDF
      3. Map: s = round((L-1) * CDF(r))

    Must match cv2.equalizeHist output.
    """
    pass


# TODO: Implement general convolution in NumPy
def convolve2d_numpy(img, kernel, border="zero"):
    """2D convolution (correlation) using NumPy only.

    Must match cv2.filter2D output with same border.
    """
    pass


# TODO: Add these functions:
# - image_negative(img)
# - log_transform(img, c)
# - gamma_transform(img, gamma, c=1)
# - contrast_stretch(img, r_min, r_max)
# - clahe(img, clip_limit, tile_size)
# - black_hat(img, se_size)
# - mean_filter(img, ksize)
# - gaussian_filter(img, ksize, sigma)
# - median_filter(img, ksize)
# - laplacian_sharpen(img)
# - gradient_sharpen(img)
