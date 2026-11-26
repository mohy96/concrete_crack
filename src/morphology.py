"""
Morphological operations, measurement, object analysis.
Owner: M5 (Morphology + Evaluation Engineer)

NumPy implementations required:
  1. Erosion and dilation
  2. Small-object removal (by area)
"""
import numpy as np
import cv2
from skimage import measure


# TODO: Implement erosion in NumPy
def erode_numpy(binary_img, se):
    """Binary erosion using NumPy only.

    Hand-worked example: 3x3 SE on a small binary patch.
    Must match cv2.erode output.
    """
    pass


# TODO: Implement dilation in NumPy
def dilate_numpy(binary_img, se):
    """Binary dilation using NumPy only.

    Must match cv2.dilate output.
    """
    pass


# TODO: Implement small-object removal in NumPy
def remove_small_objects_numpy(binary_img, min_area=50):
    """Remove connected components smaller than min_area.

    Must match skimage.morphology.remove_small_objects.
    """
    pass


# TODO: Add these functions:
# - opening(img, se)
# - closing(img, se)
# - hole_filling(img)
# - connected_components(img)
# - measure_objects(labeled_img)  -> count, area, bbox
# - crack_measurement(binary_mask) -> area ratio
