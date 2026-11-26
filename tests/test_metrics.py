"""
Hand-checked tests for metrics module.
"""
import numpy as np
import sys
sys.path.insert(0, "src")
from metrics import mse, psnr, iou, crack_area_ratio


def test_mse():
    a = np.array([10, 20, 30], dtype=np.uint8)
    b = np.array([10, 20, 30], dtype=np.uint8)
    assert mse(a, b) == 0.0, "Identical images -> MSE=0"

    a = np.array([0, 0], dtype=np.uint8)
    b = np.array([10, 10], dtype=np.uint8)
    assert mse(a, b) == 100.0, "MSE of [0,0] vs [10,10] = 100"
    print("test_mse PASSED")


def test_psnr():
    a = np.array([100], dtype=np.uint8)
    b = np.array([100], dtype=np.uint8)
    assert psnr(a, b) == float("inf"), "Identical -> inf"
    print("test_psnr PASSED")


def test_iou():
    # Hand-worked: intersection=1, union=3 -> 1/3
    a = np.array([255, 255, 0], dtype=np.uint8)
    b = np.array([0, 255, 255], dtype=np.uint8)
    result = iou(a, b)
    assert abs(result - 1 / 3) < 1e-9, (
        f"IoU should be 0.333, got {result}")

    # Both empty -> 1.0
    a = np.array([0, 0, 0], dtype=np.uint8)
    b = np.array([0, 0, 0], dtype=np.uint8)
    assert iou(a, b) == 1.0, "Both empty -> IoU=1"
    print("test_iou PASSED")


def test_crack_area():
    mask = np.array([0, 255, 0, 0], dtype=np.uint8)
    assert crack_area_ratio(mask) == 25.0, (
        "1 out of 4 = 25%")
    print("test_crack_area PASSED")


if __name__ == "__main__":
    test_mse()
    test_psnr()
    test_iou()
    test_crack_area()
    print("\nAll metric tests PASSED!")
