"""
Hand-checked tests for the restoration module (M3).
Every NumPy implementation is compared against the OpenCV version.
"""
import numpy as np
import cv2
import pytest
import sys
sys.path.insert(0, "src")
from restoration import (median_filter_numpy, alpha_trimmed_numpy,
                         mean_filter, max_filter, min_filter, midpoint_filter)
from data import add_salt_pepper
from metrics import psnr


PATCH = np.array([[10, 200, 30],
                  [40, 50, 60],
                  [70, 80, 255]], dtype=np.uint8)


def _rand_img(seed, shape=(60, 80)):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 256, shape).astype(np.uint8)


# ---------------- hand-worked examples ----------------
def test_median_hand_example():
    # sorted: 10 30 40 50 [60] 70 80 200 255 -> middle value = 60
    assert median_filter_numpy(PATCH, 3)[1, 1] == 60


def test_alpha_trimmed_hand_example():
    # drop 10 and 255 -> mean(30,40,50,60,70,80,200) = 75.71 -> 76
    assert alpha_trimmed_numpy(PATCH, 3, d=2)[1, 1] == 76


def test_max_min_midpoint_hand_example():
    assert max_filter(PATCH, 3)[1, 1] == 255
    assert min_filter(PATCH, 3)[1, 1] == 10
    # (255 + 10) / 2 = 132.5 -> rounds to 132 (round half to even)
    assert midpoint_filter(PATCH, 3)[1, 1] == 132


# ---------------- NumPy vs OpenCV ----------------
@pytest.mark.parametrize("k", [3, 5])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_median_matches_opencv(k, seed):
    img = _rand_img(seed)
    assert np.array_equal(median_filter_numpy(img, k), cv2.medianBlur(img, k))


@pytest.mark.parametrize("k", [3, 5])
def test_alpha_d0_equals_mean(k):
    img = _rand_img(3)
    diff = np.abs(alpha_trimmed_numpy(img, k, 0).astype(int)
                  - mean_filter(img, k).astype(int))
    assert diff.max() <= 1      # only rounding differences allowed


@pytest.mark.parametrize("k", [3, 5])
def test_alpha_max_d_equals_median(k):
    img = _rand_img(4)
    assert np.array_equal(alpha_trimmed_numpy(img, k, k * k - 1),
                          cv2.medianBlur(img, k))


def test_output_shape_and_dtype():
    img = _rand_img(5)
    out = median_filter_numpy(img, 3)
    assert out.shape == img.shape and out.dtype == np.uint8


# ---------------- invalid input ----------------
def test_even_kernel_raises():
    with pytest.raises(ValueError):
        median_filter_numpy(PATCH, 4)


def test_bad_d_raises():
    with pytest.raises(ValueError):
        alpha_trimmed_numpy(PATCH, 3, d=3)    # odd
    with pytest.raises(ValueError):
        alpha_trimmed_numpy(PATCH, 3, d=9)    # too large


# ---------------- behaviour that matters for cracks ----------------
def test_median_beats_mean_on_salt_pepper():
    clean = np.tile(np.linspace(80, 200, 80), (60, 1)).astype(np.uint8)
    noisy = add_salt_pepper(clean, amount=0.05, seed=0)
    assert psnr(clean, median_filter_numpy(noisy, 3)) > \
        psnr(clean, mean_filter(noisy, 3))


def test_median_keeps_crack_mean_blurs_it():
    # bright background (200) with a dark vertical crack 3 px wide (50)
    img = np.full((30, 30), 200, np.uint8)
    img[:, 14:17] = 50
    med = median_filter_numpy(img, 3)
    avg = mean_filter(img, 3)
    assert np.array_equal(med, img)            # crack kept exactly
    assert avg[15, 14] > 50 and avg[15, 13] < 200   # crack edges smeared
