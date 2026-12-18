import numpy as np
import cv2
import pytest
from src.segmentation import (sobel_magnitude, otsu_threshold, segment,
                              global_threshold, otsu_segment)


def _img(seed=0, shape=(64, 64)):
    return (np.random.RandomState(seed).rand(*shape) * 255).astype(np.uint8)


def test_sobel_matches_opencv():
    img = _img()
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    assert np.abs(sobel_magnitude(img) - np.sqrt(gx**2 + gy**2)).max() < 1e-6


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_otsu_matches_opencv(seed):
    img = _img(seed)
    t_cv, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert abs(otsu_threshold(img) - t_cv) <= 1


def test_otsu_bimodal_manual():
    # manual example: half 50s, half 200s -> threshold must separate them
    img = np.array([[50] * 8 + [200] * 8] * 4, dtype=np.uint8)
    t = otsu_threshold(img)
    assert 50 <= t < 200
    assert (otsu_segment(img)[:, :8] == 255).all()   # dark side = crack
    assert (otsu_segment(img)[:, 8:] == 0).all()


def test_global_inverse():
    img = np.array([[10, 200]], dtype=np.uint8)
    assert (global_threshold(img, 127) == np.array([[255, 0]])).all()


@pytest.mark.parametrize("m", ["global", "otsu", "adaptive", "sobel", "log"])
def test_segment_output_format(m):
    out = segment(_img(), m)
    assert out.dtype == np.uint8 and out.shape == (64, 64)
    assert set(np.unique(out)) <= {0, 255}


def test_adaptive_finds_dark_line_under_gradient():
    # bright->dark illumination gradient with a thin dark line
    H, W = 100, 200
    img = np.tile(np.linspace(220, 90, W), (H, 1))
    img[:, 100] -= 60
    img = img.astype(np.uint8)
    m = segment(img, "adaptive", block=31, C=10)
    assert m[:, 100].mean() > 200            # line detected
    assert m[:, 20:60].mean() < 5            # smooth area clean
