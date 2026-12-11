"""
Hand-checked tests for the frequency module (M3).
Masks are checked against their formulas; the Gaussian low-pass is compared
with the spatial cv2.GaussianBlur.
"""
import numpy as np
import cv2
import pytest
import sys
sys.path.insert(0, "src")
from frequency import (butterworth_filter_numpy, ideal_filter,
                       gaussian_filter_freq, apply_frequency_filter,
                       compute_spectrum, inverse_dft)


def test_butterworth_center_is_one_low_and_zero_high():
    low = butterworth_filter_numpy((65, 65), 10, 2, "low")
    high = butterworth_filter_numpy((65, 65), 10, 2, "high")
    assert low[32, 32] == pytest.approx(1.0)
    assert high[32, 32] == pytest.approx(0.0)


def test_butterworth_is_half_at_cutoff():
    # (32, 42) is exactly D = 10 from the center (32, 32)
    m = butterworth_filter_numpy((65, 65), 10, 2, "low")
    assert m[32, 42] == pytest.approx(0.5)


def test_butterworth_hand_value():
    # D = 20, D0 = 10, n = 2 -> 1 / (1 + 2^4) = 1/17
    m = butterworth_filter_numpy((65, 65), 10, 2, "low")
    assert m[32, 52] == pytest.approx(1 / 17)


def test_low_plus_high_is_one():
    for fn in (lambda t: butterworth_filter_numpy((64, 80), 15, 3, t),
               lambda t: gaussian_filter_freq((64, 80), 15, t),
               lambda t: ideal_filter((64, 80), 15, t)):
        assert np.allclose(fn("low") + fn("high"), 1.0)


def test_higher_order_is_sharper():
    # Past the cutoff, a higher order attenuates more
    soft = butterworth_filter_numpy((65, 65), 10, 1, "low")[32, 47]
    sharp = butterworth_filter_numpy((65, 65), 10, 8, "low")[32, 47]
    assert sharp < soft


def test_ideal_filter_is_binary():
    m = ideal_filter((64, 64), 12, "low")
    assert set(np.unique(m)) <= {0.0, 1.0}
    assert m[32, 32] == 1.0 and m[0, 0] == 0.0


def test_gaussian_mask_value():
    m = gaussian_filter_freq((65, 65), 10, "low")
    assert m[32, 32] == pytest.approx(1.0)
    assert m[32, 42] == pytest.approx(np.exp(-0.5))   # D = D0


@pytest.mark.parametrize("bad", [0, -5])
def test_invalid_cutoff_raises(bad):
    with pytest.raises(ValueError):
        butterworth_filter_numpy((32, 32), bad, 2)


def test_invalid_filter_type_raises():
    with pytest.raises(ValueError):
        gaussian_filter_freq((32, 32), 10, "band")


def test_all_pass_returns_same_image():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    out = apply_frequency_filter(img, np.ones((64, 64)))
    assert np.array_equal(out, img)


def test_lowpass_keeps_constant_image():
    img = np.full((64, 64), 120, np.uint8)
    out = apply_frequency_filter(img, butterworth_filter_numpy((64, 64), 10, 2))
    assert np.array_equal(out, img)


def test_output_dtype_and_shape():
    img = np.zeros((50, 70), np.uint8)
    out = apply_frequency_filter(img, gaussian_filter_freq((50, 70), 10))
    assert out.dtype == np.uint8 and out.shape == img.shape


def test_dft_roundtrip():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (32, 48), dtype=np.uint8)
    _, fshift = compute_spectrum(img)
    assert np.array_equal(inverse_dft(fshift), img)


def test_gaussian_lowpass_matches_spatial_blur():
    # Gaussian H = exp(-D^2/(2 D0^2)) <-> spatial sigma = N / (2 pi D0)
    N, D0 = 128, 12
    rng = np.random.default_rng(2)
    img = cv2.GaussianBlur(rng.integers(0, 256, (N, N), dtype=np.uint8), (0, 0), 3)
    freq = apply_frequency_filter(img, gaussian_filter_freq((N, N), D0))
    spat = cv2.GaussianBlur(img, (0, 0), N / (2 * np.pi * D0))
    inner = (slice(20, -20), slice(20, -20))
    diff = np.abs(freq[inner].astype(int) - spat[inner].astype(int))
    assert diff.mean() < 1.0


def test_ideal_rings_more_than_butterworth():
    edge = np.zeros((128, 128))
    edge[:, 64:] = 255.0

    def overshoot(mask):
        F = np.fft.fftshift(np.fft.fft2(edge))
        out = np.fft.ifft2(np.fft.ifftshift(F * mask)).real
        return max(out.max() - 255.0, -out.min(), 0.0)

    assert overshoot(ideal_filter(edge.shape, 20)) > \
        overshoot(butterworth_filter_numpy(edge.shape, 20, 2))
