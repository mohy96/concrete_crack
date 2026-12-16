"""
Hand-checked tests for the enhancement module (M2).

Pattern for each NumPy operation:
  1) hand-worked example on a tiny patch
  2) comparison with the OpenCV version (np.array_equal)
  3) same border handling in both versions

Run:  python tests/test_enhancement.py     (or: pytest tests/)
"""
import sys
import numpy as np
import cv2

sys.path.insert(0, "src")
import enhancement as E

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------
# Histogram equalization
# ---------------------------------------------------------------
def test_histeq_hand_example():
    # img = [[1,1,1],[2,2,3]]  -> N = 6
    # hist: level1=3, level2=2, level3=1
    # cdf : level1=3, level2=5, level3=6   (cdf_min = 3)
    # s = round((cdf - 3) / (6 - 3) * 255)
    #   level1 -> 0,  level2 -> 2/3*255 = 170,  level3 -> 255
    img = np.array([[1, 1, 1], [2, 2, 3]], dtype=np.uint8)
    expected = np.array([[0, 0, 0], [170, 170, 255]], dtype=np.uint8)
    assert np.array_equal(E.histogram_equalization_numpy(img), expected)
    print("test_histeq_hand_example PASSED")


def test_histeq_matches_opencv():
    for _ in range(100):
        h, w = RNG.integers(2, 80, 2)
        lo = int(RNG.integers(0, 200))
        hi = int(RNG.integers(lo + 1, 256))
        img = RNG.integers(lo, hi + 1, (h, w)).astype(np.uint8)
        assert np.array_equal(E.histogram_equalization_numpy(img),
                              cv2.equalizeHist(img))
    # low-contrast ramp (typical use case)
    ramp = np.tile(np.linspace(100, 140, 64), (32, 1)).astype(np.uint8)
    assert np.array_equal(E.histogram_equalization_numpy(ramp),
                          cv2.equalizeHist(ramp))
    print("test_histeq_matches_opencv PASSED (max abs diff = 0)")


def test_histeq_constant_image():
    img = np.full((5, 5), 90, dtype=np.uint8)
    assert np.array_equal(E.histogram_equalization_numpy(img), img)
    print("test_histeq_constant_image PASSED")


# ---------------------------------------------------------------
# Convolution
# ---------------------------------------------------------------
def test_conv_hand_example():
    patch = np.array([[1, 2, 3],
                      [4, 5, 6],
                      [7, 8, 9]], dtype=np.uint8)
    ones = np.ones((3, 3))
    out = E.convolve2d_numpy(patch, ones, border="zero")
    # centre: 1+2+...+9 = 45 (clipped to uint8 range is fine: 45)
    assert out[1, 1] == 45
    # top-left corner with zero padding: 1+2+4+5 = 12
    assert out[0, 0] == 12

    # correlation (not flipped): a kernel with a 1 on the RIGHT of the
    # centre returns the RIGHT neighbour -> centre pixel = 6
    right = np.array([[0, 0, 0],
                      [0, 0, 1],
                      [0, 0, 0]])
    assert E.convolve2d_numpy(patch, right)[1, 1] == 6
    print("test_conv_hand_example PASSED")


def test_conv_matches_opencv():
    borders = {"zero": cv2.BORDER_CONSTANT,
               "reflect": cv2.BORDER_REFLECT_101,
               "replicate": cv2.BORDER_REPLICATE}
    sobel_x = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float64)
    kernels = [np.ones((3, 3)) / 9.0, sobel_x, np.ones((5, 5)) / 25.0,
               np.ones((4, 4)) / 16.0, np.ones((3, 5)) / 15.0]
    g = cv2.getGaussianKernel(5, 1.0)
    kernels.append(g @ g.T)

    for name, flag in borders.items():
        for k in kernels:
            img = RNG.integers(0, 256, (37, 41)).astype(np.uint8)
            mine = E.convolve2d_numpy(img, k, border=name)
            ref = cv2.filter2D(img, -1, k, borderType=flag)
            assert np.array_equal(mine, ref), (name, k.shape)
    print("test_conv_matches_opencv PASSED "
          "(3 borders x 6 kernels, max abs diff = 0)")


def test_conv_output_size_and_float():
    img = RNG.random((20, 30))
    out = E.convolve2d_numpy(img, np.ones((3, 3)), border="reflect")
    assert out.shape == img.shape and out.dtype == np.float64
    print("test_conv_output_size_and_float PASSED")


# ---------------------------------------------------------------
# Point transforms
# ---------------------------------------------------------------
def test_negative():
    img = np.array([0, 100, 255], dtype=np.uint8).reshape(1, 3)
    assert np.array_equal(E.image_negative(img),
                          np.array([[255, 155, 0]], dtype=np.uint8))
    print("test_negative PASSED")


def test_log_transform():
    img = np.array([[0, 255]], dtype=np.uint8)
    out = E.log_transform(img)
    assert out[0, 0] == 0 and out[0, 1] == 255   # ends are fixed
    mid = E.log_transform(np.array([[10]], dtype=np.uint8))[0, 0]
    assert mid > 10                               # dark levels expanded
    print("test_log_transform PASSED")


def test_gamma_transform():
    img = np.array([[0, 64, 128, 255]], dtype=np.uint8)
    assert np.array_equal(E.gamma_transform(img, 1.0), img)  # identity
    # gamma=0.5: 255*sqrt(64/255)=127.75 -> 128 (brighter than input)
    assert E.gamma_transform(img, 0.5)[0, 1] == 128
    assert E.gamma_transform(img, 2.0)[0, 2] < 128           # darker
    print("test_gamma_transform PASSED")


def test_contrast_stretch():
    # [50, 100, 150] -> (r-50)/100*255 = 0, 127.5, 255 -> 0, 128, 255
    img = np.array([[50, 100, 150]], dtype=np.uint8)
    assert np.array_equal(E.contrast_stretch(img),
                          np.array([[0, 128, 255]], dtype=np.uint8))
    print("test_contrast_stretch PASSED")


# ---------------------------------------------------------------
# Smoothing / sharpening
# ---------------------------------------------------------------
def test_mean_equals_numpy_conv():
    img = RNG.integers(0, 256, (40, 50)).astype(np.uint8)
    k = np.ones((3, 3)) / 9.0
    assert np.array_equal(E.mean_filter(img, 3),
                          E.convolve2d_numpy(img, k, "reflect"))
    print("test_mean_equals_numpy_conv PASSED")


def test_gaussian_equals_numpy_conv():
    img = RNG.integers(0, 256, (40, 50)).astype(np.uint8)
    g = cv2.getGaussianKernel(5, 0)
    ref = E.convolve2d_numpy(img, g @ g.T, "reflect")
    assert np.abs(E.gaussian_filter(img, 5).astype(int)
                  - ref.astype(int)).max() <= 1
    print("test_gaussian_equals_numpy_conv PASSED (diff <= 1)")


def test_median_removes_salt_but_keeps_thin_line():
    img = np.full((21, 21), 200, dtype=np.uint8)
    img[:, 9:12] = 60          # dark line, 3 px wide (columns 9,10,11)
    noisy = img.copy()
    noisy[3, 3] = 255          # impulse noise
    noisy[15, 5] = 0
    out = E.median_filter(noisy, 3)
    assert out[3, 3] == 200 and out[15, 5] == 200        # noise gone
    # Line edge (column 9): its 3x3 window has 6 line pixels and
    # 3 background pixels -> median = 60 (edge kept).
    assert out[10, 9] == 60
    # The mean of the same window = (6*60 + 3*200)/9 = 106.7 -> edge blurred.
    mean = E.mean_filter(noisy, 3)
    assert mean[10, 9] > 100
    # Teaching point: a 1-px line is REMOVED by a 3x3 median
    # (only 3 of 9 pixels are dark, so the median is background),
    # so the median kernel must be smaller than the crack width.
    thin = np.full((21, 21), 200, dtype=np.uint8)
    thin[:, 10] = 60
    assert E.median_filter(thin, 3)[10, 10] == 200
    print("test_median_removes_salt_but_keeps_thin_line PASSED")


def test_sharpen():
    flat = np.full((10, 10), 120, dtype=np.uint8)
    assert np.array_equal(E.laplacian_sharpen(flat), flat)
    assert np.array_equal(E.gradient_sharpen(flat), flat)

    step = np.full((10, 10), 100, dtype=np.uint8)
    step[:, 5:] = 150
    lap = E.laplacian_sharpen(step)
    # undershoot / overshoot next to the edge -> larger local contrast
    assert lap[5, 4] < 100 and lap[5, 5] > 150
    print("test_sharpen PASSED")


# ---------------------------------------------------------------
# CLAHE and black-hat (crack-specific)
# ---------------------------------------------------------------
def test_clahe_shape_dtype_contrast():
    img = np.tile(np.linspace(100, 140, 128), (128, 1)).astype(np.uint8)
    out = E.clahe(img, 2.0, 8)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out.std() > img.std()          # contrast increased
    print("test_clahe_shape_dtype_contrast PASSED")


def test_black_hat_finds_dark_line_and_removes_gradient():
    # background: smooth lighting gradient 120 -> 220
    bg = np.tile(np.linspace(120, 220, 200), (100, 1))
    img = bg.copy()
    img[:, 98:101] -= 80                  # 3-px dark "crack"
    img = img.astype(np.uint8)

    bh = E.black_hat(img, 15)
    line = bh[:, 98:101].mean()
    away = np.delete(bh, range(90, 110), axis=1)
    assert line > 50                      # crack strongly highlighted
    assert away.max() <= 5                # gradient removed
    assert line > 20 * away.mean()
    print("test_black_hat_finds_dark_line_and_removes_gradient PASSED "
          "(line=%.1f, background mean=%.2f)" % (line, away.mean()))


def test_inputs_not_modified():
    img = RNG.integers(0, 256, (16, 16)).astype(np.uint8)
    keep = img.copy()
    for f in (E.image_negative, E.log_transform, E.contrast_stretch,
              E.histogram_equalization_numpy, E.clahe, E.black_hat,
              E.top_hat, E.mean_filter, E.gaussian_filter,
              E.median_filter, E.laplacian_sharpen, E.gradient_sharpen):
        f(img)
    assert np.array_equal(img, keep)
    print("test_inputs_not_modified PASSED")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nAll enhancement tests PASSED")
