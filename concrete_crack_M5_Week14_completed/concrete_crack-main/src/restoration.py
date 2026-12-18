"""
Noise models and restoration filters.
Owner: M3 (Restoration + Frequency Engineer)

NumPy implementations required:
  1. Median filter
  2. Alpha-trimmed mean filter

Border handling: all filters use REPLICATE (edge) padding, so the NumPy
versions and the OpenCV versions give identical results at the borders.
"""
import numpy as np
import cv2


def _windows(img, ksize):
    """Stack every k x k neighbourhood of img along axis 0.

    Returns array of shape (ksize*ksize, H, W): windows[:, y, x] holds the
    ksize*ksize pixel values around (y, x). Padding = edge (replicate).
    """
    if ksize % 2 == 0 or ksize < 1:
        raise ValueError("ksize must be a positive odd number")
    pad = ksize // 2
    padded = np.pad(img, pad, mode="edge")
    h, w = img.shape
    return np.stack([padded[i:i + h, j:j + w]
                     for i in range(ksize) for j in range(ksize)])


def median_filter_numpy(img, ksize=3):
    """Median filter using NumPy only.

    Hand-worked example: sort 9 values, pick middle.
    Must match cv2.medianBlur output.
    """
    windows = _windows(img, ksize)
    return np.sort(windows, axis=0)[(ksize * ksize) // 2]


def alpha_trimmed_numpy(img, ksize=3, d=2):
    """Alpha-trimmed mean filter using NumPy only.

    For each k x k window: sort the k*k values, drop the d/2 lowest and the
    d/2 highest, and average the remaining k*k - d values.
      d = 0        -> arithmetic mean filter
      d = k*k - 1  -> median filter
    Good for mixed noise (salt & pepper + Gaussian).
    """
    n = ksize * ksize
    if d < 0 or d % 2 != 0 or d >= n:
        raise ValueError(f"d must be even and in [0, {n - 1}]")
    windows = np.sort(_windows(img, ksize).astype(np.float64), axis=0)
    half = d // 2
    kept = windows[half:n - half]
    out = kept.mean(axis=0)
    return np.clip(np.round(out), 0, 255).astype(img.dtype)


def mean_filter(img, ksize=3):
    """Arithmetic mean filter (box blur). Removes Gaussian noise but
    also blurs thin cracks."""
    return cv2.blur(img, (ksize, ksize), borderType=cv2.BORDER_REPLICATE)


def max_filter(img, ksize=3):
    """Max filter: each pixel = brightest value in its window.
    Removes pepper (dark) noise, but can erase thin dark cracks."""
    kernel = np.ones((ksize, ksize), np.uint8)
    return cv2.dilate(img, kernel, borderType=cv2.BORDER_REPLICATE)


def min_filter(img, ksize=3):
    """Min filter: each pixel = darkest value in its window.
    Removes salt (bright) noise and thickens dark cracks."""
    kernel = np.ones((ksize, ksize), np.uint8)
    return cv2.erode(img, kernel, borderType=cv2.BORDER_REPLICATE)


def midpoint_filter(img, ksize=3):
    """Midpoint filter: (max + min) / 2 of each window.
    Works best on Gaussian / uniform noise."""
    mx = max_filter(img, ksize).astype(np.float64)
    mn = min_filter(img, ksize).astype(np.float64)
    out = (mx + mn) / 2.0
    return np.clip(np.round(out), 0, 255).astype(img.dtype)


if __name__ == "__main__":
    # --- Hand-worked example on a 3x3 patch ---
    patch = np.array([[10, 200, 30],
                      [40, 50, 60],
                      [70, 80, 255]], dtype=np.uint8)
    vals = np.sort(patch.ravel())
    print("sorted values:", vals)                  # [10 30 40 50 60 70 80 200 255]
    print("median (center):", median_filter_numpy(patch, 3)[1, 1])   # 60
    print("alpha-trimmed d=2:", alpha_trimmed_numpy(patch, 3, 2)[1, 1])
    # drop 10 and 255 -> mean(30,40,50,60,70,80,200) = 75.71 -> 76

    # --- Compare NumPy vs OpenCV on a random image ---
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (120, 160), dtype=np.uint8)
    for k in (3, 5):
        ours = median_filter_numpy(img, k)
        ref = cv2.medianBlur(img, k)
        print(f"median k={k}: equal={np.array_equal(ours, ref)}, "
              f"max diff={np.abs(ours.astype(int) - ref).max()}")
        # alpha-trimmed with d=0 must equal the mean filter
        at0 = alpha_trimmed_numpy(img, k, 0).astype(int)
        mf = mean_filter(img, k).astype(int)
        print(f"alpha d=0 vs mean k={k}: max diff={np.abs(at0 - mf).max()}")
        # alpha-trimmed with d=k*k-1 must equal the median
        atm = alpha_trimmed_numpy(img, k, k * k - 1)
        print(f"alpha d=k*k-1 vs median k={k}: "
              f"equal={np.array_equal(atm, ref)}")