"""
Spatial enhancement: point transforms, histogram processing,
smoothing, sharpening, and illumination correction.
Owner: M2 (Enhancement Engineer)

NumPy-from-scratch implementations (required):
  1. histogram_equalization_numpy  -> matches cv2.equalizeHist
  2. convolve2d_numpy              -> matches cv2.filter2D

Conventions
  * Images are 2-D uint8 arrays in [0, 255] (grayscale).
  * Every function returns a NEW array; the input is never modified.
  * Border handling (fixed, so NumPy and OpenCV versions agree):
      - convolve2d_numpy: border = "zero" | "reflect" | "replicate"
        ("reflect" == cv2.BORDER_REFLECT_101, OpenCV's default).
      - mean / gaussian / sharpen filters: BORDER_REFLECT_101.
      - median filter: OpenCV's medianBlur (replicates the border).
"""
import numpy as np
import cv2

L = 256  # number of gray levels


def _to_uint8(x):
    """Round to nearest (ties to even, same as OpenCV) and clip."""
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _check_gray(img):
    img = np.asarray(img)
    if img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError("expected a 2-D uint8 grayscale image")
    return img


# ---------------------------------------------------------------
# 1) Histogram equalization (NumPy only)
# ---------------------------------------------------------------
def histogram_equalization_numpy(img):
    """Histogram equalization using NumPy only.

    Steps:
      1. hist[r] = number of pixels with gray level r
      2. cdf[r]  = hist[0] + ... + hist[r]   (cumulative sum)
      3. map each level r to
            s = round( (cdf[r] - cdf_min) / (N - cdf_min) * (L-1) )
         where N = number of pixels and cdf_min = cdf at the
         first non-empty level.

    Why subtract cdf_min: the darkest level present maps to 0, so
    the whole range [0, 255] is used. This is the form OpenCV uses,
    so the result is identical to cv2.equalizeHist.

    Hand example: [[1,1,1],[2,2,3]] -> [[0,0,0],[170,170,255]]
    """
    img = _check_gray(img)

    # 1) histogram
    hist = np.bincount(img.ravel(), minlength=L)
    # 2) CDF
    cdf = np.cumsum(hist)

    total = img.size
    first = int(np.nonzero(hist)[0][0])      # darkest level present
    cdf_min = int(hist[first])
    if cdf_min == total:                      # constant image
        return img.copy()

    # 3) mapping table (float32 to match OpenCV's rounding exactly)
    scale = np.float32(L - 1) / np.float32(total - cdf_min)
    lut = _to_uint8((cdf - cdf_min).astype(np.float32) * scale)

    return lut[img]


# ---------------------------------------------------------------
# 2) General 2-D convolution / correlation (NumPy only)
# ---------------------------------------------------------------
_PAD_MODES = {"zero": "constant", "reflect": "reflect", "replicate": "edge"}


def convolve2d_numpy(img, kernel, border="zero"):
    """2-D filtering with an arbitrary kernel, NumPy only.

    Like cv2.filter2D this is CORRELATION: the kernel is NOT
    flipped, and its anchor is at the centre (kernel size // 2).
    For symmetric kernels (mean, Gaussian, Laplacian) correlation
    and convolution give the same result.

        out(y, x) = sum_{i,j} kernel[i, j] * img(y + i - ay, x + j - ax)

    Args:
        img: 2-D array. uint8 in -> uint8 out (rounded, clipped);
             float in -> float64 out.
        kernel: 2-D array (any size, odd or even).
        border: "zero" (pad 0), "reflect" (== cv2.BORDER_REFLECT_101)
                or "replicate" (== cv2.BORDER_REPLICATE).

    Output size = input size (same padding):
        (N - F + 2P) / S + 1 with S=1 and P = F//2 per side.
    """
    img = np.asarray(img)
    kernel = np.asarray(kernel, dtype=np.float64)
    if img.ndim != 2 or kernel.ndim != 2:
        raise ValueError("img and kernel must be 2-D")
    if border not in _PAD_MODES:
        raise ValueError("border must be one of %s" % list(_PAD_MODES))

    kh, kw = kernel.shape
    top, left = kh // 2, kw // 2
    bottom, right = kh - 1 - top, kw - 1 - left

    padded = np.pad(img.astype(np.float64),
                    ((top, bottom), (left, right)),
                    mode=_PAD_MODES[border])

    h, w = img.shape
    out = np.zeros((h, w), dtype=np.float64)
    # Sum of shifted copies: one pass per kernel element.
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i:i + h, j:j + w]

    if img.dtype == np.uint8:
        return _to_uint8(out)
    return out


# ---------------------------------------------------------------
# Point transforms
# ---------------------------------------------------------------
def image_negative(img):
    """s = 255 - r."""
    img = _check_gray(img)
    return 255 - img


def log_transform(img, c=None):
    """s = c * log(1 + r). Expands dark levels, compresses bright.

    Default c = 255 / log(256) so that 255 maps to 255.
    """
    img = _check_gray(img)
    if c is None:
        c = 255.0 / np.log(L)
    return _to_uint8(c * np.log1p(img.astype(np.float64)))


def gamma_transform(img, gamma, c=1.0):
    """s = 255 * c * (r / 255) ** gamma.

    gamma < 1 brightens dark regions, gamma > 1 darkens.
    """
    img = _check_gray(img)
    r = img.astype(np.float64) / 255.0
    return _to_uint8(255.0 * c * r ** gamma)


def contrast_stretch(img, r_min=None, r_max=None):
    """Linear stretch of [r_min, r_max] to [0, 255].

    Defaults to the image's own min and max. Values outside the
    range are clipped.
    """
    img = _check_gray(img)
    r = img.astype(np.float64)
    r_min = float(r.min()) if r_min is None else float(r_min)
    r_max = float(r.max()) if r_max is None else float(r_max)
    if r_max <= r_min:
        return img.copy()
    return _to_uint8((r - r_min) / (r_max - r_min) * 255.0)


# ---------------------------------------------------------------
# Local contrast and illumination correction (key for cracks)
# ---------------------------------------------------------------
def clahe(img, clip_limit=2.0, tile_size=8):
    """Contrast Limited Adaptive Histogram Equalization.

    Equalizes each tile separately (local contrast), with the
    histogram clipped at clip_limit to avoid amplifying noise.
    """
    img = _check_gray(img)
    c = cv2.createCLAHE(clipLimit=float(clip_limit),
                        tileGridSize=(int(tile_size), int(tile_size)))
    return c.apply(img)


def black_hat(img, se_size=15):
    """Black-hat = closing(img) - img.

    Highlights dark structures THINNER than the structuring element
    (cracks) and removes the slowly-varying illumination.
    Choose se_size a bit larger than the crack width.
    """
    img = _check_gray(img)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                   (int(se_size), int(se_size)))
    return cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, se)


def top_hat(img, se_size=15):
    """Top-hat = img - opening(img). Highlights thin BRIGHT details."""
    img = _check_gray(img)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                   (int(se_size), int(se_size)))
    return cv2.morphologyEx(img, cv2.MORPH_TOPHAT, se)


# ---------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------
def mean_filter(img, ksize=3):
    """Box (mean) filter. Blurs noise but also thin cracks."""
    img = _check_gray(img)
    return cv2.blur(img, (int(ksize), int(ksize)),
                    borderType=cv2.BORDER_REFLECT_101)


def gaussian_filter(img, ksize=5, sigma=0):
    """Gaussian smoothing (sigma=0 -> derived from ksize)."""
    img = _check_gray(img)
    return cv2.GaussianBlur(img, (int(ksize), int(ksize)), sigma,
                            borderType=cv2.BORDER_REFLECT_101)


def median_filter(img, ksize=3):
    """Median filter (ksize odd). Removes salt-and-pepper / speckle
    while keeping thin edges better than the mean filter."""
    img = _check_gray(img)
    if ksize % 2 == 0:
        raise ValueError("median ksize must be odd")
    return cv2.medianBlur(img, int(ksize))


# ---------------------------------------------------------------
# Sharpening
# ---------------------------------------------------------------
_LAPLACIAN = np.array([[0, 1, 0],
                       [1, -4, 1],
                       [0, 1, 0]], dtype=np.float32)


def laplacian_sharpen(img, c=1.0):
    """g = f - c * Laplacian(f)   (centre coefficient is negative)."""
    img = _check_gray(img)
    f = img.astype(np.float32)
    lap = cv2.filter2D(f, -1, _LAPLACIAN,
                       borderType=cv2.BORDER_REFLECT_101)
    return _to_uint8(f - c * lap)


def gradient_sharpen(img, alpha=1.0):
    """g = f + alpha * |grad f|, with |grad f| from the Sobel
    operator divided by 8 (so it is in 'gray levels per pixel')."""
    img = _check_gray(img)
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3,
                   borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3,
                   borderType=cv2.BORDER_REFLECT_101)
    mag = np.hypot(gx, gy) / 8.0
    return _to_uint8(f + alpha * mag)
