"""Segmentation module (M4).

Convention used everywhere in this file:
  * input  : uint8 grayscale image, shape (H, W), values 0..255
  * output : uint8 binary mask, values {0, 255}, crack = 255
  * cracks are DARK on a bright background, so every threshold is *inverse*.
  * border handling = reflect (same as OpenCV's default BORDER_REFLECT_101).
"""
import numpy as np
import cv2


# ---------------------------------------------------------------- Sobel (NumPy)
def sobel_gradients(gray):
    """Return (gx, gy) using a hand-written 3x3 Sobel (correlation, like cv2.Sobel)."""
    g = gray.astype(np.float64)
    p = np.pad(g, 1, mode="reflect")
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = kx.T
    H, W = g.shape
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    for i in range(3):
        for j in range(3):
            patch = p[i:i + H, j:j + W]
            gx += kx[i, j] * patch
            gy += ky[i, j] * patch
    return gx, gy


def sobel_magnitude(gray):
    gx, gy = sobel_gradients(gray)
    return np.sqrt(gx ** 2 + gy ** 2)


def sobel_segment(gray):
    """Sobel magnitude -> scale to uint8 -> Otsu (edges = 255)."""
    mag = sobel_magnitude(gray)
    mag8 = np.clip(mag / max(mag.max(), 1e-9) * 255, 0, 255).astype(np.uint8)
    t = otsu_threshold(mag8)
    return (mag8 > t).astype(np.uint8) * 255


# ---------------------------------------------------------------- Otsu (NumPy)
def otsu_threshold(gray):
    """Threshold t maximising between-class variance. Classes: <=t and >t."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    w0 = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    w1 = 1.0 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * w0 - mu) ** 2 / (w0 * w1)
    sigma_b = np.where((w0 > 1e-12) & (w1 > 1e-12), sigma_b, 0.0)
    return int(np.argmax(sigma_b))


# ---------------------------------------------------------------- Thresholding
def global_threshold(gray, t=127):
    """Fixed threshold, inverse (dark = crack)."""
    return (gray <= t).astype(np.uint8) * 255


def otsu_segment(gray):
    """Global Otsu, inverse (dark = crack)."""
    return (gray <= otsu_threshold(gray)).astype(np.uint8) * 255


def adaptive_segment(gray, block=51, C=10, method="gaussian"):
    """Local threshold: pixel = crack if it is C levels darker than its neighbourhood."""
    m = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
    if block < 3 or block % 2 == 0:
        raise ValueError("block must be odd and >= 3")
    return cv2.adaptiveThreshold(gray, 255, m, cv2.THRESH_BINARY_INV, block, C)


def threshold_on_response(resp, percentile=95):
    """Threshold a response map (e.g. black-hat output, where cracks are BRIGHT)
    with Otsu. A threshold of zero is valid for sparse responses."""
    r8 = np.clip(resp, 0, 255).astype(np.uint8)
    t = otsu_threshold(r8)
    if r8.min() == r8.max():
        return np.zeros_like(r8)
    return (r8 > t).astype(np.uint8) * 255


# ---------------------------------------------------------------- LoG
def log_response(gray, sigma=2.0):
    """Laplacian of Gaussian. Dark thin lines give a strong POSITIVE response."""
    k = int(6 * sigma) | 1
    blur = cv2.GaussianBlur(gray, (k, k), sigma)
    return cv2.Laplacian(blur.astype(np.float64), cv2.CV_64F, ksize=3)


def log_segment(gray, sigma=2.0):
    """Keep positive LoG response (dark ridges), Otsu on the rescaled response."""
    resp = np.clip(log_response(gray, sigma), 0, None)
    r8 = np.clip(resp / max(resp.max(), 1e-9) * 255, 0, 255).astype(np.uint8)
    t = otsu_threshold(r8)
    return (r8 > t).astype(np.uint8) * 255


# ---------------------------------------------------------------- Dispatcher
def segment(gray, method="adaptive", **kw):
    """Single entry point used by pipeline.py."""
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError("segment() expects a 2-D uint8 grayscale image")
    if method == "global":
        return global_threshold(gray, **kw)
    if method == "otsu":
        return otsu_segment(gray)
    if method == "adaptive":
        return adaptive_segment(gray, **kw)
    if method in {"roberts", "prewitt", "laplacian", "line"}:
        return edge_segment(gray, method)
    if method == "sobel":
        return sobel_segment(gray)
    if method == "log":
        return log_segment(gray, **kw)
    raise ValueError(f"unknown method: {method}")


def edge_segment(gray, method):
    """Threshold classical edge/line responses using bright-response Otsu."""
    g = gray.astype(np.float64)
    if method == "roberts":
        kx = np.array([[1, 0], [0, -1]], np.float64)
        ky = np.array([[0, 1], [-1, 0]], np.float64)
    elif method == "prewitt":
        kx = np.array([[-1, 0, 1]] * 3, np.float64)
        ky = kx.T
    elif method == "laplacian":
        response = np.abs(cv2.Laplacian(g, cv2.CV_64F, ksize=1))
    elif method == "line":
        # Center stripe has negative weights: positive responses on dark ridges.
        k = np.array([[1, 1, 1], [-2, -2, -2], [1, 1, 1]], np.float64)
        diag = np.ones((3, 3)) - 3 * np.eye(3)
        response = np.maximum.reduce([cv2.filter2D(g, -1, x)
                                      for x in (k, k.T, diag, np.fliplr(diag))])
        response = np.maximum(response, 0)
    else:
        raise ValueError(f"Unknown edge method: {method}")
    if method in {"roberts", "prewitt"}:
        response = np.hypot(cv2.filter2D(g, -1, kx), cv2.filter2D(g, -1, ky))
    scaled = np.rint(response * 255 / max(response.max(), 1e-9)).astype(np.uint8)
    return threshold_on_response(scaled)
