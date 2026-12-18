"""
DFT, spectrum analysis, frequency-domain filters.
Owner: M3 (Restoration + Frequency Engineer)

NumPy implementations required:
  1. Butterworth low/high-pass filter

All masks are CENTERED (DC at index [rows//2, cols//2]) so they multiply
the output of np.fft.fftshift directly. D(u, v) is the distance from the
center in frequency-index units.
"""
import numpy as np
import cv2


def compute_spectrum(img):
    """Compute centered log-magnitude Fourier spectrum."""
    f = np.fft.fft2(img.astype(np.float64))
    fshift = np.fft.fftshift(f)
    spectrum = np.log(1 + np.abs(fshift))
    return spectrum, fshift


def inverse_dft(fshift):
    """Inverse DFT from shifted frequency domain."""
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    return np.clip(np.round(img_back.real), 0, 255).astype(np.uint8)


def _distance_grid(shape):
    """D[u, v] = distance from the spectrum center, same shape as the image."""
    rows, cols = shape
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U ** 2 + V ** 2)


def _check(D0, filter_type):
    if D0 <= 0:
        raise ValueError("D0 must be > 0")
    if filter_type not in ("low", "high"):
        raise ValueError("filter_type must be 'low' or 'high'")


def butterworth_filter_numpy(shape, D0, n, filter_type="low"):
    """Butterworth low/high-pass filter mask.

    Low-pass : H = 1 / (1 + (D / D0)^(2n))
    High-pass: H = 1 - H_low
    Larger n -> sharper cutoff (closer to ideal, more ringing).
    Smaller n -> smoother cutoff (less ringing).

    Args:
        shape: (rows, cols) of the image.
        D0: Cutoff frequency.
        n: Filter order.
        filter_type: 'low' or 'high'.

    Returns:
        Filter mask (float64 array).
    """
    _check(D0, filter_type)
    if n <= 0:
        raise ValueError("order must be positive")
    D = _distance_grid(shape)
    low = 1.0 / (1.0 + (D / D0) ** (2 * n))
    return low if filter_type == "low" else 1.0 - low


def ideal_filter(shape, D0, filter_type="low"):
    """Ideal filter: hard cut at D0 (strong ringing)."""
    _check(D0, filter_type)
    D = _distance_grid(shape)
    low = (D <= D0).astype(np.float64)
    return low if filter_type == "low" else 1.0 - low


def gaussian_filter_freq(shape, D0, filter_type="low"):
    """Gaussian filter: H = exp(-D^2 / (2 D0^2)). No ringing."""
    _check(D0, filter_type)
    D = _distance_grid(shape)
    low = np.exp(-(D ** 2) / (2.0 * D0 ** 2))
    return low if filter_type == "low" else 1.0 - low


def apply_frequency_filter(img, filter_mask):
    """Filter img in the frequency domain with a centered mask.

    Returns a uint8 image (real part, clipped to [0, 255]).
    """
    F = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    out = np.fft.ifft2(np.fft.ifftshift(F * filter_mask)).real
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    # --- Hand-worked check: mask values on a small grid ---
    m = butterworth_filter_numpy((5, 5), D0=1, n=1, filter_type="low")
    print("center:", m[2, 2], "(must be 1.0)")
    print("D=1 neighbour:", m[2, 3], "(must be 0.5 at D = D0)")

    # --- Identity: all-pass mask gives the same image back ---
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    same = apply_frequency_filter(img, np.ones((64, 64)))
    print("all-pass equals input:", np.array_equal(same, img))

    # --- Frequency low-pass vs spatial Gaussian blur (square image) ---
    # Gaussian H = exp(-D^2/(2 D0^2)) <-> spatial sigma = N / (2 pi D0)
    N, D0 = 128, 12
    smooth = cv2.GaussianBlur(
        rng.integers(0, 256, (N, N), dtype=np.uint8), (0, 0), 3)
    freq = apply_frequency_filter(smooth, gaussian_filter_freq((N, N), D0))
    sigma = N / (2 * np.pi * D0)
    spat = cv2.GaussianBlur(smooth, (0, 0), sigma)
    inner = (slice(20, -20), slice(20, -20))
    diff = np.abs(freq[inner].astype(int) - spat[inner].astype(int))
    print(f"freq vs spatial Gaussian (interior): mean diff={diff.mean():.2f}")

    # --- Ringing: ideal vs Butterworth vs Gaussian on a sharp edge ---
    edge = np.zeros((128, 128), np.uint8)
    edge[:, 64:] = 255
    for name, mask in (("ideal", ideal_filter(edge.shape, 20)),
                       ("butterworth n=2", butterworth_filter_numpy(edge.shape, 20, 2)),
                       ("gaussian", gaussian_filter_freq(edge.shape, 20))):
        out = apply_frequency_filter(edge, mask).astype(int)
        wiggle = int(np.abs(np.diff(out[64, 66:100])).max())
        print(f"{name:16s} max step in flat region = {wiggle}")
