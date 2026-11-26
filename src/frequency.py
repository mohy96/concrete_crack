"""
DFT, spectrum analysis, frequency-domain filters.
Owner: M3 (Restoration + Frequency Engineer)

NumPy implementations required:
  1. Butterworth low/high-pass filter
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
    return np.abs(img_back).astype(np.uint8)


# TODO: Implement Butterworth filter in NumPy
def butterworth_filter_numpy(shape, D0, n, filter_type="low"):
    """Butterworth low/high-pass filter mask.

    Args:
        shape: (rows, cols) of the image.
        D0: Cutoff frequency.
        n: Filter order.
        filter_type: 'low' or 'high'.

    Returns:
        Filter mask (float64 array).
    """
    pass


# TODO: Add these functions:
# - ideal_filter(shape, D0, filter_type)
# - gaussian_filter_freq(shape, D0, filter_type)
# - apply_frequency_filter(img, filter_mask)
