"""Lossless run-length coding of binary crack masks (bonus)."""

import struct
import numpy as np


def encode(mask):
    """Store rows/columns, starting bit and little-endian uint32 run lengths."""
    b = np.asarray(mask, dtype=bool)
    if b.ndim != 2 or not b.size or b.size >= 2**32:
        raise ValueError("Expected a nonempty 2-D mask with fewer than 2**32 pixels")
    flat = b.ravel()
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    lengths = np.diff(np.r_[0, changes, flat.size]).astype("<u4")
    return struct.pack("<IIB", *b.shape, int(flat[0])) + lengths.tobytes()


def decode(payload):
    """Decode and validate dimensions, initial bit and exact number of pixels."""
    if len(payload) < 13 or (len(payload) - 9) % 4:
        raise ValueError("Invalid RLE payload")
    height, width, first = struct.unpack("<IIB", payload[:9])
    lengths = np.frombuffer(payload[9:], dtype="<u4")
    if first > 1 or not height or not width or (lengths == 0).any():
        raise ValueError("Invalid RLE header or runs")
    if int(lengths.astype(np.uint64).sum()) != height * width:
        raise ValueError("RLE runs do not match declared dimensions")
    bits = (np.arange(len(lengths)) + first) % 2
    return (
        np.repeat(bits, lengths.astype(np.int64)).reshape(height, width).astype(np.uint8) * 255
    )
