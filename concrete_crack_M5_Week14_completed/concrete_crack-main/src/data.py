"""
Data loading, splitting, and controlled degradation.
Owner: M1 (Tech Lead + Data/Baseline)
"""
import cv2
import numpy as np
import os
import json


def load_image(path, mode="gray", size=None):
    """Load one image consistently.

    Args:
        path: Path to image file.
        mode: 'gray' for grayscale, 'rgb' for color.
        size: Optional (width, height) tuple for resizing.

    Returns:
        uint8 numpy array in [0, 255].
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if mode == "gray":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if size is not None:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img.astype(np.uint8)


def load_mask(path, size=None):
    """Load a binary ground-truth mask.

    Returns:
        Binary uint8 array: 0 or 255.
    """
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    if size is not None:
        mask = cv2.resize(mask, size,
                          interpolation=cv2.INTER_NEAREST)
    # Ensure binary
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask


def split_dataset(image_dir, mask_dir, dev_ratio=0.7, seed=42):
    """Split images into dev and test sets.

    Args:
        image_dir: Directory containing images.
        mask_dir: Directory containing masks.
        dev_ratio: Fraction for development set.
        seed: Random seed for reproducibility.

    Returns:
        dict with 'dev' and 'test' lists of (image_path,
        mask_path) tuples.
    """
    images = sorted(os.listdir(image_dir))
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(images))
    split = int(len(images) * dev_ratio)

    dev_idx = indices[:split]
    test_idx = indices[split:]

    def make_pairs(idx_list):
        pairs = []
        for i in idx_list:
            img_name = images[i]
            img_path = os.path.join(image_dir, img_name)
            mask_path = os.path.join(mask_dir, img_name)
            pairs.append((img_path, mask_path))
        return pairs

    return {"dev": make_pairs(dev_idx),
            "test": make_pairs(test_idx)}


def save_split(split_dict, path="configs/splits.json"):
    """Save split to JSON for reproducibility."""
    with open(path, "w") as f:
        json.dump(split_dict, f, indent=2)


def load_split(path="configs/splits.json"):
    """Load a saved split."""
    with open(path, "r") as f:
        return json.load(f)


def add_gaussian_noise(img, sigma=25, seed=0):
    """Add Gaussian noise with known sigma and seed."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, img.shape)
    noisy = img.astype(np.float64) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount=0.05, seed=0):
    """Add salt-and-pepper noise with known amount and seed."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    mask = rng.random(img.shape[:2])
    out[mask < amount / 2] = 0
    out[mask > 1 - amount / 2] = 255
    return out
