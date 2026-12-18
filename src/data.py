"""Consistent data loading, fixed splits, and controlled degradation (M1)."""

from pathlib import Path
import json

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLIT_PATH = ROOT / "configs/splits.json"
SIZE = (512, 512)  # width, height; used by all segmentation experiments
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def prepare_image(image, size=SIZE, mode="gray"):
    """Load a file or RGB/RGBA/grayscale uint8 array and resize consistently."""
    if mode not in {"gray", "rgb"}:
        raise ValueError("mode must be gray or rgb")
    if isinstance(image, (str, Path)):
        arr = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if arr is None:
            raise FileNotFoundError(f"Cannot read image: {image}")
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    else:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            raise ValueError("Input array must be uint8 in [0, 255]")
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        if mode == "gray":
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    elif arr.ndim == 2:
        if mode == "rgb":
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError("Expected a grayscale, RGB or RGBA image")
    if arr.size == 0:
        raise ValueError("Empty image")
    if size is not None and (arr.shape[1], arr.shape[0]) != tuple(size):
        arr = cv2.resize(arr, tuple(size), interpolation=cv2.INTER_AREA)
    return arr


def load_image(path, mode="gray", size=None):
    """Read image using the shared preprocessing implementation."""
    return prepare_image(path, size=size, mode=mode)


def load_mask(path, size=None):
    """Decode white-crack/black-background masks using nearest-neighbor resize."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    # Support masks encoded with either 0/1 or 0/255.
    mask = (mask > (0 if mask.max() == 1 else 127)).astype(np.uint8) * 255
    if size is not None:
        mask = cv2.resize(mask, tuple(size), interpolation=cv2.INTER_NEAREST)
    return mask


def load_pair(image_path, mask_path, size=SIZE):
    """Verify native image/mask alignment, then resize with appropriate interpolation."""
    gray = load_image(image_path)
    mask = load_mask(mask_path)
    if gray.shape != mask.shape:
        raise ValueError(f"Image/mask shape mismatch: {image_path}, {mask_path}")
    if size is not None:
        gray = prepare_image(gray, size)
        mask = cv2.resize(mask, tuple(size), interpolation=cv2.INTER_NEAREST)
    return gray, mask


def split_dataset(image_dir, mask_dir, dev_ratio=0.7, seed=42):
    """Pair files by case-insensitive stem and generate an independent fixed split."""

    def index(directory):
        result = {}
        for p in sorted(Path(directory).iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                key = p.stem.casefold()
                if key in result:
                    raise ValueError(f"Duplicate stem: {p}")
                result[key] = p
        return result

    images, masks = index(image_dir), index(mask_dir)
    if not images or images.keys() != masks.keys():
        raise ValueError("Image and mask stems must match exactly")
    if not 0 < dev_ratio < 1 or len(images) < 2:
        raise ValueError("Need at least two images and 0 < dev_ratio < 1")
    keys = sorted(images)
    order = np.random.default_rng(seed).permutation(len(keys))
    n = int(len(keys) * dev_ratio)
    if not 0 < n < len(keys):
        raise ValueError("Both splits must contain images")

    def pairs(indices):
        return [[str(images[keys[i]]), str(masks[keys[i]])] for i in indices]

    return {"dev": pairs(order[:n]), "test": pairs(order[n:])}


def save_split(split_dict, path=SPLIT_PATH):
    """Write split manifest."""
    Path(path).write_text(json.dumps(split_dict, indent=2) + "\n", encoding="utf-8")


def load_split(path=SPLIT_PATH):
    """Read and validate manifest; preserve existing membership across platforms."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(data) != {"dev", "test"} or not all(data.values()):
        raise ValueError("Split manifest must contain nonempty dev and test lists")
    seen = set()
    for name, entries in data.items():
        normalized = []
        for image, mask in entries:
            image, mask = image.replace("\\", "/"), mask.replace("\\", "/")
            key = Path(image).stem.casefold()
            if key != Path(mask).stem.casefold() or key in seen:
                raise ValueError(f"Duplicate or mispaired image in {name}: {image}")
            seen.add(key)
            normalized.append([image, mask])
        data[name] = normalized
    return data


def resolve_pairs(split="dev", path=SPLIT_PATH, root=ROOT):
    """Return every required pair or fail loudly; never silently skip missing data."""
    pairs = [(Path(root) / i, Path(root) / m) for i, m in load_split(path)[split]]
    missing = [str(p) for pair in pairs for p in pair if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} files missing; first: {missing[0]}. Run data/download.py."
        )
    return pairs


def add_gaussian_noise(img, sigma=25, seed=0):
    """Add reproducible Gaussian noise to a reference image."""
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0, sigma, img.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount=0.05, seed=0):
    """Replace a reproducible fraction of pixels by salt or pepper."""
    if not 0 <= amount <= 1:
        raise ValueError("amount must be in [0, 1]")
    rng = np.random.default_rng(seed)
    out = img.copy()
    mask = rng.random(img.shape[:2])
    out[mask < amount / 2] = 0
    out[mask >= 1 - amount / 2] = 255
    return out
