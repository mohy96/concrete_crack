#!/usr/bin/env python3
"""Download and prepare the official Concrete Crack Segmentation dataset.

Dataset: Ozgenel (2019), Mendeley Data, DOI 10.17632/jwsn7tfbrp.1
License: CC BY 4.0

The public Mendeley Data API exposes a ZIP archive endpoint. If that endpoint
is temporarily unavailable, this script prints the official manual-download
URL and does not create fake/placeholder data.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urljoin

import requests

DATASET_ID = "jwsn7tfbrp"
VERSION = 1
DATASET_PAGE = f"https://data.mendeley.com/datasets/{DATASET_ID}/{VERSION}"
API_BASE = "https://api.data.mendeley.com"


def _request_archive(session: requests.Session, timeout: int) -> requests.Response:
    """Request the public archive through the documented Mendeley API."""
    headers = {
        "Accept": "application/json",
        "User-Agent": "CSE281-ConcreteCrackSegmentation/1.0",
    }
    # The documented endpoint redirects to the actual archive URL.
    url = f"{API_BASE}/datasets/{DATASET_ID}/zip/file_downloaded"
    response = session.get(
        url, params={"version": VERSION}, headers=headers,
        stream=True, allow_redirects=True, timeout=timeout,
    )
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "").lower()
    if "json" in content_type or "html" in content_type:
        preview = response.raw.read(500, decode_content=True).decode("utf-8", "replace")
        response.close()
        raise RuntimeError(
            "Mendeley returned a web/API response instead of a ZIP archive. "
            f"Response preview: {preview[:250]}"
        )
    return response


def _copy_image_files(extract_dir: Path, image_dir: Path, mask_dir: Path) -> tuple[int, int]:
    """Find image/mask folders in an extracted archive and copy files safely."""
    valid = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = [p for p in extract_dir.rglob("*") if p.is_file() and p.suffix.lower() in valid]
    if not files:
        raise RuntimeError("The downloaded archive contains no supported image files.")

    def folder_score(folder: Path, words: tuple[str, ...]) -> int:
        name = folder.name.lower().replace("_", "-").replace(" ", "-")
        return sum(word in name for word in words)

    dirs = {p.parent for p in files}
    image_dirs = sorted((d for d in dirs if folder_score(d, ("image", "original", "input"))),
                        key=lambda d: (folder_score(d, ("image", "original", "input")), len(str(d))),
                        reverse=True)
    mask_dirs = sorted((d for d in dirs if folder_score(d, ("mask", "ground", "alpha", "label"))),
                       key=lambda d: (folder_score(d, ("mask", "ground", "alpha", "label")), len(str(d))),
                       reverse=True)

    # Common archive layouts: images/ + masks/, or files named *_mask.
    if image_dirs and mask_dirs:
        image_files = [p for p in files if p.parent == image_dirs[0]]
        mask_files = [p for p in files if p.parent == mask_dirs[0]]
    else:
        mask_files = [p for p in files if any(token in p.stem.lower() for token in ("mask", "gt", "groundtruth", "alpha"))]
        mask_set = set(mask_files)
        image_files = [p for p in files if p not in mask_set]

    if not image_files or not mask_files:
        sample = "\n".join(str(p.relative_to(extract_dir)) for p in files[:30])
        raise RuntimeError(
            "Could not confidently identify separate image and mask folders. "
            "No files were moved. Inspect the archive layout below and adjust the mapping:\n" + sample
        )

    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    for p in image_files:
        shutil.copy2(p, image_dir / p.name)
    for p in mask_files:
        shutil.copy2(p, mask_dir / p.name)
    return len(image_files), len(mask_files)


def download(destination: Path, keep_archive: bool = False, timeout: int = 120) -> tuple[int, int]:
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="concrete_crack_") as tmp:
        archive = Path(tmp) / "dataset.zip"
        try:
            with requests.Session() as session:
                response = _request_archive(session, timeout)
                total = 0
                with archive.open("wb") as f:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
                response.close()
            if not zipfile.is_zipfile(archive):
                raise RuntimeError("Downloaded response is not a valid ZIP archive.")
            if keep_archive:
                shutil.copy2(archive, destination / "mendeley_concrete_crack_v1.zip")
            with zipfile.ZipFile(archive) as zf:
                bad = zf.testzip()
                if bad:
                    raise RuntimeError(f"ZIP integrity check failed at: {bad}")
                extracted = Path(tmp) / "extracted"
                zf.extractall(extracted)
            n_images, n_masks = _copy_image_files(
                extracted, destination / "images", destination / "masks"
            )
            return n_images, n_masks
        except requests.RequestException as exc:
            raise RuntimeError(
                "Could not download the dataset from Mendeley. Check internet access, "
                "then retry. Official page: " + DATASET_PAGE + f"\nDetails: {exc}"
            ) from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", default=str(Path(__file__).resolve().parent / "raw"),
                        help="Output directory (default: data/raw)")
    parser.add_argument("--keep-archive", action="store_true", help="Also keep the downloaded ZIP")
    parser.add_argument("--timeout", type=int, default=120, help="Network timeout in seconds")
    args = parser.parse_args()
    try:
        n_images, n_masks = download(Path(args.destination), args.keep_archive, args.timeout)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Manual download: " + DATASET_PAGE, file=sys.stderr)
        print("Extract the original images into data/raw/images/ and the matching BW masks into data/raw/masks/.", file=sys.stderr)
        return 1
    print(f"Downloaded successfully: {n_images} images and {n_masks} masks.")
    if n_images != n_masks:
        print("WARNING: image/mask counts differ. Check filename pairing before evaluation.")
    print(f"Dataset folder: {Path(args.destination).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
