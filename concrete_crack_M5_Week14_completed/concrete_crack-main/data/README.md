# Dataset

## Concrete Crack Segmentation
- **Source:** [Mendeley Data — Concrete Crack Segmentation Dataset](https://data.mendeley.com/datasets/jwsn7tfbrp/1)
- **Contributor:** Çağlar Fırat Özgenel
- **Version / DOI:** Version 1 · `10.17632/jwsn7tfbrp.1`
- **License:** CC BY 4.0
- **Published dataset description:** 458 high-resolution concrete images with binary alpha maps (ground-truth crack masks).

## Download

From the repository root:

```bash
python data/download.py
```

The downloader uses the public Mendeley Data archive endpoint, validates the ZIP, and copies the image and mask folders to:

```text
data/raw/images/
data/raw/masks/
```

If the API is temporarily unavailable, download the archive manually from the official Mendeley page above, then place original images and their matching binary masks in those folders. Do not rename files independently: image and mask filenames must match.

## Integrity checks

Before evaluation, confirm that every entry in `configs/splits.json` has both an image and its matching mask. The split file is the authoritative fixed Dev/Test manifest for this repository; do not regenerate it or inspect Test results while tuning the pipeline.
