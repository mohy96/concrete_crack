# Dataset installation

Official source: https://data.mendeley.com/datasets/jwsn7tfbrp/1
DOI: 10.17632/jwsn7tfbrp.1 (CC BY 4.0; Çağlar Fırat Özgenel, 2019).

The original source advertises 458 pairs. Our frozen inherited manifest has
446 paired filenames (312 dev / 134 test). The 12-pair difference is unexplained;
do not change membership after tuning.

`python data/download.py` checks an existing data installation first. If missing,
it attempts the official RAR download and verifies the published SHA-256.

If the server blocks automated downloads, use your existing extracted dataset:
`python data/download.py --source "path/to/folder" --images "path/to/originals" --masks "path/to/BW"`
or `python data/download.py --archive "path/to/archive.zip"`. Folder matching
is conservative: every manifest stem must have a corresponding image and mask.

Expected layout: data/raw/images/ and data/raw/masks/. Keep data out of Git.
All evaluation fails on missing files or mismatched dimensions instead of
silently scoring only available pairs. Review sample masks for white-crack polarity.
