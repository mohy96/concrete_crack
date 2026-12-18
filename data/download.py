"""Download official RAR or prepare an existing local archive/dataset without fake data."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen, Request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, IMAGE_EXTENSIONS, load_split, resolve_pairs

PAGE = "https://data.mendeley.com/datasets/jwsn7tfbrp/1"
URL = (
    "https://data.mendeley.com/public-files/datasets/jwsn7tfbrp/files/"
    "88e685a6-e3c5-423d-845f-89e35a457867/file_downloaded"
)
SHA256 = "1b8458ab6f84dc5086e9af8579e2cabccd3d209df97b46622096a4c105d5a6b2"


def extract(archive, destination):
    """Read regular archive members only; reject absolute/traversal paths."""

    def target(name):
        path = (destination / name.replace("\\", "/")).resolve()
        if not path.is_relative_to(destination.resolve()):
            raise ValueError(f"Unsafe archive member: {name}")
        return path

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if member.is_dir():
                    continue
                path = target(member.filename)
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    else:
        import libarchive

        with libarchive.file_reader(str(archive)) as entries:
            for entry in entries:
                if not entry.isfile:
                    continue
                path = target(entry.pathname)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as f:
                    for block in entry.get_blocks():
                        f.write(block)


def prepare(source, image_dir=None, mask_dir=None):
    """Copy named source pairs into manifest paths; retain original split unchanged."""
    required = [pair for entries in load_split().values() for pair in entries]
    groups = defaultdict(dict)
    for p in source.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            key = p.stem.casefold()
            if key in groups[p.parent]:
                raise ValueError(f"Duplicate image stem in {p.parent}: {p.stem}")
            groups[p.parent][key] = p
    stems = {Path(i).stem.casefold() for i, _ in required}
    candidates = [p for p, files in groups.items() if stems <= files.keys()]

    def choose(explicit, hints, forbidden=()):
        if explicit:
            p = Path(explicit).resolve()
            if p not in candidates:
                raise ValueError(f"Folder does not contain every manifest stem: {p}")
            return p
        ranked = [
            p
            for p in candidates
            if any(word in p.name.casefold() for word in hints)
            and not any(word in p.name.casefold() for word in forbidden)
        ]
        if len(ranked) != 1:
            raise ValueError(
                "Cannot identify folders unambiguously. Provide --images and "
                f"--masks. Matching folders: {candidates}"
            )
        return ranked[0]

    images = choose(
        image_dir,
        ("image", "original", "rgb", "photo", "crack"),
        ("mask", "bw", "alpha", "gt", "label", "ground"),
    )
    masks = choose(mask_dir, ("mask", "bw", "alpha", "ground", "label", "gt"))
    if images == masks:
        raise ValueError("Image and mask folders are identical")
    for i, m in required:
        stem = Path(i).stem.casefold()
        for source_file, relative in ((groups[images][stem], i), (groups[masks][stem], m)):
            destination = ROOT / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source_file.resolve() != destination.resolve():
                shutil.copy2(source_file, destination)
    print(
        f"Prepared {len(required)} fixed pairs. Other archive images were not added to split."
    )


def main():
    """Download, extract, or verify an already installed dataset."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, help="Existing ZIP or RAR")
    p.add_argument("--source", type=Path, help="Existing extracted directory")
    p.add_argument("--images", type=Path, help="Explicit image directory (with --source)")
    p.add_argument("--masks", type=Path, help="Explicit mask directory (with --source)")
    args = p.parse_args()
    try:
        if args.source:
            prepare(args.source.resolve(), args.images, args.masks)
        elif args.archive:
            with tempfile.TemporaryDirectory() as tmp:
                extract(args.archive, Path(tmp))
                prepare(Path(tmp))
        else:
            try:
                for split in ("dev", "test"):
                    resolve_pairs(split)
                print("Existing fixed dataset is present.")
                return
            except FileNotFoundError:
                pass
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "dataset.rar"
                with (
                    urlopen(
                        Request(URL, headers={"User-Agent": "CSE281/1.0"}), timeout=120
                    ) as src,
                    archive.open("wb") as dst,
                ):
                    shutil.copyfileobj(src, dst)
                with archive.open("rb") as f:
                    digest = sha256()
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != SHA256:
                    raise ValueError("Official archive checksum mismatch")
                extracted = Path(tmp) / "extracted"
                extract(archive, extracted)
                prepare(extracted)
        for split in ("dev", "test"):
            print(f"{split}: {len(resolve_pairs(split))} files paired")
    except Exception as exc:
        p.exit(
            1,
            f"Dataset preparation failed: {exc}\nOfficial source: {PAGE}\n"
            "Use --archive or --source with your local copy. No results were generated.\n",
        )


if __name__ == "__main__":
    main()
