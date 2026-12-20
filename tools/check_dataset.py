"""Verify every manifest pair and identify truncated images without modifying dataset."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

from PIL import Image, ImageFile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_split

def inspect(path):
    """Pillow strict decode, including JPEG end-of-image verification."""
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    with Image.open(path) as im:
        size = im.size
        im.verify()
    with Image.open(path) as im:
        im.load()
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        with path.open("rb") as f:
            f.seek(-2, 2)
            if f.read() != b"\xff\xd9":
                raise ValueError("Missing JPEG end marker (or unexpected trailing bytes)")
    return size

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/dataset_audit.json")
    args = parser.parse_args()
    split = load_split()
    issues = []
    checked = 0
    for subset, pairs in split.items():
        for image, mask in pairs:
            sizes = []
            for name in (image, mask):
                try:
                    sizes.append(inspect(ROOT / name))
                except Exception as exc:
                    sizes.append(None)
                    issues.append({"split": subset, "file": name, "issue": str(exc)})
                    print(subset, name, str(exc), flush=True)
                checked += 1
            if None not in sizes and sizes[0] != sizes[1]:
                issues.append({"split": subset, "file": image, "issue": "Native size mismatch"})
    result = dict(utc=datetime.now(timezone.utc).isoformat(), pairs=sum(map(len, split.values())),
                  files_checked=checked, issues=issues, passed=not issues)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Checked {checked} files; {len(issues)} issues. Evidence: {args.out}")
    if issues:
        print("Do not silently skip, repair, or replace test images.")
        print("Recover identical originals and discuss any changed data with your TA.")
        raise SystemExit(1)

if __name__ == "__main__":
    main()
