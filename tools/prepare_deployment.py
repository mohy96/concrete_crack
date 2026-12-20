"""Create clean, data-free deployment and Colab source bundles from the frozen project."""
import argparse
import shutil
import sys
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import final_config, verify_frozen_marker

SPACE_README = """---
title: Concrete Crack Segmentation
emoji: 🧱
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
python_version: "3.11"
app_file: app.py
pinned: false
---
# CSE281 Concrete Crack Segmentation
Classical image processing: upload a concrete image to display intermediate stages,
binary crack mask, overlay, cracked pixel fraction, connected components, and timings.

No machine learning is used. Educational screening only, not a structural safety assessment.
Avoid uploading personal or sensitive images; the hosting platform may cache uploads.
The Space uses the frozen configuration from the course project.
"""

def files_for_code():
    """Allowlist Python source, configs and no raw data or user credentials."""
    yield from (ROOT / "src").glob("*.py")
    yield from (ROOT / "configs").glob("*.yaml")
    yield ROOT / "app/demo.py"

def build(out):
    """Create the two deployment bundles while retaining exact frozen config bytes."""
    final_config(require_frozen=True)
    verify_frozen_marker(ROOT / "configs/final.yaml", ROOT / "experiments/.test_opened")
    out.mkdir(parents=True, exist_ok=True)
    space = out / "public_demo"
    if space.exists():
        raise FileExistsError(f"Choose a fresh output directory; already exists: {space}")
    space.mkdir()
    for source in files_for_code():
        dest = space / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    (space / "README.md").write_text(SPACE_README, encoding="utf-8")
    demo = (ROOT / "app/demo.py").read_text(encoding="utf-8")
    demo = demo.replace('"..", "src"', '"src"')
    demo = demo.replace("build_demo().launch()", "build_demo().launch(server_name='0.0.0.0')")
    (space / "app.py").write_text(demo, encoding="utf-8")
    # Only packages needed at inference; headless OpenCV avoids system libGL dependency.
    (space / "requirements.txt").write_text(
        "numpy==1.26.4\nopencv-python-headless==4.9.0.80\n"
        "scipy==1.12.0\nscikit-image==0.22.0\nPyYAML==6.0.3\ngradio==5.50.0\n"
        "socksio==1.0.0\n", encoding="utf-8",
    )
    code_zip = out / "colab_source.zip"
    targets = list(files_for_code()) + list((ROOT / "tests").glob("*.py"))
    targets += [ROOT / x for x in (
        "configs/splits.json", "requirements.txt", "tools/benchmark_colab.py",
        "tools/check_dataset.py", "experiments/.test_opened", "experiments/test_summary.csv",
        "experiments/test_per_image.csv", "data/download.py",
    )]
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for source in targets:
            z.write(source, source.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(out / "public_demo.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for source in space.rglob("*"):
            if source.is_file():
                z.write(source, source.relative_to(space).as_posix())
    print(f"Space files: {space}\nColab source: {code_zip}")
    print("No dataset images or credentials are included.")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs/final_delivery")
    a = p.parse_args()
    build(a.out)
