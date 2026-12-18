"""One-command local completion: use real data, then generate evidence and documents."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*args):
    """Fail immediately when any subprocess fails."""
    print("\n>>>", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", help="Local dataset ZIP/RAR")
    p.add_argument("--source", help="Local extracted dataset directory")
    p.add_argument("--images", help="Explicit image folder")
    p.add_argument("--masks", help="Explicit mask folder")
    p.add_argument("--author", default="Mohy", help="Actual person running experiments")
    p.add_argument("--dev-only", action="store_true", help="Stop before opening held-out test")
    p.add_argument(
        "--resume", action="store_true", help="Reuse already frozen dev configuration"
    )
    a = p.parse_args()
    run("-m", "pytest", "-q", "tests")
    data = []
    for key in ["archive", "source", "images", "masks"]:
        value = getattr(a, key)
        if value:
            data.extend(["--" + key, str(Path(value).resolve())])
    run("data/download.py", *data)
    if not a.resume:
        run("experiments/run_experiments.py", "--author", a.author)
        run("src/evaluate.py", "--split", "dev")
    if a.dev_only:
        print("Development evidence ready; review and freeze before test.")
    else:
        run("src/evaluate.py", "--split", "test")
        run("report/build_submission.py")
        print(
            "All evidence generated. Review 20 failure panels and team.json, then rebuild report."
        )
