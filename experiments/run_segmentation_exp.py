"""Compatibility entry point for the centralized segmentation study."""

import argparse
from run_experiments import run_suite

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--author", default="team")
    args = parser.parse_args()
    run_suite(limit=args.limit, author=args.author, study="segmentation", freeze=False)
