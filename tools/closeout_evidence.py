"""Validate the measured closeout evidence; never tune the frozen pipeline."""
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXP = ROOT / "experiments"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

def score_map(rows, n):
    scores = {r["image"]: float(r["iou"]) for r in rows}
    require(len(scores) == len(rows) == n, f"Expected {n} unique image rows")
    require(all(math.isfinite(x) and 0 <= x <= 1 for x in scores.values()), "Invalid IoU")
    return scores

def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-6)

def validate_benchmarks():
    from src.config import verify_frozen_marker
    fingerprint = verify_frozen_marker(ROOT / "configs/final.yaml", EXP / ".test_opened")
    colab = read_json(EXP / "colab_benchmark.json")
    local = score_map([r for r in read_csv(EXP / "test_per_image.csv")
                       if r["pipeline"] == "final"], 134)
    measured = score_map(read_csv(EXP / "colab_benchmark.csv"), 134)
    require(colab["config_sha256_lf"] == fingerprint and colab["images"] == 134,
            "Colab fingerprint or image count differs")
    require(all(colab.get(k) is True for k in ("colab_detected", "cpu_runtime_selected",
             "matches_original_iou", "under_600_seconds")), "Colab checks did not pass")
    require(0 < float(colab["seconds"]) < 600, "Colab time requirement not met")
    require(set(local) == set(measured) and all(close(local[k], measured[k]) for k in local),
            "Colab per-image IoU does not match original")
    require(close(statistics.mean(measured.values()), colab["mean_iou"]), "Colab mean mismatch")
    external = read_json(EXP / "generalization_summary.json")
    ext = score_map(read_csv(EXP / "generalization_per_image.csv"), 237)
    require(external["images"] == 237 and external["config_sha256_lf"] == fingerprint
            and external["no_tuning"] is True
            and external["dataset"] == "DeepCrack (official test_img/test_lab)",
            "External benchmark is not the frozen DeepCrack test evaluation")
    require(close(statistics.mean(ext.values()), external["mean_iou"])
            and close(statistics.pstdev(ext.values()), external["std_iou"])
            and math.isfinite(external["seconds"]) and external["seconds"] > 0,
            "DeepCrack CSV and summary disagree")
    print(f"Colab: {len(measured)} images, {colab['seconds']:.2f}s, identical per-image IoU")
    print(f"DeepCrack: {len(ext)} images, mean IoU {external['mean_iou']:.6f}, no tuning")
    return colab, external

def review_audit():
    from src.data import load_pair, load_split
    path = EXP / "dataset_audit.json"
    audit = read_json(path)
    require(audit["files_checked"] == 892 and audit["pairs"] == 446, "Unexpected dataset audit count")
    issues = audit["issues"]
    if audit["passed"] and not issues:
        return False
    mismatches = [r for r in issues if r["issue"] == "Native size mismatch"]
    strict = [r for r in issues if r["issue"] != "Native size mismatch"]
    require(len(mismatches) == 166 and len({r["file"] for r in mismatches}) == 166
            and strict == [{"split":"dev", "file":"data/raw/images/593.JPG",
                           "issue":"image file is truncated (21 bytes not processed)"}]
            and audit["passed"] is False,
            "Audit differs from the known limitation; inspect it instead of approving it")
    pairs = {(split, image): mask for split, rows in load_split().items() for image, mask in rows}
    print("Rechecking 166 recorded dimension discrepancies using the unchanged loader...", flush=True)
    for row in mismatches:
        image = row["file"]
        mask = pairs[(row["split"], image)]
        gray, gt = load_pair(ROOT / image, ROOT / mask, size=None)
        require(gray.shape == gt.shape, f"Loader mismatch: {image}")
    review = {"utc":datetime.now(timezone.utc).isoformat(), "audit_sha256_lf":sha(path),
              "known_development_limitation":True, "loader_aligned_pairs":166,
              "loader_failed_pairs":0, "strict_decode_issues":strict,
              "note":"Native loader shapes match; this does not independently establish pixel registration. Strict audit remains failed. Original files, split, and frozen results unchanged."}
    (EXP / "dataset_audit_review.json").write_text(json.dumps(review, indent=2)+"\n", encoding="utf-8")
    print("Aligned: 166; failed: 0. One strict development JPEG failure remains documented.")
    return True

def update_readme(colab, external, known):
    path = ROOT / "README.md"
    source = path.read_text(encoding="utf-8")
    start, end = "<!-- FINAL VERIFICATION START -->", "<!-- FINAL VERIFICATION END -->"
    block = f"""{start}
## Measured closeout evidence

| Check | Measured result |
| --- | --- |
| Colab CPU, fixed test split | {colab['images']} images in {colab['seconds']:.2f} s; identical per-image IoU |
| DeepCrack, official test split | {external['images']} images; mean IoU {external['mean_iou']:.4f} ± {external['std_iou']:.4f}; {external['seconds']:.2f} s; no tuning |
| Strict dataset audit | {"166 decoder-native dimension differences (166/166 pairs matched in the shared loader); one truncated development JPEG. Strict audit remains failed." if known else "Passed for the original manifest."} |

Colab and external evidence: JSON and per-image CSV in experiments/. The
external run is generalization evaluation, not an ML training experiment.
{end}"""
    if start in source and end in source:
        first, rest = source.split(start, 1)
        _, last = rest.split(end, 1)
        source = first + block + last
    else:
        source = source.rstrip() + "\n\n" + block + "\n"
    path.write_text(source, encoding="utf-8")

if __name__ == "__main__":
    colab, external = validate_benchmarks()
    known = review_audit()
    update_readme(colab, external, known)
    print("Measured evidence verified and README updated.")
