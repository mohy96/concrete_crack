"""Record only the manual validations actually performed by the team."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]

def save(path, text):
    """Write atomically, keeping original data if the write fails."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)

def confirm_cases(reviewer):
    """Mark the 20 reviewed panels only when the user explicitly confirms them."""
    path = ROOT / "experiments/failures_test/failures.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    required = {"visual_observation", "visual_confirmation", "panel", "image"}
    if not fields or not required.issubset(fields):
        raise ValueError("Failure CSV needs the reviewed annotations before confirmation.")
    if len(rows) != 20 or len({row["image"] for row in rows}) != 20:
        raise ValueError("Expected exactly 20 distinct test failure panels.")
    for row in rows:
        if not row["visual_observation"].strip() or not (path.parent / row["panel"]).is_file():
            raise ValueError("A visual observation or panel is missing: " + row["image"])
        if row.get("visual_confirmation") != "TEAM CONFIRMED":
            row["visual_confirmation"] = reviewer
    import io
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    backup = ROOT / "outputs/validation_backups/failures.before_confirmation.csv"
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    save(path, output.getvalue())
    print("Twenty review annotations confirmed. All numerical scores unchanged.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-failures", action="store_true",
                        help="Team actually inspected and agreed with all 20 panel notes.")
    parser.add_argument("--confirm-lead-review", action="store_true",
                        help="Project lead personally inspected and agreed with all 20 notes.")
    parser.add_argument("--demo-tested", action="store_true",
                        help="Actually ran demo on an unseen image AND a failure example.")
    parser.add_argument("--public-demo-url",
                        help="Actual public HTTPS demo URL tested on both examples.")
    parser.add_argument("--ci-passed", action="store_true",
                        help="Latest GitHub Actions checks genuinely passed.")
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.error("Choose an option for a real, completed manual validation.")
    if args.public_demo_url:
        url = urlparse(args.public_demo_url)
        if url.scheme != "https" or not url.netloc or not args.demo_tested:
            parser.error("Provide a real public HTTPS URL together with --demo-tested.")
        if url.username or url.password or url.query or url.fragment:
            parser.error("Use a clean public URL, without a token, password, or query.")
    p = ROOT / "report/verification.json"
    info = json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else {}
    if args.confirm_failures:
        confirm_cases("TEAM CONFIRMED")
        info["failure_review_confirmed"] = True
    if args.confirm_lead_review:
        confirm_cases("LEAD CONFIRMED")
        info["failure_review_confirmed"] = True
        info["failure_review_reviewer"] = "Project lead (Mohy)"
    if args.demo_tested:
        info["demo_tested_unseen_and_failure"] = True
    if args.public_demo_url:
        info.update(public_demo_url=args.public_demo_url, public_demo_tested=True)
    if args.ci_passed:
        info["ci_passed"] = True
    info["updated_utc"] = datetime.now(timezone.utc).isoformat()
    save(p, json.dumps(info, indent=2) + "\n")
    print("Updated report/verification.json. Rebuild with python report/build_submission.py.")

if __name__ == "__main__":
    main()
