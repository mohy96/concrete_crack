# Concrete Crack Segmentation — CSE281

Classical digital image processing for structural inspection: segment dark
cracks, output a binary mask, measure cracked-pixel fraction, and report
connected components and bounding boxes. This educational system is an aid
to inspection, not a structural safety certification. It uses no trained
machine-learning model.

## Dataset and metric

- [Concrete Crack Segmentation Dataset, Mendeley Data V1](https://data.mendeley.com/datasets/jwsn7tfbrp/1),
  C. F. Özgenel (2019), DOI 10.17632/jwsn7tfbrp.1, CC BY 4.0.
- The source advertises 458 pairs; the original fixed manifest contains 446
  named pairs (312 development, 134 test). The reason for the difference is
  unknown. Membership was preserved rather than changing held-out data.
- Grayscale uint8, 512×512; area interpolation for images and nearest
  neighbor for masks. White (255) = crack.
- Primary metric: mean per-image IoU (empty/empty = 1). Area percentage,
  area error in percentage points, component count, bounding boxes and
  processing times are secondary measurements. Pixel area is not physical area.

## Results from the original real-data run

| Pipeline | Dev IoU (mean ± SD) | Test IoU (mean ± SD) |
| --- | ---: | ---: |
| Trivial baseline | 0.4313 ± 0.1893 | 0.4160 ± 0.1847 |
| Simple baseline | 0.0608 ± 0.1264 | 0.0619 ± 0.1379 |
| A | 0.0618 ± 0.1405 | 0.0615 ± 0.1445 |
| B | 0.0844 ± 0.0545 | 0.0707 ± 0.0312 |
| C (original settings) | 0.1805 ± 0.2346 | 0.1200 ± 0.1992 |
| Final C (dev-selected) | 0.3861 ± 0.2335 | 0.3733 ± 0.2399 |

The selected C improves substantially over the initial C and simple baseline
but does **not** beat the trivial baseline. Its most common worst-case behavior
is false-positive texture, amplified by closing/hole filling. Improvement ideas
are future work, not changes selected using the held-out test.
See the full CSV files in experiments/ and the technical report. All results
above are from the original run; frozen parameters and numerical evidence
remain unchanged by finalization. Legacy logs are not current evidence.

## Setup — Python 3.11 or 3.12

Use the existing compatible virtual environment if available. Otherwise create
one using Python 3.11 or 3.12 (not Python 3.14 with these pinned packages).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q tests
```

On Linux/macOS, use `.venv/bin/python` instead. Below, `python` means this
virtual environment's interpreter.

## Reproduction and final validation

With original images and masks in data/raw/images/ and data/raw/masks/:

```bash
python tools/check_dataset.py
python -m pytest -q tests
python tools/prepare_deployment.py
python app/demo.py
```

The audit reports exact problematic filenames (including truncated JPEGs).
It never edits or skips images. If issues are found, recover identical original
files and discuss changed data with the TA; do not silently replace test data.
Try an unseen concrete image and one known failure example in the demo.

To reproduce test metrics without overwriting the original evidence:

```bash
python src/evaluate.py --split test --out outputs/reproduced_test
```

Only use the identical frozen configuration and original manifest.
For a **new independent project run before opening a test set**, the original
reproduction entry point is `python complete_project.py --dev-only`, followed
by `python complete_project.py --resume`. Do not invoke it to retune this
already evaluated submission. The dataset setup script supports extracted data
(`--source`) and archives (`--archive`); see `python data/download.py --help`.

## Colab CPU verification (required)

1. Run `python tools/prepare_deployment.py --out outputs/colab_reproduction`
   using a fresh output path. Upload colab_source.zip when the notebook asks.
2. In Google Drive, create MyDrive/concrete_crack_colab_test with images/
   and masks/ containing the 134 original test pairs (see configs/splits.json).
   Use identical source files, never modified test images.
3. Open notebooks/03_colab_benchmark.ipynb in Colab. Select CPU. The notebook
   creates an isolated Python 3.12 environment with the project's pinned
   dependencies using uv, then runs tests and the frozen benchmark through
   that same interpreter. Run each cell in order and authorize Drive.
4. Save the two actual benchmark evidence files into experiments/. Do not
   estimate or enter a time manually. The required outcome is all 134 test
   images, identical per-image IoU and a CPU time below 600 seconds.

## Demo and optional public hosting

Run `python app/demo.py` locally. Test an unseen image and a known failure
case. Submit the demo to Canvas before discussion and have the local live run
ready. A hosted public demo is a distinct bonus; no paid deployment is required
for the local run. Do not claim a public deployment until the public URL works
and has been tested. If a host requests payment, use an approved alternative
rather than entering billing details solely to finish this project.
Record actual demo tests with `python tools/record_validation.py --demo-tested`.
For a working and tested hosted demo, add `--public-demo-url https://YOUR_PUBLIC_URL`.
Never upload raw datasets, tokens, passwords, or .venv.

## External generalization (bonus)

The optional DeepCrack benchmark uses the official DeepCrack test_img/test_lab
images and pixel labels, with no retraining or parameter selection. Obtain them
from [the original research project](https://github.com/yhlleo/DeepCrack) for
non-commercial academic use and inspect the source terms. Do not commit them.
Run:

```powershell
python tools/evaluate_generalization.py --images "D:\DeepCrack\test_img" --masks "D:\DeepCrack\test_lab"
```

The script writes generalization_summary.json and generalization_per_image.csv.
No external performance is claimed until real data are evaluated.

## Team review and final report

- Confirm the six team roles in report/team.json, including Nadine's documented
  M5 support. Every member is required to write two NumPy implementations
  and report one experiment; unverified individual contributions are not
  represented as complete. Do not invent attribution.
- Review all 20 annotated worst-test cases in experiments/failures_test/.
  Correct observations if needed without changing numerical fields. After the
  team has genuinely agreed with the notes, run
  `python tools/record_validation.py --confirm-failures`.
- If the latest GitHub Actions checks pass, record that fact with
  `python tools/record_validation.py --ci-passed`.
- Run `python report/build_submission.py` to rebuild technical_report.pdf and
  presentation.pdf in report/. A draft flag remains for unverified evidence. If the strict audit reports
  the known development JPEG limitation, retain its failed status and document
  the independent loader checks using `python tools/closeout_evidence.py`. Public deployment and external generalization are
  optional bonuses; missing measurements are explicitly reported.
- The reports reflect actual results/evidence, not invented Colab, external or
  demo results. AI assisted code review, testing and visual annotation drafts;
  the team must understand and verify all work.

## Run the CLI or live demo

```bash
python src/run_pipeline.py --image path/to/image.jpg --out outputs
python app/demo.py
```

A: contrast stretch plus Otsu. B: CLAHE, black-hat, smoothing and adaptive
threshold. C: local enhancement, black-hat, smoothing, threshold, closing,
small-object removal and hole filling. The shared stage implementation and
configs/ maintain consistent interfaces.

Notebooks import the modular source. Hand-worked checks:
report/hand_worked_examples.md. Real bonus evidence: lossless RLE is 39.17×
relative to raw uint8 (4.90× relative to bit-packed masks); the measured
small-object removal benchmark achieved 2.68× speedup with equal outputs.
CI includes the unit and integration test suite.

## Submit

Review the reports, rerun tests, ensure no raw data or environment is staged,
commit and push using your own account, check GitHub Actions, and tag the
actual final verified commit `v1.0`. Bring the repository, report, experiment
log, and Canvas demo open on the laptop. Every member speaks during the
10-minute presentation and may answer any project question during the
5-minute Q&A. The assistant does not push to GitHub.

<!-- FINAL VERIFICATION START -->
## Measured closeout evidence

| Check | Measured result |
| --- | --- |
| Colab CPU, fixed test split | 134 images in 56.00 s; identical per-image IoU |
| DeepCrack, official test split | 237 images; mean IoU 0.3076 ± 0.2651; 16.41 s; no tuning |
| Strict dataset audit | 166 decoder-native dimension differences (166/166 pairs matched in the shared loader); one truncated development JPEG. Strict audit remains failed. |

Colab and external evidence: JSON and per-image CSV in experiments/. The
external run is generalization evaluation, not an ML training experiment.
<!-- FINAL VERIFICATION END -->
