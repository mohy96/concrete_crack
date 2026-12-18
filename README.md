# Concrete Crack Segmentation — CSE281

A classical digital image-processing system for a structural inspection engineer:
segment dark cracks, output a binary mask, measure the fraction of cracked pixels,
and report connected objects and bounding boxes. Missing cracks can direct
attention away from damage; false positives waste inspection resources. This
educational system is not a structural safety certification.

## Data and metric

- [Concrete Crack Segmentation Dataset (Mendeley Data V1)](https://data.mendeley.com/datasets/jwsn7tfbrp/1)
  by Çağlar Fırat Özgenel (2019), DOI 10.17632/jwsn7tfbrp.1, CC BY 4.0.
- Official source advertises 458 image/alpha-map pairs. The original fixed
  manifest includes **446** named pairs (312 dev, 134 test). Membership was
  retained to avoid test leakage; the reason for the 12-pair difference is unknown.
- All segmentation processing is grayscale uint8, 512×512; area interpolation
  for images, nearest neighbor for masks. White (255) = crack foreground.
- Primary metric: per-image IoU = intersection/union (empty/empty = 1).
  Area percentage, area error (percentage points), count, bounding boxes and time
  are secondary measures; pixel area is not calibrated physical area.

## Install (Python 3.11 or 3.12)

From the repository root in VS Code Terminal:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q tests
```

Linux/macOS/Colab: use `source .venv/bin/activate` instead.
RAR extraction uses libarchive; on Windows use an already extracted dataset
(`--source`) or a ZIP if libarchive is not installed.

## Complete project using your local dataset

If images and masks are already in `data/raw/images/` and `data/raw/masks/`:

```powershell
python complete_project.py --author Mohy
```

Or point at an extracted source:

```powershell
python complete_project.py --source "D:\path\to\dataset" --images "D:\path\to\dataset\images" --masks "D:\path\to\dataset\masks" --author Mohy
```

Or use an existing ZIP/RAR:

```powershell
python complete_project.py --archive "D:\path\to\concreteCrackSegmentationDataset.rar"
```

This runs tests, prepares the fixed dataset, executes **all development-only**
comparisons, selects/fixes final configuration, evaluates dev and test, generates
per-image measurements/20 worst-test panels, RLE/benchmark, 9-page technical
report and 10-slide PDF presentation. No raw data is committed.

For explicit test discipline, use `python complete_project.py --dev-only` and
review the dev log and frozen config with your team. Then run
`python complete_project.py --resume`. Test rerunning is permitted only with the
same frozen config hash; do not tune with test scores. If a run is interrupted,
finish dev evaluation and resume using the individual commands below.

```bash
python data/download.py
python experiments/run_experiments.py --author Mohy
python src/evaluate.py --split dev
python src/evaluate.py --split test
python report/build_submission.py
```

### Required final review before submission

- Confirm the remaining names in `report/team.json`. Roles are the team's
  planned roles; every member should review and own their actual contributions.
- Review each of the 20 real test failure panels in `experiments/failures_test/`.
  Correct candidate categories, stages and proposed fixes where necessary;
  replace PENDING TEAM REVIEW in the visual_confirmation column with your
  actual observation. Do not select new parameters using those cases.
- Run `python report/build_submission.py` to refresh the report and slides.
- Check the test summaries and report; if baseline wins, explain it honestly.
- Benchmark the complete test set on free Colab CPU (under 10 min required).
  The report reports observed local timing, not an invented Colab measurement.
- Each member should make and review meaningful commits with their own account.
  Do not invent a contribution or previous commit history.

## Results

The authoritative final table is generated in `experiments/test_summary.csv`
with mean±SD, extrema and time, and `experiments/dev_summary.csv` for dev.
No final numbers are claimed until real data runs. The old log and figures
are preserved at `experiments/legacy/`, but are not used as current results:
they used inconsistent loaders, reversed baseline polarity and incomplete logging.

## Pipeline and demo

```bash
python src/run_pipeline.py --image path/to/image.jpg --out outputs
python app/demo.py
```

- Baselines: inverse threshold 127; inverse Otsu + 3×3 opening.
- A: contrast stretch + Otsu (dark foreground).
- B: CLAHE + black-hat + smoothing + adaptive threshold (bright response).
- C: local enhancement, black-hat, smoothing, threshold, closing, small-object
  removal and hole filling. All candidates share one stage implementation.
- `configs/final.yaml` starts provisional. It is frozen by the full dev run only.
- `notebooks/01_image_analysis.ipynb` and `02_results.ipynb` import modules
  and display actual generated evidence.
- `report/hand_worked_examples.md` explains manual NumPy checks.
- Bonus: CI tests, measured lossless RLE and library-versus-NumPy speed benchmark.
- AI assistance used for integration review/debugging, tests and evidence generation.
  Each member must understand and validate the submitted code.

## Submission

After checking the generated evidence, use your own GitHub account to commit,
push and tag the final verified commit `v1.0`. The project assistant did not push.
