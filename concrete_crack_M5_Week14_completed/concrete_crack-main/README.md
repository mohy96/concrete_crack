# Concrete Crack Segmentation — CSE281 Course Project

## Problem Statement
Segment crack pixels in concrete surface images and measure the cracked area percentage.
A structural inspection engineer uses this pipeline to detect cracks automatically.

## Dataset
- **Source:** Concrete Crack Segmentation (Mendeley Data)
- **Size:** 458 high-resolution images with binary crack masks
- **License:** CC BY 4.0
- **Link:** https://data.mendeley.com/datasets/jwsn7tfbrp/1
- **DOI:** 10.17632/jwsn7tfbrp.1
- **Contributor:** Çağlar Fırat Özgenel, Middle East Technical University

## Primary Metric
- **IoU** (Intersection over Union) per image between predicted and ground-truth mask
- **Cracked area %** = crack pixels / total pixels

## Final Results

| Pipeline | Dev IoU (mean±std) | Test IoU (mean±std) |
|----------|-------------------|---------------------|
| Baseline (threshold=127) | 0.0056 | — |
| Baseline (Otsu+opening) | 0.0018 | — |
| Pipeline A | — | — |
| Pipeline B | — | — |
| Pipeline C | — | — |

## Setup & Run
```bash
pip install -r requirements.txt
python data/download.py          # download the dataset
python src/run_pipeline.py --image path/to/image.jpg
python app/demo.py               # launch Gradio demo
```

## Team Contributions
| Member | Role | Files | Experiments |
|--------|------|-------|-------------|
| M1 | Tech Lead + Data/Baseline | pipeline.py, data.py, metrics.py | Resolution study, baselines, final 3×3 |
| M2 | Enhancement | enhancement.py | Enhancement comparison, kernel-size |
| M3 | Restoration + Frequency | restoration.py, frequency.py | PSNR study, spatial vs frequency |
| M4 | Segmentation | segmentation.py | Detector & threshold studies |
| M5 | Morphology + Evaluation | morphology.py, evaluate.py, run_pipeline.py | SE studies, failure analysis |


## Member 5 — Week 14

See [Arabic M5 report](report/M5_WEEK14_REPORT_AR.md) and [Arabic runbook](report/M5_WEEK14_RUNBOOK_AR.md) for morphology, evaluation, failure analysis, deployment, demo, and final submission commands.
