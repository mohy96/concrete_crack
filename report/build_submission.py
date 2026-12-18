"""Generate a 9-page evidence-based report and PDF presentation from actual run outputs.

No invented scores are used. Missing results stop the build. Unconfirmed names and
automated candidate failure categories are explicitly flagged for team review.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from xml.sax.saxutils import escape

import numpy as np
import yaml
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
)
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
BLUE = colors.HexColor("#173D55")
TEAL = colors.HexColor("#007D84")
GREY = colors.HexColor("#526273")
STYLES = getSampleStyleSheet()
STYLES.add(
    ParagraphStyle(
        name="BodyProject",
        fontName="Helvetica",
        fontSize=10.5,
        leading=15,
        spaceAfter=10,
        textColor=colors.HexColor("#202C34"),
    )
)
STYLES.add(
    ParagraphStyle(
        name="SmallProject",
        fontName="Helvetica",
        fontSize=9,
        leading=11,
        spaceAfter=8,
        textColor=GREY,
    )
)
STYLES["Heading1"].textColor = BLUE
STYLES["Heading1"].fontSize = 22
STYLES["Heading1"].leading = 26
STYLES["Heading2"].textColor = TEAL
STYLES["Heading2"].fontSize = 13


def read(path):
    """Load a required evidence table."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Missing results: {path}")
    return rows


def num(x, digits=3):
    """Format numeric values uniformly."""
    return f"{float(x):.{digits}f}"


def build(exp, output, config, team_path):
    """Create both submission files using reproducible CSVs and actual image panels."""
    exp, output = Path(exp), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(config).read_text())
    if cfg.get("status") != "frozen":
        raise ValueError("The configuration has not been frozen on development data.")
    dev = read(exp / "dev_summary.csv")
    test = read(exp / "test_summary.csv")
    runs = read(exp / "experiments.csv")
    analysis = read(exp / "image_analysis.csv")
    # Use only the same full DEV run that produced the final configuration.
    if cfg.get("run_id"):
        runs = [r for r in runs if r["run_id"].startswith(cfg["run_id"] + "-")]
        if not runs:
            raise ValueError("No experiment log matches the frozen configuration.")
    robust = read(exp / "robustness_summary.csv")
    resolution = read(exp / "resolution_study.csv")
    fail = read(exp / "failures_test/failures.csv")
    comp = read(exp / "compression.csv")
    speed = read(exp / "speed_benchmark.csv")[0]
    team = json.loads(Path(team_path).read_text())
    draft = any("confirm" in m["member"].lower() for m in team) or any(
        r["visual_confirmation"] == "PENDING TEAM REVIEW" for r in fail
    )
    dev_by = {r["pipeline"]: r for r in dev}
    final = next(r for r in test if r["pipeline"] == "final")
    baseline = max(
        (r for r in test if r["pipeline"].startswith("baseline")),
        key=lambda r: float(r["mean_iou"]),
    )
    delta = float(final["mean_iou"]) - float(baseline["mean_iou"])
    counts = Counter(r["candidate_category"] for r in fail)
    common, common_n = counts.most_common(1)[0]
    related = next(r for r in fail if r["candidate_category"] == common)
    fig = exp / "figures"
    status = "DRAFT: confirm team names and visual failure review" if draft else "Submission"
    story = []

    def para(t, style="BodyProject"):
        story.append(Paragraph(escape(str(t)), STYLES[style]))

    def heading(n, t):
        if story:
            story.append(PageBreak())
        para(f"{n:02d}  {t}", "Heading1")
        story.append(Spacer(1, 8))

    def sub(t):
        para(t, "Heading2")

    def table(headers, rows, widths=None):
        cells = [
            [Paragraph(escape(str(v)), STYLES["SmallProject"]) for v in row]
            for row in [headers] + rows
        ]
        t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDEEF0")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.8, TEAL),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.white, colors.HexColor("#F3F6F8")],
                    ),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 10))

    def image(path, caption, maxheight=220, width=490):
        ir = ImageReader(str(path))
        w, h = ir.getSize()
        scale = min(width / w, maxheight / h)
        story.append(Image(str(path), width=w * scale, height=h * scale, hAlign="CENTER"))
        para(caption, "SmallProject")

    heading(1, "Concrete crack segmentation")
    para("Digital Image Processing (CSE281) | Alamein International University")
    para(status, "SmallProject")
    sub("Abstract")
    para(
        f"This project measures cracked pixel area using classical image processing. "
        f"A fixed development split of {dev_by['final']['n']} images supports method selection; "
        f"{final['n']} held-out images assess the frozen {cfg['pipeline']} architecture. "
        f"Mean test IoU is {num(final['mean_iou'], 4)} (SD {num(final['std_iou'], 4)}). "
        f"The difference from the stronger baseline is {delta:+.4f} IoU. "
        "The system exports binary masks, component geometry and stage timing. "
        "Errors and reproducibility are reported alongside the results."
    )
    sub("Problem and error cost")
    para(
        "A structural inspection engineer needs a pixel-level crack mask and the fraction "
        "of visible surface predicted to be cracked. False negatives can hide defects; "
        "false positives misdirect inspection. IoU penalizes both and is less misleading "
        "than pixel accuracy when foreground is sparse."
    )
    sub("Scope")
    para(
        "No model training or learned segmenter is used. The image result is an educational "
        "screening aid, not a diagnosis of structural integrity. The connected-object count "
        "does not necessarily equal the number of physical cracks."
    )
    image(
        fig / "image_analysis.png",
        "Figure 1. Development examples and illumination evidence.",
        150,
    )

    heading(2, "Dataset and image analysis")
    para(
        "Source: Cagatay Firat Ozgenel, Concrete Crack Segmentation Dataset (2019), "
        "Mendeley Data V1, DOI 10.17632/jwsn7tfbrp.1, CC BY 4.0. The source advertises "
        "458 images and corresponding BW alpha maps. The inherited fixed manifest contains "
        "446 pairs (312 development, 134 test). We retain that partition; the reason for "
        "the difference from the advertised 458 is not established by the repository."
    )
    table(
        ["DEV analysis measure", "Observed value"],
        [
            ["Images inspected", len(analysis)],
            [
                "Native sizes",
                ", ".join(sorted({r["width"] + "x" + r["height"] for r in analysis})),
            ],
            ["Data type", ", ".join(sorted({r["dtype"] for r in analysis}))],
            [
                "Intensity range",
                f"{min(int(r['minimum']) for r in analysis)}–"
                f"{max(int(r['maximum']) for r in analysis)}",
            ],
            [
                "Mean crack fraction (%)",
                num(np.mean([float(r["crack_pct"]) for r in analysis])),
            ],
            [
                "Mean illumination range",
                num(np.mean([float(r["illumination_range"]) for r in analysis])),
            ],
            [
                "Mean texture residual SD",
                num(np.mean([float(r["texture_residual_std"]) for r in analysis])),
            ],
        ],
        [220, 270],
    )
    image(
        fig / "resolution_study.png",
        "Figure 2. Controlled reduction of resolution and gray levels.",
        225,
    )
    for factor in ("resolution", "gray_levels"):
        group = [r for r in resolution if r["factor"] == factor]
        reference = max(group, key=lambda r: int(r["setting"]))
        threshold = 0.9 * float(reference["iou"])
        candidates = [int(r["setting"]) for r in group if float(r["iou"]) >= threshold]
        if float(reference["iou"]) > 0:
            para(
                f"{factor}: lowest tested setting retaining at least 90% of the reference "
                f"example IoU is {min(candidates)}; a one-image heuristic, not universal."
            )
        else:
            para(f"{factor}: reference IoU is zero, so no useful minimum can be inferred.")

    heading(3, "Methodology: inputs and baselines")
    para(
        "The loader converts images from BGR to grayscale uint8, resizes segmentation "
        "inputs to 512x512 with area interpolation, and binarizes white-crack masks with "
        "nearest-neighbor resizing. Native shape mismatches and missing pairs fail loudly. "
        "Square resizing simplifies frequency comparisons but changes aspect ratio."
    )
    para(
        "Trivial baseline: inverse fixed threshold 127. Simple baseline: inverse Otsu, "
        "then one rectangular 3x3 opening. Dark foreground polarity is required. "
        "Original inconsistent experiment logs are archived and not used."
    )
    table(
        ["Pipeline", "Stage chain (all uint8; threshold changes range to 0/255)"],
        [
            ["A", "Grayscale -> spatial contrast stretch -> inverse Otsu mask"],
            ["B", "Grayscale -> CLAHE -> black-hat response -> smoothing -> adaptive mask"],
            [
                "C",
                "Grayscale -> local enhancement -> dark-line response -> smoothing -> "
                "threshold -> closing -> small-object removal -> hole filling",
            ],
            [
                "Final",
                f"Frozen architecture {cfg['pipeline']}; {cfg.get('selection', 'selected on dev')}",
            ],
        ],
        [70, 420],
    )
    sub("Metric definitions")
    para(
        "MSE = mean((A-B)^2). PSNR = 10 log10(255^2/MSE). IoU = TP/(TP+FP+FN), "
        "with empty/empty defined as 1. Crack area (%) = 100 x crack pixels / all pixels."
    )
    image(
        fig / "A_stages.png",
        "Figure 3. Pipeline A stage output, ground truth and errors.",
        190,
    )

    heading(4, "Methodology: enhancement and restoration")
    para(
        "Point transforms change dynamic range; histogram equalization redistributes "
        "levels. CLAHE limits local amplification while black-hat highlights dark "
        "structures thinner than its structuring element. Mean and Gaussian filters "
        "attenuate noise but can erase thin lines. Median and alpha trimmed means "
        "handle impulses. Filters are compared with known added noise against the "
        "original unmodified image, a reference rather than a certified noise-free photo."
    )
    image(
        fig / "enhancement_histograms.png",
        "Figure 4. Before/after enhancement histograms.",
        245,
    )
    image(
        fig / "frequency_spectrum.png",
        "Figure 5. Centered spectra before and after Butterworth smoothing.",
        120,
    )
    para(
        "The DFT uses periodic boundaries. Ideal filtering can ring at sharp edges; "
        "Butterworth order 2 gives a gradual cutoff and Gaussian has the smoothest "
        "response. Spatial and frequency Gaussian filters are compared at corresponding "
        "cutoffs. High-frequency attenuation can remove genuine crack detail."
    )
    sub("Border conventions")
    para(
        "Spatial filters use reflect-101; restoration median and order statistics replicate. "
        "Adaptive threshold replicates borders; binary morphology uses neutral outside values."
    )

    heading(5, "Experiments and ablation studies")
    para(
        "The development suite logs each run ID, date, author, parameters, sample count, "
        "seed, elapsed seconds, metric mean and standard deviation. One-factor variants "
        "start from a fixed C configuration. Only the full development run freezes the winner."
    )
    study_rows = []
    for stage in (
        "enhancement",
        "restoration",
        "frequency",
        "segmentation",
        "morphology",
        "one_factor",
        "cutoff",
    ):
        choices = [
            r for r in runs if r["stage"] == stage and r["metric"] in ("IoU", "PSNR_dB")
        ]
        if choices:
            best = max(choices, key=lambda r: float(r["mean"]))
            study_rows.append(
                [stage, best["method"], best["metric"], num(best["mean"], 4), best["n"]]
            )
    table(
        ["Study", "Highest observed run*", "Metric", "Mean", "n"],
        study_rows,
        [105, 180, 75, 75, 55],
    )
    para(
        "*Restoration/frequency rows pool different settings; compare rows at the same "
        "noise level/cutoff in experiments.csv rather than treating this as a universal ranking.",
        "SmallProject",
    )
    ab = []
    for key in ("enhancement", "smoothing", "morphology", "fill_holes"):
        choices = [
            r for r in runs if r["stage"] == "one_factor" and r["method"].startswith(key + "=")
        ]
        if choices:
            ab.append(
                [
                    key,
                    ", ".join(
                        f"{r['method'].split('=', 1)[1]}: {num(r['mean'], 3)}" for r in choices
                    ),
                ]
            )
    table(["Ablation factor", "Mean dev IoU"], ab, [120, 370])
    para(
        "All settings, including kernel 3/5/7, cutoff 20/40/80, three thresholds, "
        "SE sizes 3/5/7 and rect/ellipse shapes, appear in the run log. "
        "Intermediate figures expose lost detail and merged components."
    )

    heading(6, "Held-out results and robustness")
    table(
        ["Pipeline", "DEV IoU", "Test IoU ± SD", "Mean time (s)"],
        [
            [
                r["pipeline"],
                num(dev_by[r["pipeline"]]["mean_iou"], 4),
                f"{num(r['mean_iou'], 4)} ± {num(r['std_iou'], 4)}",
                num(r["mean_time_s"], 4),
            ]
            for r in test
        ],
        [110, 105, 165, 110],
    )
    para(
        f"Final pipeline {cfg['pipeline']}: best image {final['best_image']} "
        f"({num(final['best_iou'], 4)}), worst {final['worst_image']} "
        f"({num(final['worst_iou'], 4)}). Mean cracked-area absolute error is "
        f"{num(final['mean_area_error_pp'], 3)} percentage points. "
        f"Final IoU minus the stronger baseline is {delta:+.4f}. "
        "No claim of improvement is made when this value is negative."
    )
    table(
        ["Noise model", "Level", "Mean IoU", "SD across 3 seed means"],
        [
            [r["noise"], r["level"], num(r["mean_iou"], 4), num(r["std_across_seed_means"], 4)]
            for r in robust
        ],
        [145, 95, 105, 145],
    )
    para(
        "Noise levels are sigma in intensity units for Gaussian and fraction of replaced "
        "pixels for salt-and-pepper. Seeds 7, 42, 123. Results are on development data."
    )
    image(
        fig / "selected_stages.png", "Figure 6. Frozen method on a development example.", 140
    )

    heading(7, "Failure analysis")
    para(
        f"{len(fail)} lowest-IoU held-out examples were exported with input, all stages, "
        "ground truth, overlay and error map. White is TP, red is FP, blue is FN. "
        "Automatic categories are candidates based on precision/recall and the change "
        "in IoU before and after morphology; inspect each image before attributing a cause."
    )
    table(
        ["Candidate category", "Cases"], [[k, v] for k, v in counts.most_common()], [370, 120]
    )
    para(
        f"Most frequent candidate: {common} ({common_n}/{len(fail)}). Candidate stage: "
        f"{related['candidate_stage']}. Proposed fix: {related['proposed_fix']} "
        "Any additional tuning must use development data, not these held-out examples."
    )
    for i, row in enumerate(fail[:2], 7):
        image(
            exp / "failures_test" / row["panel"],
            f"Figure {i}. {row['image']}, IoU {num(row['iou'], 4)}, {row['candidate_category']}.",
            180,
        )
    para(
        "All 20 panels and per-image annotations are in experiments/failures_test/. "
        "Team visual confirmation is explicitly recorded in failures.csv.",
        "SmallProject",
    )

    heading(8, "Deployment, validation and bonus")
    para(
        "Run python src/run_pipeline.py --image path/to/image.jpg --out outputs. "
        "The same configuration drives the Gradio app, CLI and final evaluator. "
        "The output mask contains foreground 255, background 0. Measurement includes "
        "8-connected count, pixel area, bounding boxes, fraction and screening decision."
    )
    sub("Measured bonus work")
    ratio = sum(int(r["raw_bytes"]) for r in comp) / sum(int(r["rle_bytes"]) for r in comp)
    packed = sum(int(r["packed_bit_bytes"]) for r in comp) / sum(
        int(r["rle_bytes"]) for r in comp
    )
    para(
        f"Lossless RLE round trip was exact on {len(comp)} DEV masks. Aggregate raw uint8 "
        f"compression ratio {ratio:.2f}x; relative to bit-packed masks {packed:.2f}x "
        "(values below 1 mean expansion). The benchmark compared identical NumPy and "
        f"OpenCV connected-area removal: {num(speed['numpy_seconds'], 5)} s versus "
        f"{num(speed['opencv_seconds'], 5)} s; measured speedup {num(speed['speedup'], 2)}x. "
        "Runtime depends on platform and mask content."
    )
    para(
        "GitHub Actions runs the unit tests on push and pull request. This provides "
        "continuous integration once the user pushes the branch."
    )
    sub("Hand-worked and library checks")
    para(
        "A 3x3 median patch sorted [10,30,40,50,60,70,80,200,255] gives median 60. "
        "Removing 10/255 gives 530/7 = 75.714 -> 76. For [1,1,0] versus [0,1,1], "
        "IoU = 1/3. A 5x5 mask with a center pixel dilates to a 3x3 block. "
        "Butterworth at D=D0 equals 0.5. Full derivations and matching unit tests "
        "are provided in report/hand_worked_examples.md."
    )
    sub("Runtime and limitations")
    runtime_file = exp / "test_runtime.csv"
    if runtime_file.exists():
        para(
            f"Measured full held-out evaluation wall time: {num(read(runtime_file)[0]['seconds'], 2)} s "
            "(including all methods, loading and failure panels)."
        )
    para(
        "Per-image processing times exclude file decoding; stage time CSV separately "
        "records preparation and measurement. The project must be benchmarked on "
        "free Colab CPU before claiming compliance with the 10-minute requirement."
    )

    heading(9, "Limitations, ethics and contributions")
    para(
        "Visible crack masks cannot establish depth, material strength or structural "
        "safety. Uncertain segmentation should receive human review. Dataset capture "
        "and annotation may not generalize to different cameras or concrete conditions. "
        "The selected pipeline may fail on texture, low contrast and changing scale. "
        "No private personal data or machine learning are used."
    )
    table(
        ["Member", "Role", "Files / experiments"],
        [[m["member"], m["role"], m["files"] + "; " + m["experiments"]] for m in team],
        [100, 125, 265],
    )
    para(
        "The contribution roles reflect the repository plan. Each member must confirm "
        "their own work, experiments and commits. AI coding assistance was used to "
        "review integration, propose fixes, add tests and automate report generation. "
        "Team members must understand and validate every submitted change."
    )
    sub("References")
    para(
        "[1] C. F. Ozgenel, Concrete Crack Segmentation Dataset, Mendeley Data, V1, "
        "2019. DOI: 10.17632/jwsn7tfbrp.1. CC BY 4.0."
    )
    para(
        "[2] CSE281 Digital Image Processing Course Project Specification, "
        "Alamein International University, 2026."
    )
    para(
        "[3] OpenCV, NumPy, SciPy and scikit-image documentation. Versions pinned "
        "in requirements.txt. Implementations and comparisons are in src/ and tests/."
    )

    def footer(c, doc):
        c.setFillColor(GREY)
        c.setFont("Helvetica", 8)
        c.drawString(42, 26, "CSE281 | Concrete Crack Segmentation")
        c.drawRightString(A4[0] - 42, 26, str(doc.page))

    doc = SimpleDocTemplate(
        str(output / "technical_report.pdf"),
        pagesize=A4,
        leftMargin=42,
        rightMargin=42,
        topMargin=38,
        bottomMargin=42,
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)

    # Presentation in portable 16:9 PDF format; same actual result source.
    slide = canvas.Canvas(str(output / "presentation.pdf"), pagesize=(960, 540))

    def slide_page(title, bullets, visual=None):
        slide.setFillColor(colors.white)
        slide.rect(0, 0, 960, 540, fill=1, stroke=0)
        slide.setFillColor(BLUE)
        slide.setFont("Helvetica-Bold", 30)
        slide.drawString(44, 478, title)
        width = 395 if visual else 850
        y = 426
        style = ParagraphStyle(
            "slide", fontName="Helvetica", fontSize=20, leading=28, textColor=BLUE
        )
        for bullet in bullets:
            p = Paragraph(escape(bullet), style)
            _, h = p.wrap(width, 400)
            p.drawOn(slide, 48, y - h)
            y -= h + 22
        if visual:
            ir = ImageReader(str(visual))
            w, h = ir.getSize()
            s = min(465 / w, 350 / h)
            slide.drawImage(
                str(visual), 460 + (465 - w * s) / 2, 85 + (350 - h * s) / 2, w * s, h * s
            )
        slide.setFillColor(GREY)
        slide.setFont("Helvetica", 12)
        slide.drawString(44, 24, "CSE281 · Alamein International University")
        slide.showPage()

    slide_page(
        "Concrete crack segmentation",
        ["Classical image processing for crack-pixel measurement", "Mohy and team", status],
    )
    slide_page(
        "What the inspector needs",
        [
            "Output: binary crack mask and cracked-area percentage",
            "False negatives hide defects. False positives waste inspection time.",
            "Primary metric: intersection over union (IoU).",
        ],
        fig / "image_analysis.png",
    )
    slide_page(
        "Development and test discipline",
        [
            f"{dev_by['final']['n']} development images, {final['n']} held-out images",
            "Fixed membership, shared loading, nearest-neighbor masks",
            "Choose parameters on development data only.",
        ],
    )
    slide_page(
        "Compare three pipeline designs",
        [
            "A: spatial enhancement + threshold",
            "B: local contrast, smoothing, adaptive segmentation",
            "C: closing, component removal, hole filling",
        ],
        fig / "C_stages.png",
    )
    slide_page(
        "Noise and frequency studies",
        [
            "Compare mean, Gaussian, median and order-statistic filters",
            "Ideal, Butterworth and Gaussian at three cutoffs",
            "Noise levels and random seeds are controlled.",
        ],
        fig / "frequency_spectrum.png",
    )
    slide_page(
        "Controlled parameter studies",
        [
            "Kernel 3/5/7; cutoff 20/40/80; three thresholds",
            "SE size and shape; skip enhancement, smoothing or morphology",
            f"Frozen architecture: {cfg['pipeline']}",
        ],
        fig / "selected_stages.png",
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart_path = output / "test_iou_chart.png"
    chart, ax = plt.subplots(figsize=(8.5, 4.2))
    labels = [
        r["pipeline"].replace("baseline_", "Baseline: ").replace("final", "Final")
        for r in test
    ]
    values = [float(r["mean_iou"]) for r in test]
    errors = [float(r["std_iou"]) for r in test]
    ax.barh(
        labels,
        values,
        xerr=errors,
        color=["#9DAEB6"] * 2 + ["#487B89"] * 3 + ["#007D84"],
        capsize=3,
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Mean IoU (error bars: SD)")
    for i, v in enumerate(values):
        ax.text(min(0.96, v + 0.02), i, f"{v:.3f}", va="center", fontsize=10)
    chart.tight_layout()
    chart.savefig(chart_path, dpi=160)
    plt.close(chart)
    slide_page(
        "Held-out performance",
        [
            f"Final IoU {num(final['mean_iou'], 4)} ± {num(final['std_iou'], 4)}",
            f"Difference vs stronger baseline: {delta:+.4f}",
            f"Test images: {final['n']}",
        ],
        chart_path,
    )
    slide_page(
        "Failure cases and proposed fix",
        [
            f"{common}: {common_n} of {len(fail)} candidate categories",
            f"Worst IoU: {num(final['worst_iou'], 4)}",
            "Review panels and confirm causes; develop fixes using dev only.",
        ],
        exp / "failures_test" / fail[0]["panel"],
    )
    slide_page(
        "Live demo and reproducibility",
        [
            "Upload an unseen image; show input, stages, mask and overlay",
            f"Mean final processing: {num(final['mean_time_s'], 4)} s/image",
            f"Lossless RLE: {ratio:.2f}x vs raw uint8; exact decoding",
            "CI runs tests after push.",
        ],
    )
    slide_page(
        "Limitations and lessons",
        [
            "Cracked area is a pixel ratio, not a physical crack-depth measurement.",
            "Scale, lighting and texture can change results.",
            "Treat the output as an aid to inspection.",
        ],
    )
    slide.save()
    # Editable presentation content is in this source; PDF uses exact CSV values.
    print(f"Saved technical_report.pdf and presentation.pdf. {status}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=ROOT / "experiments")
    parser.add_argument("--output", type=Path, default=ROOT / "report")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/final.yaml")
    parser.add_argument("--team", type=Path, default=ROOT / "report/team.json")
    args = parser.parse_args()
    build(args.experiments, args.output, args.config, args.team)
