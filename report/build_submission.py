"""Generate a 10-page evidence-based report and PDF presentation from actual run outputs.

No invented scores are used. Missing results stop the build. Unconfirmed names and
automated candidate failure categories are explicitly flagged for team review.
"""

import argparse
from collections import Counter
import csv
import hashlib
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
    team_confirmed = sum(r.get("visual_confirmation") == "TEAM CONFIRMED" for r in fail)
    lead_confirmed = sum(r.get("visual_confirmation") == "LEAD CONFIRMED" for r in fail)
    confirmed = team_confirmed + lead_confirmed
    draft = any("confirm" in m["member"].lower() for m in team) or confirmed != len(fail)
    config_text = Path(config).read_bytes().replace(b"\r\n", b"\n")
    fingerprint = hashlib.sha256(config_text).hexdigest()

    def optional_json(path):
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    colab = optional_json(exp / "colab_benchmark.json")
    valid_colab = (
        colab.get("config_sha256_lf") == fingerprint
        and colab.get("images") == 134
        and colab.get("colab_detected") is True
        and colab.get("cpu_runtime_selected") is True
        and colab.get("matches_original_iou") is True
        and 0 < colab.get("seconds", 0) < 600
    )
    audit = optional_json(exp / "dataset_audit.json")
    audit_review = optional_json(exp / "dataset_audit_review.json")
    audit_path = exp / "dataset_audit.json"
    audit_fingerprint = (hashlib.sha256(audit_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                         if audit_path.is_file() else None)
    known_limitation = (
        audit_review.get("audit_sha256_lf") == audit_fingerprint
        and audit_review.get("known_development_limitation") is True
        and audit_review.get("loader_aligned_pairs") == 166
        and audit_review.get("loader_failed_pairs") == 0
        and audit_review.get("strict_decode_issues") == [
            {"split": "dev", "file": "data/raw/images/593.JPG",
             "issue": "image file is truncated (21 bytes not processed)"}
        ]
    )
    external = optional_json(exp / "generalization_summary.json")
    valid_external = (
        external.get("config_sha256_lf") == fingerprint
        and external.get("no_tuning") is True and external.get("images", 0) > 0
    )
    validation = optional_json(Path(team_path).with_name("verification.json"))
    verified_demo = validation.get("demo_tested_unseen_and_failure") is True
    public_url = validation.get("public_demo_url") or ""
    public_verified = (
        public_url.startswith("https://") and validation.get("public_demo_tested") is True
    )
    if not valid_colab or not (audit.get("passed") or known_limitation):
        draft = True
    detail = read(exp / "test_per_image.csv")
    stage_rows = read(exp / "test_stage_times.csv")
    stage_mean = {
        stage: 1000 * np.mean([float(r["time_s"]) for r in stage_rows if r["stage"] == stage])
        for stage in dict.fromkeys(r["stage"] for r in stage_rows)
    }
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
    status = ("DRAFT: evidence review pending" if draft else
              ("Submission evidence (live demo pending)" if not verified_demo else "Submission"))
    story = []
    table_count = 0

    # Functional diagram: actual named stage chain and binary boundary.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    diagram = output / "pipeline_diagrams.png"
    figure, axis = plt.subplots(figsize=(12, 3.6))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 3.6)
    axis.axis("off")
    diagram_rows = [
        ("A", ["Gray input", "Stretch", "Otsu inverse", "Binary mask"]),
        ("B", ["Gray input", "CLAHE +\nblack-hat", "Median", "Adaptive\nthreshold", "Binary mask"]),
        ("C", ["Gray input", "Enhance +\nblack-hat", "Median", "Otsu", "Closing + removal\n+ fill holes"]),
    ]
    for idx, (name, labels) in enumerate(diagram_rows):
        y = 2.8 - idx * 1.0
        axis.text(0.33, y, name, ha="center", va="center", size=18, weight="bold", color="#173D55")
        locs = np.linspace(1.5, 10.5, len(labels))
        for j, (x, label) in enumerate(zip(locs, labels)):
            binary = "threshold" in label or "Otsu" in label or label in (
                "Binary mask", "Closing + removal\n+ fill holes")
            fill = "#DEF0E9" if binary else "#E7EDF2"
            axis.add_patch(FancyBboxPatch((x - .9, y - .30), 1.8, .6,
                                        boxstyle="round,pad=0.02", facecolor=fill,
                                        edgecolor="#73909B", linewidth=1))
            axis.text(x, y, label, ha="center", va="center", fontsize=11.5, color="#173D55")
            if j < len(labels) - 1:
                axis.annotate("", (locs[j+1]-.92, y), (x+.92, y),
                              arrowprops={"arrowstyle": "->", "color": "#526273"})
    axis.text(.5, .12, "Gray blocks: uint8 0–255    Green blocks: binary uint8 0 or 255.",
              fontsize=12, color="#526273")
    figure.tight_layout(pad=.15)
    figure.savefig(diagram, dpi=200, bbox_inches="tight")
    plt.close(figure)

    def para(t, style="BodyProject"):
        story.append(Paragraph(escape(str(t)), STYLES[style]))

    def heading(n, t):
        if story:
            story.append(PageBreak())
        para(f"{n:02d}  {t}", "Heading1")
        story.append(Spacer(1, 8))

    def sub(t):
        para(t, "Heading2")

    def table(headers, rows, widths=None, caption=""):
        nonlocal table_count
        table_count += 1
        para(f"Table {table_count}. {caption or ' / '.join(headers)}.", "SmallProject")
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
        "Texture false positives are the principal observed limitation."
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
        [220, 270], caption="Development image statistics",
    )
    image(
        fig / "resolution_study.png",
        "Figure 2. Controlled reduction of resolution and gray levels.",
        165,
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

    image(
        fig / "analysis_hist_spectrum.png",
        "Figure 3. Crack/background histograms and centered spectra on two development examples.",
        125,
    )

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
        [70, 420], caption="Pipeline architecture and value range",
    )
    sub("Metric definitions")
    para(
        "MSE = mean((A-B)^2). PSNR = 10 log10(255^2/MSE). IoU = TP/(TP+FP+FN), "
        "with empty/empty defined as 1. Crack area (%) = 100 x crack pixels / all pixels."
    )
    image(
        diagram,
        "Figure 4. Block diagrams of A, B and C.",
        190,
    )

    heading(4, "Enhancement and filter selection")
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
        "Figure 5. Before/after enhancement histograms.",
        245,
    )
    image(
        fig / "enhancement_comparison.png",
        "Figure 6. Spatial enhancement outputs on the same development image.", 180,
    )
    para("Contrast stretching was selected from the full development comparison "
         "rather than from a single attractive image. Equalization and CLAHE may "
         "amplify texture, which competes with thin cracks.")
    heading(5, "Restoration and frequency-domain evidence")
    image(
        fig / "frequency_spectrum.png",
        "Figure 7. Centered spectra before and after Butterworth smoothing.",
        120,
    )
    para(
        "The DFT uses periodic boundaries. Ideal filtering can ring at sharp edges; "
        "Butterworth order 2 gives a gradual cutoff and Gaussian has the smoothest "
        "response. Spatial and frequency Gaussian filters are compared at corresponding "
        "cutoffs. High-frequency attenuation can remove genuine crack detail."
    )
    image(
        fig / "restoration_salt_pepper_0.05.png",
        "Figure 8. Restoration outputs versus the original reference (5% impulsive noise).",
        145,
    )
    image(fig / "ringing.png", "Figure 9. Step-edge ringing comparison at D0 = 20.", 105)
    para("The gradual Butterworth response reduces ringing compared with an abrupt ideal "
         "cutoff. Median filtering rejects isolated impulses but may erase weak cracks.")
    sub("Border conventions")
    para(
        "Spatial filters use reflect-101; restoration median and order statistics replicate. "
        "Adaptive threshold replicates borders; binary morphology uses neutral outside values."
    )

    heading(6, "Experiments and ablation studies")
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
        [105, 180, 75, 75, 55], caption="Best logged development comparison within each study",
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
    table(["Ablation factor", "Mean dev IoU"], ab, [120, 370] , caption="One-factor ablations on development data")
    para(
        "All settings, including kernel 3/5/7, cutoff 20/40/80, three thresholds, "
        "SE sizes 3/5/7 and rect/ellipse shapes, appear in the run log. "
        "Intermediate figures expose lost detail and merged components."
    )

    heading(7, "Held-out results and robustness")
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
        [110, 105, 165, 110], caption="Held-out comparison and local pipeline time",
    )
    para(
        f"Final pipeline {cfg['pipeline']}: best image {final['best_image']} "
        f"({num(final['best_iou'], 4)}), worst {final['worst_image']} "
        f"({num(final['worst_iou'], 4)}). Mean cracked-area absolute error is "
        f"{num(final['mean_area_error_pp'], 3)} percentage points. "
        f"Final IoU minus the stronger baseline is {delta:+.4f}. "
        "No claim of improvement is made when this value is negative."
    )
    fine = {name: [r for r in detail if r["pipeline"] == name]
            for name in ("baseline_trivial", "final")}
    bp, br = (np.mean([float(r[k]) for r in fine["baseline_trivial"]])
              for k in ("precision", "recall"))
    fp, fr = (np.mean([float(r[k]) for r in fine["final"]])
              for k in ("precision", "recall"))
    pred = np.mean([float(r["pred_pct"]) for r in fine["final"]])
    gt = np.mean([float(r["gt_pct"]) for r in fine["final"]])
    para(f"Final precision/recall: {fp:.3f}/{fr:.3f}; trivial baseline: {bp:.3f}/{br:.3f}. "
         f"Mean predicted area {pred:.2f}% vs reference {gt:.2f}% explains excess false positives.")
    table(
        ["Noise model", "Level", "Mean IoU", "SD across 3 seed means"],
        [
            [r["noise"], r["level"], num(r["mean_iou"], 4), num(r["std_across_seed_means"], 4)]
            for r in robust
        ],
        [145, 95, 105, 145], caption="Robustness on development data",
    )
    para(
        "Noise levels are sigma in intensity units for Gaussian and fraction of replaced "
        "pixels for salt-and-pepper. Seeds 7, 42, 123. Results are on development data."
    )
    image(
        fig / "selected_stages.png", "Figure 10. Frozen method on a development example.", 140
    )

    heading(8, "Failure analysis")
    para(
        f"{len(fail)} lowest-IoU held-out examples were exported with input, all stages, "
        "ground truth, overlay and error map. White is TP, red is FP, blue is FN. "
        f"{confirmed}/{len(fail)} cases have an explicit review recorded "
        f"({lead_confirmed} project lead, {team_confirmed} team). "
        "AI-assisted visual observations are stored in the CSV; confirmation identifies "
        "the actual reviewer and does not imply agreement by unrecorded members."
    )
    table(
        ["Candidate category", "Cases"], [[k, v] for k, v in counts.most_common()], [370, 120] , caption="Distribution of lowest-IoU failure candidates"
    )
    para(
        f"Most frequent failure candidate: {common} ({common_n}/{len(fail)}). Observed stage: "
        f"{related['candidate_stage']}. Proposed fix: {related['proposed_fix']} "
        "Any additional tuning must use development data, not these held-out examples."
    )
    for i, row in enumerate(fail[:2], 11):
        image(
            exp / "failures_test" / row["panel"],
            f"Figure {i}. {row['image']}, IoU {num(row['iou'], 4)}. "
            f"Predicted area {num(row['pred_pct'], 2)}%, reference {num(row['gt_pct'], 2)}%.",
            180,
        )
    para(
        "All 20 panels and per-image observations are in experiments/failures_test/. "
        "Texture response appears at thresholding; closing and unrestricted hole filling "
        "enlarge those false detections. Future changes must be tested only on development data.",
        "SmallProject",
    )

    heading(9, "Deployment, validation and bonus")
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
    sub("Runtime and verification")
    runtime_file = exp / "test_runtime.csv"
    if runtime_file.exists():
        para(f"Local full test evaluation: {num(read(runtime_file)[0]['seconds'], 2)} s "
             "(all methods, disk decoding and failure panels).")
    para("Mean stage time (ms/image, final method): "
         + ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in stage_mean.items()) + ".")
    if valid_colab:
        para(f"Free Colab CPU: {colab['images']} images in {colab['seconds']:.2f} s; "
             f"per-image IoU matched the original evaluation. The 600 s criterion is met.")
    else:
        para("Free Colab CPU: matching full-test benchmark has not yet been verified.")
    if audit.get("passed"):
        para("Dataset decode audit: passed on all original manifest files.")
    elif known_limitation:
        para(
            "Dataset audit: 166 raw-dimension differences were accepted by the original loader "
            "without a shape mismatch. Strict decoding still flagged one truncated development "
            "image (593.JPG); no test files had strict decode errors. Original files, split "
            "and numerical evidence are retained. This is a documented data limitation, "
            "not a clean strict audit. See dataset_audit.json and dataset_audit_review.json."
        )
    else:
        para("Dataset decode audit: pending or unresolved issues; see dataset_audit.json.")
    para("Live demo: " + ("an unseen image and a failure example were confirmed by the local reviewer."
         if verified_demo else "application built; live verification pending."))
    if public_verified:
        para("Public demo tested by the team: " + public_url)
    else:
        para("Public deployment bonus: not yet verified.")
    if validation.get("ci_passed") is True:
        para("CI: team confirmed successful GitHub Actions checks.")
    else:
        para("CI workflow included; latest remote result not verified.")
    if valid_external:
        para(f"External DeepCrack test: {external['images']} images, IoU "
             f"{external['mean_iou']:.4f} ± {external['std_iou']:.4f}; "
             f"{external['seconds']:.2f} s, frozen method, no tuning.")
    else:
        para("External generalization evaluation is prepared but no score is claimed.")
    heading(10, "Limitations, ethics and contributions")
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
        [100, 125, 265], caption="Team responsibilities and contribution evidence",
    )
    para(
        "Roles reflect the team assignments and available git evidence. Nadine's PR 19 "
        "documents delivery support; additional individual NumPy and experimental work is "
        "not asserted without evidence. AI assistance supported integration, testing, "
        "visual review drafts and report generation. Each member must validate their work."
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

    if valid_external:
        para("[4] Liu et al., DeepCrack, Neurocomputing 338 (2019), pp. 139–153. "
             "DOI 10.1016/j.neucom.2019.01.036. Educational research dataset.")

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
        ["Classical image processing for crack-pixel measurement",
         "Mohy, Malak, Aya, Habiba, Nourhan and Nadine", status],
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
        diagram,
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
        ax.text(min(0.96, v + errors[i] + 0.02), i, f"{v:.3f}", va="center", fontsize=10)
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
            "Thresholding selects texture. Closing and hole filling enlarge false positives.",
        ],
        exp / "failures_test" / fail[0]["panel"],
    )
    slide_page(
        "Live demo and reproducibility",
        [
            "Upload an unseen image; show input, stages, mask and overlay",
            f"Mean final processing: {num(final['mean_time_s'], 4)} s/image",
            f"Lossless RLE: {ratio:.2f}x vs raw uint8; exact decoding",
            f"Small-object removal: {float(speed['speedup']):.2f}x speedup in the measured comparison.",
            (f"Colab CPU: {colab['seconds']:.2f} s" if valid_colab else "Colab CPU verification pending."),
        ],
    )
    slide_page(
        "Limitations and lessons",
        [
            "Cracked area is a pixel ratio, not a physical crack-depth measurement.",
            "Scale, lighting and texture can change results.",
            ("One truncated development image retained; original test split unchanged."
             if known_limitation else "Treat the output as an aid to inspection."),
            (f"DeepCrack: {external['images']} images, IoU {external['mean_iou']:.4f} ± {external['std_iou']:.4f}" if valid_external
             else "External generalization is not yet measured."),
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
