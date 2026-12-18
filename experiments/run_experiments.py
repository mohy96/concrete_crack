"""Complete development-only experiment suite; freeze config only after full DEV run."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import sys
from time import perf_counter
import uuid

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import enhancement as enh, frequency as freq, restoration as rest
from src import morphology as morph
from src.config import CONFIGS, NAMES, pipeline_config
from src.data import ROOT, SIZE, load_pair, resolve_pairs, add_gaussian_noise, add_salt_pepper
from src.metrics import iou, mse, psnr
from src.pipeline import run, build_stages, fast_remove_small
from src.segmentation import segment
from src.compression import encode, decode
from src.evaluate import write_csv, panel

EXP = ROOT / "experiments"
SEED = 42


def render_grid(images, path, cols=4):
    """Save readable comparisons with common grayscale scale."""
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, im) in zip(axes.ravel(), images):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=125)
    plt.close(fig)


def run_suite(out=EXP, limit=None, author="team", study="all", freeze=True):
    """Run controlled comparisons on fixed development images; never load test pixels."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if freeze and study == "all" and not limit and (out / ".test_opened").exists():
        raise ValueError("Test already evaluated. Do not retune after viewing test results.")
    cv2.setNumThreads(1)
    paths = resolve_pairs("dev")
    if limit:
        paths = paths[:limit]
    examples = [(ip.name, *load_pair(ip, mp)) for ip, mp in paths]
    if not examples:
        raise ValueError("No development images")
    sample = examples[: min(20, len(examples))]
    reference = pipeline_config("C")
    log = []
    stamp = datetime.now(timezone.utc).isoformat()
    run_prefix = uuid.uuid4().hex[:8]
    figures = out / "figures"
    candidates = []

    def record(
        stage, method, params, values, elapsed, n, seed=SEED, metric="IoU", pipeline="C"
    ):
        """Record provenance, parameter choice, mean/std, and elapsed time."""
        mean, std = float(np.mean(values)), float(np.std(values))
        row = {
            "run_id": f"{run_prefix}-{len(log) + 1:03d}",
            "date": stamp,
            "author": author,
            "pipeline": pipeline,
            "stage": stage,
            "method": method,
            "params": json.dumps(params, sort_keys=True),
            "seed": seed,
            "n": n,
            "time_s": elapsed,
            "metric": metric,
            "mean": mean,
            "std": std,
            "dev_iou": mean if metric == "IoU" else "",
        }
        log.append(row)
        print(f"{stage:15} {method:24} {metric} {mean:.4f} ± {std:.4f}", flush=True)
        return mean

    def compare(stage, method, params, fn, data=examples, seed=SEED, pipeline="C"):
        t0 = perf_counter()
        values = [iou(fn(g, i), m) for i, (_, g, m) in enumerate(data)]
        return record(
            stage,
            method,
            params,
            values,
            perf_counter() - t0,
            len(data),
            seed,
            pipeline=pipeline,
        )

    def candidate(stage, method, name, cfg):
        score = compare(stage, method, cfg, lambda g, _: run(g, name, cfg), pipeline=name)
        candidates.append((score, name, cfg, method))
        return score

    def tuning():
        for name in NAMES:
            cfg = pipeline_config(name)
            if name.startswith("baseline"):
                compare("baseline", name, {}, lambda g, _, n=name: run(g, n), pipeline=name)
            else:
                candidate("architecture", name, name, cfg)
        # All variants change exactly one factor relative to C reference.
        for key, values in (
            ("med_k", (3, 5, 7)),
            ("threshold", ("global", "otsu", "adaptive")),
            ("close_size", (3, 5, 7)),
            ("close_shape", ("rect", "ellipse")),
            ("min_area", (10, 25, 50, 100)),
            ("bh_size", (9, 15, 25)),
            ("enhancement", ("none", "stretch", "clahe")),
            ("smoothing", ("none", "mean", "gaussian", "median", "frequency")),
            ("morphology", (False, True)),
            ("fill_holes", (False, True)),
            ("black_hat", (False, True)),
        ):
            for value in values:
                cfg = {**reference, key: value}
                candidate("one_factor", f"{key}={value}", "C", cfg)
        # Cutoff sweep uses fixed frequency-filter reference.
        base = {**reference, "smoothing": "frequency"}
        for cutoff in (20, 40, 80):
            candidate("cutoff", f"D0={cutoff}", "C", {**base, "cutoff": cutoff})
        # Equivalent pair with same inputs and salt/pepper corruption.
        for smoothing in ("mean", "median"):
            cfg = {**reference, "smoothing": smoothing}
            compare(
                "ablation_noise",
                smoothing,
                cfg,
                lambda g, i: run(add_salt_pepper(g, 0.05, SEED + i), "C", cfg),
            )
        # Isolate erosion/dilation/opening/closing on the same thresholded response.
        for operation in ("erosion", "dilation", "opening", "closing"):
            op = {
                "erosion": cv2.MORPH_ERODE,
                "dilation": cv2.MORPH_DILATE,
                "opening": cv2.MORPH_OPEN,
                "closing": cv2.MORPH_CLOSE,
            }[operation]
            base = {**reference, "morphology": False}
            compare(
                "morphology",
                operation,
                {"shape": "rect", "size": 3},
                lambda g, _: cv2.morphologyEx(run(g, "C", base), op, morph.make_se("rect", 3)),
                data=sample,
            )
        # Four explicit controlled ablations already covered by one-factor comparisons:
        # enhancement, smoothing (spatial/frequency), morphology, and hole filling.
        selected = max(candidates, key=lambda item: item[0])
        best, name, cfg, method = selected
        aggregate = []
        # Independent sample seed across images, identical across methods.
        for noise, levels in (("gaussian", (10, 20, 40)), ("salt_pepper", (0.01, 0.05, 0.10))):
            for level in levels:
                means = []
                for seed in (7, 42, 123):

                    def noisy(g, i):
                        s = np.random.SeedSequence([seed, i]).generate_state(1)[0]
                        return (
                            add_gaussian_noise(g, level, s)
                            if noise == "gaussian"
                            else add_salt_pepper(g, level, s)
                        )

                    means.append(
                        compare(
                            "robustness",
                            noise,
                            {"level": level, **cfg},
                            lambda g, i: run(noisy(g, i), name, cfg),
                            seed=seed,
                            pipeline=name,
                        )
                    )
                aggregate.append(
                    {
                        "noise": noise,
                        "level": level,
                        "seeds": "7;42;123",
                        "mean_iou": float(np.mean(means)),
                        "std_across_seed_means": float(np.std(means)),
                    }
                )
        write_csv(out / "robustness_summary.csv", aggregate)
        # Intermediates for important runs on the same DEV image.
        _, g, gt = sample[0]
        for label, n, c in (
            ("A", "A", None),
            ("B", "B", None),
            ("C", "C", reference),
            ("selected", name, cfg),
            ("without_morphology", "C", {**reference, "morphology": False}),
            ("without_enhancement", "C", {**reference, "enhancement": "none"}),
        ):
            panel(
                build_stages(g, n, c, measurement=False), gt, figures / f"{label}_stages.png"
            )
        return name, cfg

    def enhancement():
        operations = {
            "raw": lambda x: x,
            "negative": enh.image_negative,
            "log": enh.log_transform,
            "gamma_0.6": lambda x: enh.gamma_transform(x, 0.6),
            "gamma_1.6": lambda x: enh.gamma_transform(x, 1.6),
            "stretch": enh.contrast_stretch,
            "equalize": enh.histogram_equalization_numpy,
            "clahe": enh.clahe,
            "mean": enh.mean_filter,
            "gaussian": enh.gaussian_filter,
            "median": enh.median_filter,
            "laplacian_sharpen": enh.laplacian_sharpen,
            "gradient_sharpen": enh.gradient_sharpen,
        }
        _, g, _ = sample[0]
        images = []
        fig, axes = plt.subplots(4, 4, figsize=(13, 9))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (label, fn) in zip(axes.ravel(), operations.items()):
            compare(
                "enhancement",
                label,
                {"downstream": "Otsu"},
                lambda x, _: (
                    255 - segment(fn(x), "otsu")
                    if label == "negative"
                    else segment(fn(x), "otsu")
                ),
                data=sample,
            )
            im = fn(g)
            images.append((label, im))
            ax.hist(im.ravel(), bins=64, range=(0, 255), color="#1e6d80")
            ax.set_title(label)
            ax.axis("on")
        fig.tight_layout()
        figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(figures / "enhancement_histograms.png", dpi=125)
        plt.close(fig)
        render_grid(images, figures / "enhancement_comparison.png")

    def restoration():
        filters = {
            "noisy": lambda x: x,
            "mean": rest.mean_filter,
            "gaussian": lambda x: enh.gaussian_filter(x, 3),
            "median": rest.median_filter_numpy,
            "min": rest.min_filter,
            "max": rest.max_filter,
            "midpoint": rest.midpoint_filter,
            "alpha_trimmed": rest.alpha_trimmed_numpy,
        }
        # Use 256x256 copies to keep all NumPy order-statistic filters cheap.
        small = [
            cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA) for _, g, _ in sample[:5]
        ]
        for typ, levels, noise_fn in (
            ("gaussian", (10, 20, 40), add_gaussian_noise),
            ("salt_pepper", (0.01, 0.05, 0.10), add_salt_pepper),
        ):
            for level in levels:
                noisy = [noise_fn(g, level, SEED + i) for i, g in enumerate(small)]
                for label, fn in filters.items():
                    t = perf_counter()
                    restored = [fn(n) for n in noisy]
                    elapsed = perf_counter() - t
                    params = {"noise": typ, "level": level, "kernel": 3}
                    for metric, func in (("MSE", mse), ("PSNR_dB", psnr)):
                        record(
                            "restoration",
                            label,
                            params,
                            [func(a, b) for a, b in zip(restored, small)],
                            elapsed,
                            len(small),
                            metric=metric,
                            pipeline="study",
                        )
                render_grid(
                    [("reference", small[0]), ("noisy", noisy[0])]
                    + [(label, fn(noisy[0])) for label, fn in filters.items()],
                    figures / f"restoration_{typ}_{level}.png",
                )

    def frequency():
        small = [
            cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA) for _, g, _ in sample[:5]
        ]
        noisy = [add_gaussian_noise(g, 20, SEED + i) for i, g in enumerate(small)]
        masks = {
            "ideal": freq.ideal_filter,
            "butterworth": lambda shape, d: freq.butterworth_filter_numpy(shape, d, 2),
            "gaussian": freq.gaussian_filter_freq,
        }
        n = noisy[0]
        for label, fn in masks.items():
            for d in (20, 40, 80):
                mask = fn(n.shape, d)
                t = perf_counter()
                outs = [freq.apply_frequency_filter(g, mask) for g in noisy]
                record(
                    "frequency",
                    label,
                    {"D0": d, "order": 2 if label == "butterworth" else None},
                    [psnr(a, b) for a, b in zip(outs, small)],
                    perf_counter() - t,
                    len(small),
                    metric="PSNR_dB",
                    pipeline="study",
                )
                if label == "gaussian":
                    t = perf_counter()
                    spatial = [
                        cv2.GaussianBlur(g, (0, 0), 256 / (2 * np.pi * d)) for g in noisy
                    ]
                    record(
                        "frequency",
                        "spatial_gaussian",
                        {"D0_equivalent": d},
                        [psnr(a, b) for a, b in zip(spatial, small)],
                        perf_counter() - t,
                        len(small),
                        metric="PSNR_dB",
                        pipeline="study",
                    )
        edge = np.zeros(n.shape, float)
        edge[:, edge.shape[1] // 2 :] = 255
        fig, ax = plt.subplots(figsize=(8, 3))
        for label, fn in masks.items():
            h = fn(edge.shape, 20)
            filtered = np.fft.ifft2(
                np.fft.ifftshift(np.fft.fftshift(np.fft.fft2(edge)) * h)
            ).real
            overshoot = max(float(filtered.max() - 255), float(-filtered.min()), 0)
            record(
                "ringing",
                label,
                {"D0": 20},
                [overshoot],
                0,
                1,
                metric="overshoot_gray",
                pipeline="study",
            )
            ax.plot(filtered[edge.shape[0] // 2], label=label)
        ax.legend()
        ax.set_ylabel("Gray level (unclipped)")
        ax.set_xlabel("Column")
        fig.tight_layout()
        figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(figures / "ringing.png", dpi=125)
        plt.close(fig)
        mask = masks["butterworth"](n.shape, 40)
        smooth = freq.apply_frequency_filter(n, mask)
        a, _ = freq.compute_spectrum(n)
        b, _ = freq.compute_spectrum(smooth)
        fig, ax = plt.subplots(1, 4, figsize=(12, 3))
        for axis, im, title in zip(
            ax, [n, a, smooth, b], ["Noisy", "Spectrum before", "Filtered", "Spectrum after"]
        ):
            axis.imshow(im, cmap="gray")
            axis.set_title(title)
            axis.axis("off")
        fig.tight_layout()
        figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(figures / "frequency_spectrum.png", dpi=150)
        plt.close(fig)

    def segmentation():
        for method in (
            "global",
            "otsu",
            "adaptive",
            "roberts",
            "prewitt",
            "sobel",
            "laplacian",
            "log",
            "line",
        ):
            compare(
                "segmentation",
                method,
                {},
                lambda x, _: segment(x, method),
                data=sample,
                pipeline="study",
            )
        _, g, gt = sample[0]
        render_grid(
            [("input", g), ("ground truth", gt)]
            + [
                (method, segment(g, method))
                for method in (
                    "global",
                    "otsu",
                    "adaptive",
                    "roberts",
                    "prewitt",
                    "sobel",
                    "laplacian",
                    "log",
                    "line",
                )
            ],
            figures / "segmentation_methods.png",
        )

    def analysis():
        from src.data import load_image

        rows = []
        for ip, mp in paths[: len(sample)]:
            raw = load_image(ip)
            g, m = load_pair(ip, mp)
            bg = cv2.GaussianBlur(g, (51, 51), 0)
            residual = g.astype(float) - cv2.GaussianBlur(g, (5, 5), 1).astype(float)
            rows.append(
                {
                    "image": ip.name,
                    "width": raw.shape[1],
                    "height": raw.shape[0],
                    "dtype": str(raw.dtype),
                    "minimum": int(raw.min()),
                    "maximum": int(raw.max()),
                    "crack_pct": float((m != 0).mean() * 100),
                    "illumination_range": int(bg.max()) - int(bg.min()),
                    "texture_residual_std": float(residual.std()),
                }
            )
        write_csv(out / "image_analysis.csv", rows)
        index = max(range(len(rows)), key=lambda i: rows[i]["illumination_range"])
        _, g, m = sample[index]
        _, easy, easy_mask = sample[
            min(range(len(rows)), key=lambda i: rows[i]["illumination_range"])
        ]
        render_grid(
            [
                ("Lower illumination range", easy),
                ("Higher illumination range", g),
                ("Illumination estimate", cv2.GaussianBlur(g, (51, 51), 0)),
                ("Ground truth", m),
            ],
            figures / "image_analysis.png",
        )
        fig, axes = plt.subplots(2, 3, figsize=(11, 6))
        for r, (label, im, mk) in enumerate(
            [
                ("Lower illumination variation", easy, easy_mask),
                ("Higher illumination variation", g, m),
            ]
        ):
            axes[r, 0].imshow(im, cmap="gray", vmin=0, vmax=255)
            axes[r, 0].set_title(label)
            axes[r, 0].axis("off")
            axes[r, 1].hist(
                im[mk == 0], bins=64, range=(0, 255), alpha=0.6, label="Background"
            )
            axes[r, 1].hist(im[mk > 0], bins=64, range=(0, 255), alpha=0.6, label="Crack")
            axes[r, 1].set_yscale("log")
            axes[r, 1].legend(fontsize=8)
            spectrum, _ = freq.compute_spectrum(im)
            axes[r, 2].imshow(spectrum, cmap="magma")
            axes[r, 2].set_title("Centered log spectrum")
            axes[r, 2].axis("off")
        fig.tight_layout()
        figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(figures / "analysis_hist_spectrum.png", dpi=140)
        plt.close(fig)

        variants = []
        images = [("Reference 512", g), ("Reference mask", m)]
        for size in (512, 256, 128, 64, 32):
            reduced = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
            pred = run(reduced, "A")
            pred = cv2.resize(pred, SIZE, interpolation=cv2.INTER_NEAREST)
            score = float(iou(pred, m))
            variants.append({"factor": "resolution", "setting": size, "iou": score})
            images.append((f"{size}px, IoU {score:.3f}", reduced))
        for levels in (256, 64, 16, 8, 4, 2):
            quant = np.rint(
                np.rint(g.astype(float) * (levels - 1) / 255) * 255 / (levels - 1)
            ).astype(np.uint8)
            score = float(iou(run(quant, "A"), m))
            variants.append({"factor": "gray_levels", "setting": levels, "iou": score})
            images.append((f"{levels} levels, IoU {score:.3f}", quant))
        write_csv(out / "resolution_study.csv", variants)
        render_grid(images, figures / "resolution_study.png")
        for v in variants:
            record(
                "resolution",
                v["factor"],
                {"setting": v["setting"]},
                [v["iou"]],
                0,
                1,
                pipeline="A",
            )

    def bonus(name, cfg):
        rows = []
        for filename, g, gt in sample:
            mask = run(g, name, cfg)
            t = perf_counter()
            payload = encode(mask)
            recovered = decode(payload)
            elapsed = perf_counter() - t
            assert np.array_equal(mask, recovered)
            rows.append(
                {
                    "image": filename,
                    "raw_bytes": mask.nbytes,
                    "packed_bit_bytes": (mask.size + 7) // 8,
                    "rle_bytes": len(payload),
                    "rle_ratio_raw": mask.nbytes / len(payload),
                    "rle_ratio_packed": ((mask.size + 7) // 8) / len(payload),
                    "seconds": elapsed,
                }
            )
        write_csv(out / "compression.csv", rows)
        # Actual timings for matching implementations, not a claimed speedup.
        mask = run(sample[0][1], name, cfg)
        t = perf_counter()
        a = morph.remove_small_objects_numpy(mask, 50, connectivity=2)
        old = perf_counter() - t
        t = perf_counter()
        b = fast_remove_small(mask, 50)
        new = perf_counter() - t
        assert np.array_equal(a, b)
        write_csv(
            out / "speed_benchmark.csv",
            [
                {
                    "operation": "remove_small_objects",
                    "numpy_seconds": old,
                    "opencv_seconds": new,
                    "speedup": old / max(new, 1e-12),
                    "array_equal": True,
                }
            ],
        )

    name, cfg = "C", reference
    if study in ("all", "analysis"):
        analysis()
    if study in ("all", "tuning"):
        name, cfg = tuning()
    if study in ("all", "enhancement"):
        enhancement()
    if study in ("all", "restoration"):
        restoration()
    if study in ("all", "frequency"):
        frequency()
    if study in ("all", "segmentation"):
        segmentation()
    if study == "all":
        bonus(name, cfg)
    # One append-only log retains previous study runs, with unambiguous run IDs.
    log_path = out / "experiments.csv"
    if log_path.exists():
        import csv

        with log_path.open(newline="", encoding="utf-8") as f:
            previous = list(csv.DictReader(f))
        log = previous + log
    write_csv(log_path, log)
    if freeze and not limit and study == "all":
        best, name, cfg, method = max(candidates, key=lambda item: item[0])
        config = {
            "pipeline": name,
            "status": "frozen",
            "dev_iou": float(best),
            "selection": method,
            "run_id": run_prefix,
            "parameters": cfg,
        }
        (CONFIGS / "final.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Saved {log_path}. DEV-only study; test pixels untouched.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=EXP)
    p.add_argument("--limit", type=int, help="Smoke test only; never freezes final config")
    p.add_argument("--author", default="team")
    p.add_argument(
        "--study",
        choices=(
            "all",
            "analysis",
            "tuning",
            "enhancement",
            "restoration",
            "frequency",
            "segmentation",
        ),
        default="all",
    )
    p.add_argument("--no-freeze", action="store_true")
    a = p.parse_args()
    run_suite(a.out, a.limit, a.author, a.study, not a.no_freeze)
