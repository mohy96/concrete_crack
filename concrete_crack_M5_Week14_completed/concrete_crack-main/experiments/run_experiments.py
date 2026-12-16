import sys, os, time, csv, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import cv2
from data import load_image, load_mask, load_split, add_gaussian_noise, add_salt_pepper
from metrics import iou
from pipeline import pipeline_a, pipeline_b, pipeline_c, baseline_trivial, baseline_simple
from segmentation import threshold_on_response

SPLIT_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "splits.json")
CSV_PATH = os.path.join(os.path.dirname(__file__), "experiments.csv")
SEED = 42


def load_dev_set():
    split = load_split(SPLIT_PATH)
    base = os.path.join(os.path.dirname(__file__), "..")
    pairs = []
    for entry in split["dev"]:
        img_rel, mask_rel = entry[0], entry[1]
        ip = os.path.join(base, img_rel.replace("\\", "/"))
        mp = os.path.join(base, mask_rel.replace("\\", "/"))
        if not os.path.exists(ip) or not os.path.exists(mp):
            continue
        pairs.append((ip, mp))
    return pairs


def eval_pipeline(pairs, fn, config=None, max_imgs=None):
    scores = []
    t0 = time.time()
    for i, (ip, mp) in enumerate(pairs):
        if max_imgs and i >= max_imgs:
            break
        gray = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
        gray = cv2.resize(gray, (512, 512))
        mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (512, 512))
        mask = (mask > 127).astype(np.uint8) * 255
        if config is not None:
            pred = fn(gray, config)
        else:
            pred = fn(gray)
        scores.append(iou(pred, mask))
    elapsed = time.time() - t0
    return np.array(scores), elapsed


def log_row(writer, run_id, author, pipeline, stage, method, params, seed, time_s, dev_iou):
    writer.writerow([run_id, time.strftime("%Y-%m-%d"), author, pipeline,
                     stage, method, params, seed, f"{time_s:.3f}", f"{dev_iou:.4f}"])


def main():
    pairs = load_dev_set()
    if not pairs:
        print("No images found. Set DATA_ROOT or check paths in splits.json")
        return
    print(f"Loaded {len(pairs)} dev images")

    f = open(CSV_PATH, "a", newline="")
    writer = csv.writer(f)
    run_num = [100]

    def nxt():
        run_num[0] += 1
        return f"{run_num[0]:03d}"

    print("\n=== BASELINES ===")
    scores_bt, t = eval_pipeline(pairs, baseline_trivial)
    log_row(writer, nxt(), "M1", "baseline_trivial", "full", "global_127", "T=127", SEED, t, scores_bt.mean())
    print(f"  trivial: IoU={scores_bt.mean():.4f} ± {scores_bt.std():.4f}")

    scores_bs, t = eval_pipeline(pairs, baseline_simple)
    log_row(writer, nxt(), "M1", "baseline_simple", "full", "otsu_opening", "k=3", SEED, t, scores_bs.mean())
    print(f"  simple:  IoU={scores_bs.mean():.4f} ± {scores_bs.std():.4f}")

    print("\n=== PIPELINE A (default) ===")
    scores_a, t = eval_pipeline(pairs, pipeline_a)
    log_row(writer, nxt(), "M1", "A", "full", "clahe_otsu_opening", "default", SEED, t, scores_a.mean())
    print(f"  A: IoU={scores_a.mean():.4f} ± {scores_a.std():.4f}")

    print("\n=== PIPELINE B (default) ===")
    scores_b, t = eval_pipeline(pairs, pipeline_b)
    log_row(writer, nxt(), "M1", "B", "full", "bh_med_adaptive_opening", "default", SEED, t, scores_b.mean())
    print(f"  B: IoU={scores_b.mean():.4f} ± {scores_b.std():.4f}")

    print("\n=== PIPELINE C (default) ===")
    scores_c, t = eval_pipeline(pairs, pipeline_c)
    log_row(writer, nxt(), "M1", "C", "full", "clahe_bh_med_adap_close_rm_fill", "default", SEED, t, scores_c.mean())
    print(f"  C: IoU={scores_c.mean():.4f} ± {scores_c.std():.4f}")

    print("\n=== TUNING: smoothing kernel size (Pipeline C) ===")
    for k in [3, 5, 7]:
        cfg = {"med_k": k}
        s, t = eval_pipeline(pairs, pipeline_c, cfg)
        log_row(writer, nxt(), "M1", "C", "tuning", "med_kernel", f"k={k}", SEED, t, s.mean())
        print(f"  med_k={k}: IoU={s.mean():.4f}")

    print("\n=== TUNING: threshold method (Pipeline C) ===")
    from segmentation import segment, global_threshold, otsu_segment, adaptive_segment
    from enhancement import clahe, black_hat, median_filter
    from morphology import closing, remove_small_objects_numpy, hole_filling, make_se

    def pipeline_c_with_seg(gray, seg_method, seg_kw=None):
        enhanced = clahe(gray)
        bh = black_hat(enhanced, se_size=15)
        smoothed = median_filter(bh, ksize=5)
        if seg_method == "threshold_on_response":
            binary = threshold_on_response(smoothed)
        else:
            binary = segment(smoothed, method=seg_method, **(seg_kw or {}))
        se_close = make_se("ellipse", 7)
        closed = closing(binary, se_close)
        no_small = remove_small_objects_numpy(closed, min_area=50)
        return hole_filling(no_small)

    for method, kw, label in [("threshold_on_response", {}, "otsu_on_response"),
                               ("adaptive", {"block": 101, "C": 40}, "adaptive_101_40"),
                               ("adaptive", {"block": 151, "C": 40}, "adaptive_151_40")]:
        scores_list = []
        t0 = time.time()
        for ip, mp in pairs:
            gray = cv2.resize(cv2.imread(ip, cv2.IMREAD_GRAYSCALE), (512, 512))
            mask = cv2.resize(cv2.imread(mp, cv2.IMREAD_GRAYSCALE), (512, 512))
            mask = (mask > 127).astype(np.uint8) * 255
            pred = pipeline_c_with_seg(gray, method, kw)
            scores_list.append(iou(pred, mask))
        elapsed = time.time() - t0
        m = np.mean(scores_list)
        log_row(writer, nxt(), "M1", "C", "tuning", "threshold", f"method={label}", SEED, elapsed, m)
        print(f"  {label}: IoU={m:.4f}")

    print("\n=== TUNING: SE size (Pipeline C) ===")
    for sz in [3, 5, 7]:
        cfg = {"close_size": sz}
        s, t = eval_pipeline(pairs, pipeline_c, cfg)
        log_row(writer, nxt(), "M1", "C", "tuning", "se_size", f"close_size={sz}", SEED, t, s.mean())
        print(f"  close_size={sz}: IoU={s.mean():.4f}")

    print("\n=== TUNING: SE shape (Pipeline C) ===")
    for shape in ["rect", "ellipse"]:
        cfg = {"close_shape": shape}
        s, t = eval_pipeline(pairs, pipeline_c, cfg)
        log_row(writer, nxt(), "M1", "C", "tuning", "se_shape", f"shape={shape}", SEED, t, s.mean())
        print(f"  shape={shape}: IoU={s.mean():.4f}")

    print("\n=== ABLATION 1: with vs without enhancement ===")
    def pipe_no_enhance(gray, config=None):
        bh = black_hat(gray, se_size=15)
        smoothed = median_filter(bh, ksize=5)
        binary = threshold_on_response(smoothed)
        se_close = make_se("ellipse", 7)
        closed = closing(binary, se_close)
        no_small = remove_small_objects_numpy(closed, min_area=50)
        return hole_filling(no_small)

    s, t = eval_pipeline(pairs, pipe_no_enhance)
    log_row(writer, nxt(), "M1", "C", "ablation", "no_clahe", "skip_clahe", SEED, t, s.mean())
    print(f"  without CLAHE: IoU={s.mean():.4f}")
    s, t = eval_pipeline(pairs, pipeline_c)
    log_row(writer, nxt(), "M1", "C", "ablation", "with_clahe", "default", SEED, t, s.mean())
    print(f"  with CLAHE:    IoU={s.mean():.4f}")

    print("\n=== ABLATION 2: mean vs median under salt-and-pepper ===")
    from enhancement import mean_filter as enh_mean
    for filt_name, filt_fn in [("median", median_filter), ("mean", enh_mean)]:
        scores_list = []
        t0 = time.time()
        for ip, mp in pairs:
            gray = cv2.resize(cv2.imread(ip, cv2.IMREAD_GRAYSCALE), (512, 512))
            mask = cv2.resize(cv2.imread(mp, cv2.IMREAD_GRAYSCALE), (512, 512))
            mask = (mask > 127).astype(np.uint8) * 255
            noisy = add_salt_pepper(gray, amount=0.05, seed=SEED)
            enhanced = clahe(noisy)
            bh = black_hat(enhanced, se_size=15)
            smoothed = filt_fn(bh, ksize=5)
            binary = threshold_on_response(smoothed)
            se_close = make_se("ellipse", 7)
            closed = closing(binary, se_close)
            no_small = remove_small_objects_numpy(closed, min_area=50)
            pred = hole_filling(no_small)
            scores_list.append(iou(pred, mask))
        elapsed = time.time() - t0
        m = np.mean(scores_list)
        log_row(writer, nxt(), "M1", "C", "ablation", f"{filt_name}_sp005", f"filter={filt_name}", SEED, elapsed, m)
        print(f"  {filt_name} (SP 5%): IoU={m:.4f}")

    print("\n=== ABLATION 3: global vs otsu vs adaptive threshold ===")
    for method, kw, label in [("global", {"t": 127}, "global_127"),
                               ("otsu", {}, "otsu"),
                               ("adaptive", {"block": 101, "C": 40}, "adaptive")]:
        scores_list = []
        t0 = time.time()
        for ip, mp in pairs:
            gray = cv2.resize(cv2.imread(ip, cv2.IMREAD_GRAYSCALE), (512, 512))
            mask = cv2.resize(cv2.imread(mp, cv2.IMREAD_GRAYSCALE), (512, 512))
            mask = (mask > 127).astype(np.uint8) * 255
            pred = pipeline_c_with_seg(gray, method, kw)
            scores_list.append(iou(pred, mask))
        elapsed = time.time() - t0
        m = np.mean(scores_list)
        log_row(writer, nxt(), "M1", "C", "ablation", f"thresh_{label}", f"method={label}", SEED, elapsed, m)
        print(f"  {label}: IoU={m:.4f}")

    print("\n=== ABLATION 4: with vs without morphology ===")
    def pipe_no_morph(gray, config=None):
        enhanced = clahe(gray)
        bh = black_hat(enhanced, se_size=15)
        smoothed = median_filter(bh, ksize=5)
        return threshold_on_response(smoothed)

    s, t = eval_pipeline(pairs, pipe_no_morph)
    log_row(writer, nxt(), "M1", "C", "ablation", "no_morphology", "skip_morph", SEED, t, s.mean())
    print(f"  without morph: IoU={s.mean():.4f}")
    s, t = eval_pipeline(pairs, pipeline_c)
    log_row(writer, nxt(), "M1", "C", "ablation", "with_morphology", "default", SEED, t, s.mean())
    print(f"  with morph:    IoU={s.mean():.4f}")

    print("\n=== FINAL PIPELINE C: 3 noise levels × 3 seeds ===")
    noise_levels = [("clean", 0), ("gauss_15", 15), ("gauss_30", 30)]
    seeds = [42, 123, 7]
    for noise_name, sigma in noise_levels:
        for seed in seeds:
            scores_list = []
            t0 = time.time()
            for ip, mp in pairs:
                gray = cv2.resize(cv2.imread(ip, cv2.IMREAD_GRAYSCALE), (512, 512))
                mask = cv2.resize(cv2.imread(mp, cv2.IMREAD_GRAYSCALE), (512, 512))
                mask = (mask > 127).astype(np.uint8) * 255
                if sigma > 0:
                    gray = add_gaussian_noise(gray, sigma=sigma, seed=seed)
                pred = pipeline_c(gray)
                scores_list.append(iou(pred, mask))
            elapsed = time.time() - t0
            m = np.mean(scores_list)
            std = np.std(scores_list)
            log_row(writer, nxt(), "M1", "C", "robustness",
                    f"{noise_name}_s{seed}", f"sigma={sigma};seed={seed}", seed, elapsed, m)
            print(f"  {noise_name} seed={seed}: IoU={m:.4f} ± {std:.4f}")

    f.close()
    print(f"\nAll results appended to {CSV_PATH}")


if __name__ == "__main__":
    main()
