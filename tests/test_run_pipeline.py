import sys

import numpy as np
import cv2

sys.path.insert(0, "src")
from pipeline import pipeline_c
from run_pipeline import run_pipeline, prepare, DEFAULT_CONFIG


def synthetic_image(seed=0, shape=(300, 400)):
    rng = np.random.RandomState(seed)
    h, w = shape
    gradient = np.linspace(150, 210, w)[None, :].repeat(h, axis=0)
    img = gradient + rng.normal(0, 6, shape)
    cv2.line(img, (20, 40), (w - 30, h - 50), 40, 2)
    cv2.line(img, (60, h - 20), (w - 80, 30), 50, 1)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_stage_chain_matches_pipeline_c():
    gray = cv2.resize(synthetic_image(), (512, 512))
    ref = pipeline_c(gray, dict(DEFAULT_CONFIG))
    result = run_pipeline(gray, config=dict(DEFAULT_CONFIG), name="C")
    assert np.array_equal(result["mask"], ref)
    print("test_stage_chain_matches_pipeline_c PASSED")


def test_outputs_and_timings():
    result = run_pipeline(synthetic_image(), config=dict(DEFAULT_CONFIG), name="C")
    expected = ["input", "clahe", "black_hat", "median", "threshold",
                "closing", "remove_small", "fill_holes"]
    assert list(result["stages"].keys()) == expected
    assert set(result["timings"].keys()) == set(expected[1:])
    assert result["mask"].shape == (512, 512)
    assert set(np.unique(result["mask"])).issubset({0, 255})
    m = result["measurement"]
    assert 0.0 <= m["area_ratio_percent"] <= 100.0
    assert result["total_time"] > 0
    print("test_outputs_and_timings PASSED")


def test_accepts_rgb_array_and_gray():
    gray = synthetic_image()
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    a = prepare(gray)
    b = prepare(rgb)
    assert a.shape == b.shape == (512, 512)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1
    print("test_accepts_rgb_array_and_gray PASSED")


if __name__ == "__main__":
    test_stage_chain_matches_pipeline_c()
    test_outputs_and_timings()
    test_accepts_rgb_array_and_gray()
    print("\nAll run_pipeline tests PASSED!")

