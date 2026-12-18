"""Regression and bonus tests. Synthetic fixtures are tests, not dataset evidence."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.ndimage import binary_fill_holes

from src.config import final_config, pipeline_config
from src.data import load_pair, load_split, prepare_image
from src.metrics import iou, mse
from src.morphology import hole_filling, remove_small_objects_numpy
from src.pipeline import baseline_trivial, baseline_simple, fast_remove_small, build_stages
from src.run_pipeline import run_pipeline
from src.segmentation import global_threshold, segment
from src.compression import encode, decode


def test_baseline_polarity_and_boundary():
    """A dark rectangular crack including exactly threshold 127 remains foreground."""
    g = np.full((11, 11), 220, np.uint8)
    g[3:8, 3:8] = 127
    expected = np.zeros_like(g)
    expected[3:8, 3:8] = 255
    assert np.array_equal(baseline_trivial(g), expected)
    assert np.array_equal(baseline_simple(g), expected)
    assert np.array_equal(global_threshold(g, 127), expected)


def test_nearest_mask_resize(tmp_path):
    """Masks never interpolate grayscale and native alignment is checked."""
    g = np.array([[0, 255], [255, 0]], np.uint8)
    ip, mp = tmp_path / "i.png", tmp_path / "m.png"
    cv2.imwrite(str(ip), g)
    cv2.imwrite(str(mp), g)
    _, mask = load_pair(ip, mp, (4, 4))
    assert np.array_equal(mask, np.repeat(np.repeat(g, 2, axis=0), 2, axis=1))
    cv2.imwrite(str(mp), np.zeros((3, 2), np.uint8))
    with pytest.raises(ValueError):
        load_pair(ip, mp)


def test_manifest_disjoint():
    """Original manifest membership is retained, cross-platform and disjoint."""
    split = load_split()
    assert len(split["dev"]) == 312 and len(split["test"]) == 134
    assert not (
        {Path(i).stem for i, _ in split["dev"]} & {Path(i).stem for i, _ in split["test"]}
    )


def test_duplicate_split_rejected(tmp_path):
    """Duplicate stems across partitions invalidate the manifest."""
    p = tmp_path / "split.json"
    p.write_text(
        json.dumps({"dev": [["a/i.jpg", "b/i.jpg"]], "test": [["a/i.jpg", "b/i.jpg"]]})
    )
    with pytest.raises(ValueError):
        load_split(p)


def test_equal_fast_morphology():
    """Production implementation agrees exactly with teaching implementations."""
    mask = np.random.default_rng(0).choice([0, 255], (64, 64)).astype(np.uint8)
    assert np.array_equal(
        fast_remove_small(mask, 8), remove_small_objects_numpy(mask, 8, connectivity=2)
    )
    assert np.array_equal(
        binary_fill_holes(mask != 0).astype(np.uint8) * 255, hole_filling(mask)
    )


@pytest.mark.parametrize("method", ["roberts", "prewitt", "laplacian", "line"])
def test_new_detectors(method):
    """New required edge/line methods return foreground binary masks."""
    g = np.full((32, 32), 220, np.uint8)
    g[15, :] = 10
    pred = segment(g, method)
    assert pred.shape == g.shape
    assert set(np.unique(pred)) <= {0, 255}
    assert pred.any()


def test_valid_config_and_demo_match():
    """File configuration drives the same pipeline as direct invocation."""
    name, cfg = final_config()
    x = np.full((64, 64), 200, np.uint8)
    x[15:20, 3:50] = 20
    result = run_pipeline(x, size=(64, 64))
    assert np.array_equal(result["mask"], build_stages(x, name, cfg)["mask"])
    assert result["measurement"]["total_pixels"] == x.size
    assert isinstance(result["measurement"]["objects"], list)
    with pytest.raises(ValueError):
        pipeline_config("C", {"wrong_parameter": 1})


@pytest.mark.parametrize(
    "g",
    [
        np.zeros((9, 5), np.uint8),
        np.full((3, 7), 255, np.uint8),
        np.random.default_rng(1).choice([0, 255], (20, 31)),
    ],
)
def test_rle_exact(g):
    """Every run is lossless, including constant and irregular masks."""
    assert np.array_equal(decode(encode(g)), g)


def test_rle_rejects_corrupt_payload():
    """Reject truncated binary data."""
    with pytest.raises(ValueError):
        decode(b"bad")


@pytest.mark.parametrize("metric", [mse, iou])
def test_metric_mismatches(metric):
    """Prevent accidental broadcasting."""
    with pytest.raises(ValueError):
        metric(np.zeros((3, 1)), np.zeros((3, 3)))


def test_no_float_wraparound():
    """Reject unsupported types instead of silent modulo conversion."""
    with pytest.raises(ValueError):
        prepare_image(np.full((2, 2), 300.0))
