"""
Hand-checked tests for the morphology module (M5).
Every NumPy implementation is compared against the library version.
"""
import warnings
import numpy as np
import cv2
import sys
sys.path.insert(0, "src")
from morphology import (erode_numpy, dilate_numpy, opening, closing,
                        connected_components, remove_small_objects_numpy,
                        hole_filling, measure_objects, crack_measurement,
                        make_se)


def _rand_img(seed, shape=(40, 50), p=0.4):
    rng = np.random.RandomState(seed)
    return (rng.rand(*shape) < p).astype(np.uint8) * 255


def _skimage_remove_small(img_bool, min_area, connectivity):
    """Works with old (min_size) and new (max_size) skimage."""
    from skimage.morphology import remove_small_objects
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return remove_small_objects(img_bool, max_size=min_area - 1,
                                        connectivity=connectivity)
        except TypeError:
            return remove_small_objects(img_bool, min_size=min_area,
                                        connectivity=connectivity)


# ---------------- hand-worked examples ----------------
def test_erode_hand_example():
    patch = np.array([[0, 0, 0, 0, 0],
                      [0, 1, 1, 1, 0],
                      [0, 1, 1, 1, 0],
                      [0, 1, 1, 1, 0],
                      [0, 0, 0, 0, 0]], dtype=np.uint8) * 255
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[2, 2] = 255  # only centre has all 9 neighbours = 1
    se = np.ones((3, 3), np.uint8)
    assert np.array_equal(erode_numpy(patch, se), expected)
    assert np.array_equal(cv2.erode(patch, se), expected)
    print("test_erode_hand_example PASSED")


def test_dilate_hand_example():
    patch = np.zeros((5, 5), dtype=np.uint8)
    patch[2, 2] = 255
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[1:4, 1:4] = 255  # single pixel grows into the 3x3 SE
    se = np.ones((3, 3), np.uint8)
    assert np.array_equal(dilate_numpy(patch, se), expected)
    assert np.array_equal(cv2.dilate(patch, se), expected)
    print("test_dilate_hand_example PASSED")


def test_closing_bridges_gap():
    # A horizontal crack with a 1-pixel gap.
    img = np.zeros((5, 9), dtype=np.uint8)
    img[2, 0:4] = 255
    img[2, 5:9] = 255
    se = make_se("hline", 3)
    out = closing(img, se)
    assert out[2, 4] == 255, "closing should bridge the 1-pixel gap"
    print("test_closing_bridges_gap PASSED")


# ---------------- match OpenCV ----------------
def test_erode_dilate_match_opencv():
    shapes = [make_se("rect", 3), make_se("rect", 5),
              make_se("ellipse", 7), make_se("cross", 5),
              make_se("hline", 5), make_se("vline", 7),
              np.ones((4, 4), np.uint8),                 # even size
              np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0]], np.uint8)]
    for seed in range(5):
        img = _rand_img(seed)
        for se in shapes:
            assert np.array_equal(erode_numpy(img, se),
                                  cv2.erode(img, se)), \
                f"erode mismatch seed={seed} se={se.shape}"
            assert np.array_equal(dilate_numpy(img, se),
                                  cv2.dilate(img, se)), \
                f"dilate mismatch seed={seed} se={se.shape}"
    print("test_erode_dilate_match_opencv PASSED")


def test_open_close_match_opencv():
    for seed in range(5):
        img = _rand_img(seed)
        for se in (make_se("rect", 3), make_se("ellipse", 7),
                   make_se("hline", 9)):
            assert np.array_equal(
                opening(img, se),
                cv2.morphologyEx(img, cv2.MORPH_OPEN, se))
            assert np.array_equal(
                closing(img, se),
                cv2.morphologyEx(img, cv2.MORPH_CLOSE, se))
    print("test_open_close_match_opencv PASSED")


def test_bool_in_bool_out():
    img = _rand_img(1) > 0
    se = make_se("rect", 3)
    assert erode_numpy(img, se).dtype == bool
    assert dilate_numpy(img, se).dtype == bool
    print("test_bool_in_bool_out PASSED")


# ---------------- connected components / small objects ----------------
def test_connected_components_match_skimage():
    from skimage.measure import label
    for seed in range(5):
        img = _rand_img(seed, p=0.3) > 0
        for conn in (1, 2):
            mine, n = connected_components(img, conn)
            ref, n_ref = label(img, connectivity=conn, return_num=True)
            assert n == n_ref
            assert np.array_equal(mine, ref)
    print("test_connected_components_match_skimage PASSED")


def test_remove_small_objects_hand_example():
    img = np.zeros((6, 6), dtype=np.uint8)
    img[0:2, 0:2] = 255   # area 4  (kept when min_area=4)
    img[4, 4] = 255       # area 1  (removed)
    img[3, 0:3] = 255     # area 3  (removed)
    out = remove_small_objects_numpy(img, min_area=4)
    expected = np.zeros((6, 6), dtype=np.uint8)
    expected[0:2, 0:2] = 255
    assert np.array_equal(out, expected)
    print("test_remove_small_objects_hand_example PASSED")


def test_remove_small_objects_match_skimage():
    for seed in range(5):
        img = _rand_img(seed, p=0.3)
        for min_area in (1, 5, 20, 50):
            for conn in (1, 2):
                mine = remove_small_objects_numpy(img, min_area, conn) > 0
                ref = _skimage_remove_small(img > 0, min_area, conn)
                assert np.array_equal(mine, ref), \
                    f"seed={seed} min_area={min_area} conn={conn}"
    print("test_remove_small_objects_match_skimage PASSED")


# ---------------- hole filling / measurement ----------------
def test_hole_filling_match_scipy():
    from scipy.ndimage import binary_fill_holes
    img = np.zeros((9, 9), dtype=np.uint8)
    img[1:8, 1:8] = 255
    img[3:5, 3:5] = 0          # a hole inside
    img[0, 4] = 0
    out = hole_filling(img) > 0
    assert out[3:5, 3:5].all(), "inner hole must be filled"
    assert np.array_equal(out, binary_fill_holes(img > 0))
    for seed in range(5):
        r = _rand_img(seed, p=0.6)
        assert np.array_equal(hole_filling(r) > 0,
                              binary_fill_holes(r > 0))
    print("test_hole_filling_match_scipy PASSED")


def test_measure_objects():
    from skimage.measure import regionprops
    img = _rand_img(3, p=0.25) > 0
    labels, n = connected_components(img, 1)
    m = measure_objects(labels)
    props = regionprops(labels)
    assert m["count"] == n == len(props)
    assert [p.area for p in props] == list(m["areas"])
    assert [p.bbox for p in props] == [tuple(b) for b in m["bboxes"]]
    empty = measure_objects(np.zeros((4, 4), dtype=np.int32))
    assert empty["count"] == 0
    print("test_measure_objects PASSED")


def test_crack_measurement():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[0, 0:5] = 255          # object 1 (5 px)
    mask[5:7, 5:7] = 255        # object 2 (4 px) -> 9 px of 100
    r = crack_measurement(mask)
    assert r["crack_pixels"] == 9
    assert r["area_ratio_percent"] == 9.0
    assert r["num_cracks"] == 2
    print("test_crack_measurement PASSED")


if __name__ == "__main__":
    test_erode_hand_example()
    test_dilate_hand_example()
    test_closing_bridges_gap()
    test_erode_dilate_match_opencv()
    test_open_close_match_opencv()
    test_bool_in_bool_out()
    test_connected_components_match_skimage()
    test_remove_small_objects_hand_example()
    test_remove_small_objects_match_skimage()
    test_hole_filling_match_scipy()
    test_measure_objects()
    test_crack_measurement()
    print("\nAll morphology tests PASSED!")