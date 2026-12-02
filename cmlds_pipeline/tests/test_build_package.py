import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "build_package", Path(__file__).resolve().parents[1] / "scripts" / "build_package.py")
bp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bp)


def test_hayashi_borders():
    assert [bp.hayashi_label(c) for c in (1, 5, 6, 20, 21, 50, 51, 65)] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_letterbox_circle_transform_landscape():
    # 2000x1000 -> scale 0.256, tinggi 256, offset_y 128
    scale, off_x, off_y, rw, rh = bp.letterbox_params(2000, 1000)
    assert abs(scale - 0.256) < 1e-9 and (rw, rh) == (512, 256) and (off_x, off_y) == (0, 128)
    (cx, cy, r), = bp.circles_to_letterbox([(1000.0, 500.0, 50.0)], 2000, 1000)
    assert abs(cx - 0.5) < 1e-6 and abs(cy - 0.5) < 1e-6 and abs(r - 50 * 0.256 / 512) < 1e-9


def test_morph_features_known_square():
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[100:200, 100:200] = 255
    mask[300:320, 400:420] = 255
    f = bp.morph_features(mask)
    assert f["morph_components"] == 2
    assert abs(f["morph_area"] - (100 * 100 + 20 * 20) / 512 ** 2) < 1e-6
    assert 0 < f["morph_spread"] < 0.5


def test_groups_share_fold_and_exceptions_are_logged():
    names = ["a", "b", "c", "d", "e"]
    labels = {"a": 0, "b": 0, "c": 3, "d": 3, "e": 1}
    official = {"a": {0}, "b": {2}, "c": set(), "d": {1, 3}, "e": {4}}
    groups = {"a": "g_a", "b": "g_a", "c": "s_c", "d": "s_d", "e": "s_e"}
    folds, status, exceptions = bp.assign_folds(names, labels, official, groups, seed=1)
    assert folds["a"] == folds["b"]            # grup duplikat satu fold
    assert folds["d"] in {1, 3}                 # tumpang tindih -> salah satu kandidat
    assert status["c"] == "missing_assigned" and status["d"] == "overlap_resolved"
    assert folds["e"] == 4 and status["e"] == "official"
    assert {e["reason"] for e in exceptions} >= {"tanpa fold resmi", "tumpang tindih fold resmi"}
    assert folds["c"] != folds["d"]             # dua citra L3 disebar bila memungkinkan
