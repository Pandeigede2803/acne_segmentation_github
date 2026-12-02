import argparse
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

SPEC = importlib.util.spec_from_file_location(
    "train_cmlds", Path(__file__).resolve().parents[1] / "scripts" / "train_cmlds.py")
tc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tc)

ARGS = argparse.Namespace(sigma=3.0, sigma_min=1.5, sigma_max=6.0, lam=0.5, eps_min=0.6)
STATS = {"mean": np.zeros(3), "std": np.ones(3)}


def _raster(circles, size):
    image = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(image)
    for cx, cy, r in circles:
        draw.ellipse([(cx - r) * size, (cy - r) * size, (cx + r) * size, (cy + r) * size], fill=255)
    return np.asarray(image) > 127


def test_affine_moves_mask_and_circles_together():
    size = 128
    circles = np.array([[0.3, 0.4, 0.08], [0.7, 0.6, 0.1]], dtype=np.float32)
    mask = Image.fromarray((_raster(circles, size) * 255).astype(np.uint8))
    image = Image.new("RGB", (size, size))
    for flip in (False, True):
        matrix = tc.build_matrix(flip, math.radians(12), 1.1, 4.0, -3.0, size)
        moved, visible = tc.transform_circles(circles, matrix, size)
        _, warped = tc.apply_affine(image, mask, matrix, size)
        warped = np.asarray(warped) > 127
        expected = _raster(moved, size)
        iou = (warped & expected).sum() / max(1, (warped | expected).sum())
        assert visible == 1.0 and iou > 0.9, (flip, iou)


def test_circle_leaving_image_is_not_counted():
    circles = np.array([[0.05, 0.5, 0.03], [0.5, 0.5, 0.03]], dtype=np.float32)
    matrix = tc.build_matrix(False, 0.0, 1.0, 40.0, 0.0, 128)  # geser kanan ~0.31
    moved, visible = tc.transform_circles(circles, matrix, 128)
    assert len(moved) == 2 and visible == 1.0
    matrix = tc.build_matrix(False, 0.0, 1.0, -30.0, 0.0, 128)  # lingkaran pertama keluar
    moved, visible = tc.transform_circles(circles, matrix, 128)
    assert len(moved) == 1 and abs(visible - 0.5) < 1e-9


def test_targets_are_distributions_and_cm_lds_changes_sigma():
    base = {"label": 1, "count": 19, "censored": 0, "area": 0.01, "comps": 12.0, "spread": 0.1}
    a = tc.make_target4(base, "lds_count", STATS, ARGS)
    for mode in ("onehot", "lds_count", "cm_lds"):
        t = tc.make_target4(base, mode, STATS, ARGS)
        assert abs(t.sum() - 1.0) < 1e-5 and t.min() >= 0
    dense = {**base, "area": 0.3, "comps": 300.0, "spread": 0.4}
    sparse = {**base, "area": 0.0005, "comps": 1.0, "spread": 0.01}
    # count 19 dekat batas 20: sigma lebih besar -> massa ke kelas 2 lebih banyak
    assert tc.make_target4(dense, "cm_lds", STATS, ARGS)[2] > tc.make_target4(sparse, "cm_lds", STATS, ARGS)[2]
    assert np.allclose(a, tc.make_target4(base, "lds_count", STATS, ARGS))


def test_level3_target_uses_fixed_count_not_random():
    l3 = {"label": 3, "count": 52, "censored": 1, "area": 0.1, "comps": 50.0, "spread": 0.2}
    other = {**l3, "count": 64}
    assert np.allclose(tc.make_target4(l3, "lds_count", STATS, ARGS), tc.make_target4(other, "lds_count", STATS, ARGS))
    assert tc.make_target4(l3, "lds_count", STATS, ARGS).argmax() == 3


def test_count_loss_censored_uses_hinge():
    count_log = torch.tensor([math.log1p(60.0), math.log1p(40.0)])
    target = torch.tensor([math.log1p(10.0), math.log1p(10.0)])
    censored = torch.tensor([1.0, 1.0])
    loss_ok = tc.count_loss(count_log[:1], target[:1], censored[:1])
    loss_bad = tc.count_loss(count_log[1:], target[1:], censored[1:])
    assert loss_ok.item() == 0.0 and loss_bad.item() > 0.0
    regular = tc.count_loss(count_log[:1], target[:1], torch.tensor([0.0]))
    assert regular.item() > 0.0


def test_inner_split_keeps_groups_together():
    rows = [{"group": f"g{i // 2}", "label": i % 4, "filename": str(i)} for i in range(60)]
    train, val = tc.inner_split(rows, 0.2, seed=1)
    assert {r["group"] for r in train}.isdisjoint({r["group"] for r in val})
    assert tc.inner_split(rows, 0.0, 1) == (rows, [])


def test_metrics_perfect_and_off_by_one():
    m = tc.classification_metrics([0, 1, 2, 3], [0, 1, 2, 3])
    assert m["accuracy"] == 1.0 and m["qwk"] == 1.0 and m["macro_f1"] == 1.0
    m = tc.classification_metrics([3, 3, 0, 1], [2, 2, 0, 1])
    assert m["adjacent_accuracy"] == 1.0 and m["recall"][3] == 0.0


def test_valid_mask_warps_with_image_and_loss_ignores_invalid():
    size = 96
    valid = Image.new("L", (size, size), 0)
    ImageDraw.Draw(valid).rectangle([0, 20, size - 1, 75], fill=255)    # konten = pita tengah
    matrix = tc.build_matrix(True, math.radians(0), 1.0, 0.0, 10.0, size)  # geser turun 10 px
    warped = np.asarray(tc.warp_gray(valid, matrix, size)) > 127
    assert warped[35].all() and not warped[25].any() and not warped[90].any()

    mask = torch.zeros(2, 1, 8, 8)
    logits_good = torch.full((2, 1, 8, 8), -8.0)
    logits_bad_in_pad = logits_good.clone()
    logits_bad_in_pad[:, :, :, 4:] = 8.0                                   # salah total di separuh kanan
    valid_t = torch.ones(2, 1, 8, 8)
    valid_t[:, :, :, 4:] = 0.0                                              # separuh kanan = padding
    def seg(logits, v):
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, mask, reduction="none")
        return (bce * v).sum() / v.sum() + tc.dice_loss(logits, mask, v)
    assert abs(seg(logits_good, valid_t).item() - seg(logits_bad_in_pad, valid_t).item()) < 1e-6
    assert seg(logits_bad_in_pad, torch.ones_like(valid_t)).item() > seg(logits_good, torch.ones_like(valid_t)).item()


def test_dice_without_valid_is_backward_compatible():
    logits = torch.randn(3, 1, 8, 8)
    targets = (torch.rand(3, 1, 8, 8) > 0.5).float()
    assert abs(tc.dice_loss(logits, targets).item() - tc.dice_loss(logits, targets, torch.ones_like(targets)).item()) < 1e-6
