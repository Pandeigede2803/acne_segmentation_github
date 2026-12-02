#!/usr/bin/env python3
"""Training CM-LDS (skrip BARU; skrip training lama tidak diubah).

Data   : paket dari build_package.py (manifest.csv + images/ + masks/), fold resmi NNEW.
Model  : ResNet-50 + Spatial Attention + dilated decoder (blok dipakai ulang dari
         scripts/train_proposal_hybrid_resnet50_malds.py, hanya diimpor), kepala count,
         AMFM (gating global vs morfologi dari mask PREDIKSI), count -> classifier.
Target : label distribution dari count NNEW (port Prokhorov di scripts/lds_targets.py):
           onehot    : one-hot label (baseline)
           lds_count : LDS berbasis count (A3, pembanding Prokhorov)
           cm_lds    : LDS berbasis count + sigma dimodulasi morfologi GT (A4, usulan)
         Level 3: count NNEW diundi acak 51-65 -> TERSENSOR. Target kelas memakai 58 (tetap),
         loss count memakai hinge (prediksi >= 51), bukan regresi ke nilai acak.
Augmentasi: online saja; citra, mask, dan lingkaran ditransformasi bersama (flip, rotasi,
         skala+geser, brightness/contrast/saturasi). Count regresi disesuaikan dengan
         fraksi lingkaran yang masih terlihat.
Aturan : test fold HANYA dievaluasi bila --eval-test. Count NNEW hanya target training;
         saat inferensi hanya citra yang masuk model.

Contoh (Colab, fold 0, A4):
  python train_cmlds.py --package /content/package --fold 0 --label-target cm_lds \
      --output-dir /content/drive/MyDrive/cmlds/runs/a4_f0_s42 --pretrained --amp --eval-test
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import lds_targets as lds  # noqa: E402  (port Prokhorov, hanya dibaca)
from train_proposal_hybrid_resnet50_malds import DecoderBlock, ResNetEncoder, SpatialAttention  # noqa: E402

CENSOR_COUNT = 51          # Level 3: count asli >= 51
CENSOR_TARGET_COUNT = 58   # nilai tetap untuk membentuk target kelas Level 3
LOG_CENSOR = math.log1p(CENSOR_COUNT)
LOG_COUNT_SCALE = 4.2      # ~ log1p(65), normalisasi masukan classifier
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_RGB = (124, 116, 104)  # = rata-rata ImageNet; isi padding/rotasi saat --use-valid-mask


# ------------------------------------------------------------------ data
def load_rows(package: Path) -> list[dict]:
    rows = []
    with (package / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            rows.append({
                "filename": r["filename"], "label": int(r["label_index"]), "count": int(r["nnew_count"]),
                "censored": int(r["count_censored"]), "fold": int(r["fold"]), "group": r["group_id"],
                "dup_conflict": int(r["dup_label_conflict"]),
                "image": package / r["image_path"], "mask": package / r["mask_path"],
                "circles": np.asarray(json.loads(r["circles_json"]), dtype=np.float32).reshape(-1, 3),
                "area": float(r["morph_area"]), "comps": float(r["morph_components"]),
                "spread": float(r["morph_spread"]),
                "pad": (float(r["pad_x0"]), float(r["pad_y0"]), float(r["pad_w"]), float(r["pad_h"]))
                if r.get("pad_x0") not in (None, "") else None,
            })
    return rows


def morph_stats(train_rows: list[dict]) -> dict:
    feats = np.array([[math.log(r["area"] + 1e-4), math.log1p(r["comps"]), r["spread"]] for r in train_rows])
    return {"mean": feats.mean(0), "std": feats.std(0) + 1e-6}


def morph_score(row: dict, stats: dict) -> float:
    f = np.array([math.log(row["area"] + 1e-4), math.log1p(row["comps"]), row["spread"]])
    z = float(((f - stats["mean"]) / stats["std"]).mean())
    return 1.0 / (1.0 + math.exp(-z))


def make_target4(row: dict, mode: str, stats: dict, args) -> np.ndarray:
    """Distribusi label 4 kelas dari count NNEW (+ morfologi GT untuk cm_lds)."""
    if mode == "onehot":
        target = np.zeros(4, dtype=np.float32)
        target[row["label"]] = 1.0
        return target
    count = CENSOR_TARGET_COUNT if row["censored"] else row["count"]
    index = lds.count_index(count)
    sigma = args.sigma
    if mode == "cm_lds":
        sigma = float(np.clip(args.sigma * (1.0 + args.lam * (morph_score(row, stats) - 0.5)),
                              args.sigma_min, args.sigma_max))
    distribution = lds.smooth_count_distribution(index, sigma, args.eps_min)
    target = np.asarray(lds.severity_distribution_4(distribution), dtype=np.float32)
    return target / target.sum()


def inner_split(rows: list[dict], val_fraction: float, seed: int):
    """Split dalam (grouped, stratified per label) dari baris train. val_fraction=0 -> tanpa val."""
    if val_fraction <= 0:
        return rows, []
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    by_label: dict[int, list[str]] = {}
    for gid, members in groups.items():
        by_label.setdefault(max(m["label"] for m in members), []).append(gid)
    rng = random.Random(seed)
    val_groups = set()
    for label, gids in sorted(by_label.items()):
        gids.sort()
        rng.shuffle(gids)
        take = int(round(len(gids) * val_fraction))
        if len(gids) >= 4:
            take = max(1, take)
        val_groups.update(gids[:min(take, len(gids) - 1)])
    train = [r for r in rows if r["group"] not in val_groups]
    val = [r for r in rows if r["group"] in val_groups]
    return train, val


# ------------------------------------------------------------------ augmentasi geometri
def build_matrix(flip: bool, angle: float, scale: float, tx: float, ty: float, size: int) -> np.ndarray:
    c = size / 2.0
    t1 = np.array([[1, 0, -c], [0, 1, -c], [0, 0, 1]], dtype=np.float64)
    fl = np.array([[-1.0 if flip else 1.0, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    ca, sa = math.cos(angle), math.sin(angle)
    rot = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], dtype=np.float64)
    sc = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], dtype=np.float64)
    t2 = np.array([[1, 0, c + tx], [0, 1, c + ty], [0, 0, 1]], dtype=np.float64)
    return t2 @ sc @ rot @ fl @ t1


def transform_circles(circles: np.ndarray, matrix: np.ndarray, size: int):
    """Lingkaran ternormalisasi -> setelah transformasi; hanya yang pusatnya masih di dalam citra."""
    if len(circles) == 0:
        return circles, 1.0
    points = np.c_[circles[:, :2] * size, np.ones(len(circles))]
    moved = (matrix @ points.T).T[:, :2] / size
    scale = math.sqrt(abs(np.linalg.det(matrix[:2, :2])))
    radii = circles[:, 2] * scale
    inside = (moved[:, 0] >= 0) & (moved[:, 0] <= 1) & (moved[:, 1] >= 0) & (moved[:, 1] <= 1)
    kept = np.c_[moved[inside], radii[inside]].astype(np.float32)
    return kept, float(inside.sum()) / len(circles)


def sample_transform(rng: np.random.Generator, circles: np.ndarray, size: int, args):
    for _ in range(8):
        flip = rng.random() < args.hflip
        angle = math.radians(rng.uniform(-args.rotation, args.rotation))
        scale = rng.uniform(args.scale_min, args.scale_max)
        tx, ty = rng.uniform(-args.translate, args.translate, size=2) * size
        matrix = build_matrix(flip, angle, scale, tx, ty, size)
        moved, visible = transform_circles(circles, matrix, size)
        if visible >= args.min_visible:
            return matrix, moved, visible
    matrix = build_matrix(rng.random() < args.hflip, 0.0, 1.0, 0.0, 0.0, size)
    moved, visible = transform_circles(circles, matrix, size)
    return matrix, moved, visible


def warp_gray(gray: Image.Image, matrix: np.ndarray, size: int) -> Image.Image:
    inv = np.linalg.inv(matrix)
    coeffs = (inv[0, 0], inv[0, 1], inv[0, 2], inv[1, 0], inv[1, 1], inv[1, 2])
    return gray.transform((size, size), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.NEAREST, fillcolor=0)


def apply_affine(image: Image.Image, mask: Image.Image, matrix: np.ndarray, size: int, fill=(0, 0, 0)):
    inv = np.linalg.inv(matrix)
    coeffs = (inv[0, 0], inv[0, 1], inv[0, 2], inv[1, 0], inv[1, 1], inv[1, 2])
    image = image.transform((size, size), Image.Transform.AFFINE, coeffs,
                            resample=Image.Resampling.BILINEAR, fillcolor=fill)
    mask = mask.transform((size, size), Image.Transform.AFFINE, coeffs,
                          resample=Image.Resampling.NEAREST, fillcolor=0)
    return image, mask


def morph4(mask: torch.Tensor) -> torch.Tensor:
    """(area, cx, cy, spread) dari mask/probabilitas (1,H,W) atau (B,1,H,W)."""
    probs = mask.float()
    if probs.dim() == 3:
        probs = probs.unsqueeze(0)
    b, _, h, w = probs.shape
    xs = torch.linspace(0, 1, w, device=probs.device).view(1, 1, 1, w)
    ys = torch.linspace(0, 1, h, device=probs.device).view(1, 1, h, 1)
    mass = probs.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    area = probs.mean(dim=(2, 3))
    cx = (probs * xs).sum(dim=(2, 3), keepdim=True) / mass
    cy = (probs * ys).sum(dim=(2, 3), keepdim=True) / mass
    sx = (probs * (xs - cx).abs()).sum(dim=(2, 3), keepdim=True) / mass
    sy = (probs * (ys - cy).abs()).sum(dim=(2, 3), keepdim=True) / mass
    return torch.cat([area, cx.view(b, 1), cy.view(b, 1), (0.5 * (sx + sy)).view(b, 1)], dim=1)


class AcneDataset(Dataset):
    def __init__(self, rows, image_size, augment, args, stats):
        self.rows, self.size, self.augment, self.args = rows, image_size, augment, args
        self.epoch = 0
        for r in rows:
            r["target4"] = make_target4(r, args.label_target, stats, args)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["image"]) as handle:
            image = handle.convert("RGB")
        with Image.open(row["mask"]) as handle:
            mask = handle.convert("L")
        if image.size != (self.size, self.size):
            image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
            mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        visible = 1.0
        use_valid = getattr(self.args, "use_valid_mask", False)
        valid_img = None
        if use_valid:
            px, py, pw, ph = row["pad"]
            k = self.size / 512.0
            valid_img = Image.new("L", (self.size, self.size), 0)
            ImageDraw.Draw(valid_img).rectangle([round(px * k), round(py * k), max(round((px + pw) * k) - 1, 0),
                                                 max(round((py + ph) * k) - 1, 0)], fill=255)
        if self.augment:
            rng = np.random.default_rng([self.args.seed, self.epoch, index])
            matrix, _, visible = sample_transform(rng, row["circles"], self.size, self.args)
            image, mask = apply_affine(image, mask, matrix, self.size, fill=PAD_RGB if use_valid else (0, 0, 0))
            if valid_img is not None:
                valid_img = warp_gray(valid_img, matrix, self.size)
            if self.args.photometric > 0:
                p = self.args.photometric
                image = ImageEnhance.Brightness(image).enhance(rng.uniform(1 - p, 1 + p))
                image = ImageEnhance.Contrast(image).enhance(rng.uniform(1 - p, 1 + p))
                image = ImageEnhance.Color(image).enhance(rng.uniform(1 - p / 1.5, 1 + p / 1.5))
        array = (np.asarray(image, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        mask_t = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32)).unsqueeze(0)
        valid_t = torch.from_numpy((np.asarray(valid_img) > 127).astype(np.float32)).unsqueeze(0) \
            if valid_img is not None else torch.ones_like(mask_t)
        mask_t = mask_t * valid_t
        censored = bool(row["censored"])
        count_value = float(CENSOR_COUNT if censored else row["count"] * visible)
        return {
            "image": torch.from_numpy(array.transpose(2, 0, 1).copy()),
            "mask": mask_t, "valid": valid_t, "morph_gt": morph4(mask_t)[0],
            "label": torch.tensor(row["label"], dtype=torch.long),
            "target4": torch.from_numpy(row["target4"]),
            "count_log": torch.tensor(math.log1p(count_value), dtype=torch.float32),
            "censored": torch.tensor(float(censored)),
            "true_count": torch.tensor(float(row["count"])),
            "index": torch.tensor(index),
        }


# ------------------------------------------------------------------ model
class CMLDSNet(nn.Module):
    def __init__(self, pretrained: bool, fusion: str = "amfm", count_to_cls: bool = True) -> None:
        super().__init__()
        self.fusion, self.count_to_cls = fusion, count_to_cls
        self.encoder = ResNetEncoder(pretrained=pretrained)
        self.attention = SpatialAttention(2048)
        self.dec4 = DecoderBlock(2048, 1024, 512, dilation=2)
        self.dec3 = DecoderBlock(512, 512, 256, dilation=2)
        self.dec2 = DecoderBlock(256, 256, 128, dilation=1)
        self.dec1 = DecoderBlock(128, 64, 64, dilation=1)
        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.seg_head = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
                                      nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))
        self.global_proj = nn.Linear(2048, 128)
        self.morph_proj = nn.Sequential(nn.Linear(4, 64), nn.ReLU(inplace=True), nn.Linear(64, 128))
        self.amfm_alpha = nn.Sequential(nn.Linear(256, 128), nn.ReLU(inplace=True),
                                        nn.Linear(128, 128), nn.Sigmoid())
        self.count_head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))
        self.classifier = nn.Sequential(nn.Linear(128 + int(count_to_cls), 64), nn.ReLU(inplace=True),
                                        nn.Dropout(0.3), nn.Linear(64, 4))

    def set_encoder_trainable(self, trainable: bool) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = trainable

    def forward(self, x, valid=None):
        s1, s2, s3, s4, bottleneck = self.encoder(x)
        attended, _ = self.attention(bottleneck)
        d = self.dec1(self.dec2(self.dec3(self.dec4(attended, s4), s3), s2), s1)
        seg_logits = self.seg_head(self.final_up(d))
        if seg_logits.shape[-2:] != x.shape[-2:]:
            seg_logits = F.interpolate(seg_logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        g = self.global_proj(F.adaptive_avg_pool2d(attended, 1).flatten(1))
        probs = torch.sigmoid(seg_logits)
        morph = morph4(probs if valid is None else probs * valid)
        if self.fusion == "amfm":
            m = self.morph_proj(morph)
            alpha = self.amfm_alpha(torch.cat([g, m], dim=1))
            fused = alpha * g + (1.0 - alpha) * m
        else:
            fused = g
        count_log = self.count_head(fused).squeeze(1)
        features = torch.cat([fused, (count_log / LOG_COUNT_SCALE).unsqueeze(1)], dim=1) \
            if self.count_to_cls else fused
        return {"seg_logits": seg_logits, "class_logits": self.classifier(features),
                "count_log": count_log, "morph": morph}


class EMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = _clone(model)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)


def _clone(model: nn.Module) -> nn.Module:
    import copy
    clone = copy.deepcopy(model).eval()
    for p in clone.parameters():
        p.requires_grad_(False)
    return clone


# ------------------------------------------------------------------ loss & metrik
def dice_loss(logits, targets, valid=None):
    probs = torch.sigmoid(logits)
    if valid is not None:
        probs, targets = probs * valid, targets * valid
    inter = (probs * targets).sum(dim=(1, 2, 3))
    den = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return 1.0 - ((2 * inter + 1e-6) / (den + 1e-6)).mean()


def count_loss(count_log, count_target_log, censored):
    """Level 0-2: smooth-L1 ke log1p(count). Level 3 (tersensor): hanya hukum prediksi < 51."""
    regular = F.smooth_l1_loss(count_log, count_target_log, reduction="none")
    hinge = F.smooth_l1_loss(F.relu(LOG_CENSOR - count_log), torch.zeros_like(count_log), reduction="none")
    return torch.where(censored > 0.5, hinge, regular).mean()


def total_loss(out, batch, class_weights, args):
    valid = batch["valid"]
    bce = F.binary_cross_entropy_with_logits(out["seg_logits"], batch["mask"], reduction="none")
    seg = (bce * valid).sum() / valid.sum().clamp_min(1.0) + dice_loss(out["seg_logits"], batch["mask"], valid)
    log_p = F.log_softmax(out["class_logits"], dim=1)
    kl = F.kl_div(log_p, batch["target4"], reduction="none").sum(dim=1)
    cls = (kl * class_weights[batch["label"]]).mean()
    cnt = count_loss(out["count_log"], batch["count_log"], batch["censored"])
    morph = F.mse_loss(out["morph"], batch["morph_gt"])
    ordinal = (torch.cumsum(log_p.exp(), 1) - torch.cumsum(batch["target4"], 1)).abs().sum(1).mean()
    total = (args.seg_weight * seg + args.cls_weight * cls + args.count_weight * cnt
             + args.morph_weight * morph + args.ord_weight * ordinal)
    return total, {"seg": seg.item(), "cls": cls.item(), "count": cnt.item(),
                   "morph": morph.item(), "ord": ordinal.item()}


def confusion_matrix(true, pred, n=4):
    m = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(true, pred):
        m[t, p] += 1
    return m


def classification_metrics(true, pred) -> dict:
    true, pred = np.asarray(true), np.asarray(pred)
    cm = confusion_matrix(true, pred)
    total = cm.sum()
    acc = float(np.trace(cm) / max(total, 1))
    recalls, precisions, f1s = [], [], []
    for k in range(4):
        tp, support, predicted = cm[k, k], cm[k].sum(), cm[:, k].sum()
        rec = tp / support if support else 0.0
        prec = tp / predicted if predicted else 0.0
        recalls.append(float(rec)), precisions.append(float(prec))
        f1s.append(float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0)
    expected = (cm.sum(1) * cm.sum(0)).sum() / max(total ** 2, 1)
    kappa = float((acc - expected) / (1 - expected)) if expected < 1 else 0.0
    weights = np.array([[(i - j) ** 2 / 9.0 for j in range(4)] for i in range(4)])
    exp_mat = np.outer(cm.sum(1), cm.sum(0)) / max(total, 1)
    qwk = float(1 - (weights * cm).sum() / max((weights * exp_mat).sum(), 1e-9))
    return {"n": int(total), "accuracy": acc, "macro_f1": float(np.mean(f1s)), "kappa": kappa, "qwk": qwk,
            "adjacent_accuracy": float((np.abs(true - pred) <= 1).mean()) if total else 0.0,
            "ordinal_mae": float(np.abs(true - pred).mean()) if total else 0.0,
            "recall": recalls, "precision": precisions, "f1": f1s, "confusion_matrix": cm.tolist()}


@torch.no_grad()
def predict(model, loader, device, amp, keep_masks=False):
    model.eval()
    records = []
    for batch in loader:
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            out = model(batch["image"].to(device), batch["valid"].to(device))
        probs = F.softmax(out["class_logits"].float(), dim=1).cpu()
        preds = (torch.sigmoid(out["seg_logits"].float()) > 0.5).float().cpu() * batch["valid"]
        gt = batch["mask"]
        inter = (preds * gt).sum(dim=(1, 2, 3))
        union_d = preds.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3))
        dice = (2 * inter + 1e-6) / (union_d + 1e-6)
        iou = (inter + 1e-6) / (union_d - inter + 1e-6)
        pred_count = torch.expm1(out["count_log"].float().cpu().clamp(min=0))
        pred_np = preds.squeeze(1).numpy().astype(bool) if keep_masks else None
        for i in range(len(probs)):
            records.append({"pred_mask": pred_np[i] if keep_masks else None,
                            "index": int(batch["index"][i]), "true": int(batch["label"][i]),
                            "pred": int(probs[i].argmax()), "probs": probs[i].tolist(),
                            "pred_count": float(pred_count[i]), "true_count": float(batch["true_count"][i]),
                            "censored": int(batch["censored"][i]), "dice": float(dice[i]), "iou": float(iou[i])})
    return records


def summarize(records) -> dict:
    metrics = classification_metrics([r["true"] for r in records], [r["pred"] for r in records])
    metrics["dice"] = float(np.mean([r["dice"] for r in records])) if records else 0.0
    metrics["iou"] = float(np.mean([r["iou"] for r in records])) if records else 0.0
    regular = [r for r in records if not r["censored"]]
    cens = [r for r in records if r["censored"]]
    metrics["count_mae_l0_l2"] = float(np.mean([abs(r["pred_count"] - r["true_count"]) for r in regular])) if regular else None
    metrics["count_l3_below_51_rate"] = float(np.mean([r["pred_count"] < CENSOR_COUNT for r in cens])) if cens else None
    return metrics


# ------------------------------------------------------------------ checkpoint aman
FINGERPRINT_KEYS = ["fold", "seed", "label_target", "fusion", "no_count_to_cls", "image_size", "batch_size",
                    "phase1_epochs", "phase1_lr", "phase2_lr", "seg_weight", "cls_weight", "count_weight",
                    "morph_weight", "ord_weight", "sigma", "sigma_min", "sigma_max", "lam", "eps_min",
                    "class_weighting", "sampler", "hflip", "rotation", "scale_min", "scale_max", "translate",
                    "min_visible", "photometric", "val_fraction", "select", "ema_decay", "use_valid_mask",
                    "pretrained"]


def fingerprint(args) -> dict:
    """Hiperparameter yang menentukan makna sebuah run (jumlah epoch fase 2 sengaja tidak dihitung)."""
    return {k: getattr(args, k) for k in FINGERPRINT_KEYS}


def save_checkpoint(path: Path, payload: dict) -> None:
    """Tulis atomik: file sementara lalu rename, agar runtime yang putus saat menulis tidak merusak checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


# ------------------------------------------------------------------ log berikon
def progress_bar(done: int, total: int, width: int = 12) -> str:
    filled = int(round(width * done / max(total, 1)))
    return "█" * filled + "░" * (width - filled)


def recall_icon(value: float) -> str:
    return "✅" if value >= 0.7 else ("⚠️ " if value >= 0.4 else "❌")


def human_time(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600}j {seconds % 3600 // 60}m" if seconds >= 3600 else \
        (f"{seconds // 60}m {seconds % 60}d" if seconds >= 60 else f"{seconds}d")


def log_epoch(entry: dict, total_epochs: int, epoch_seconds: float, remaining_epochs: int, phase: int) -> None:
    icon, name = ("🧊", "Fase 1 · encoder beku") if phase == 1 else ("🔥", "Fase 2 · full fine-tune")
    print(f"{icon} [{name}] Epoch {entry['epoch']:>3}/{total_epochs} ▕{progress_bar(entry['epoch'], total_epochs)}▏ "
          f"{100 * entry['epoch'] // total_epochs:>3}% │ 📉 loss {entry['loss']:.3f} │ 🎯 cls {entry['cls']:.3f} │ "
          f"🔢 count {entry['count']:.3f} │ 🧩 seg {entry['seg']:.3f} │ 🧬 morph {entry['morph']:.3f} │ "
          f"⏱ {epoch_seconds:.0f}d (sisa ~{human_time(epoch_seconds * remaining_epochs)})", flush=True)
    if "val_accuracy" in entry:
        print(f"      🔎 val: akurasi {entry['val_accuracy']:.3f} · macro-F1 {entry['val_macro_f1']:.3f} · "
              f"QWK {entry['val_qwk']:.3f} · Dice {entry['val_dice']:.3f}", flush=True)


def log_test(metrics: dict, fold: int, label_target: str) -> None:
    cm = np.array(metrics["confusion_matrix"])
    print(f"\n🧪 HASIL TEST fold {fold} ({metrics['n']} citra) · target {label_target}")
    print(f"   🎯 akurasi {metrics['accuracy']:.4f}   📊 macro-F1 {metrics['macro_f1']:.4f}   "
          f"🤝 QWK {metrics['qwk']:.4f}   ↔️  akurasi ±1 {metrics['adjacent_accuracy']:.4f}")
    parts = [f"L{k} {recall_icon(metrics['recall'][k])} {metrics['recall'][k]:.2f} ({cm[k, k]}/{cm[k].sum()})" for k in range(4)]
    print("   📌 recall: " + " │ ".join(parts))
    count_mae = metrics["count_mae_l0_l2"]
    below = metrics["count_l3_below_51_rate"]
    print(f"   🧩 Dice {metrics['dice']:.3f} · IoU {metrics['iou']:.3f}   "
          f"🔢 Count MAE L0–L2 {'-' if count_mae is None else f'{count_mae:.2f}'}   "
          f"🔻 L3 dengan count<51: {'-' if below is None else f'{100 * below:.0f}%'}")
    print("   🧮 confusion matrix (baris = asli):")
    for i in range(4):
        print(f"      L{i} │ " + "  ".join(f"{v:>4}" for v in cm[i]))
    wrong = int(cm.sum() - np.trace(cm))
    print(f"   ❗ salah tebak: {wrong}/{int(cm.sum())} citra", flush=True)


# ------------------------------------------------------------------ main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--fold", type=int, required=True, help="Fold uji (0-4)")
    p.add_argument("--label-target", choices=("onehot", "lds_count", "cm_lds"), default="cm_lds")
    p.add_argument("--fusion", choices=("amfm", "none"), default="amfm")
    p.add_argument("--no-count-to-cls", action="store_true", help="Count TIDAK masuk classifier")
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--phase1-epochs", type=int, default=30)
    p.add_argument("--phase2-epochs", type=int, default=70)
    p.add_argument("--phase1-lr", type=float, default=1e-3)
    p.add_argument("--phase2-lr", type=float, default=1e-4)
    p.add_argument("--seg-weight", type=float, default=1.0)
    p.add_argument("--cls-weight", type=float, default=1.0)
    p.add_argument("--count-weight", type=float, default=0.5)
    p.add_argument("--morph-weight", type=float, default=0.1)
    p.add_argument("--ord-weight", type=float, default=0.0)
    p.add_argument("--sigma", type=float, default=3.0, help="sigma LDS (bin count)")
    p.add_argument("--sigma-min", type=float, default=1.5)
    p.add_argument("--sigma-max", type=float, default=6.0)
    p.add_argument("--lam", type=float, default=0.5, help="kekuatan modulasi morfologi (0 = LDS count)")
    p.add_argument("--eps-min", type=float, default=0.6)
    p.add_argument("--class-weighting", choices=("none", "balanced"), default="balanced")
    p.add_argument("--sampler", choices=("none", "class_balanced"), default="none")
    p.add_argument("--hflip", type=float, default=0.5)
    p.add_argument("--rotation", type=float, default=15.0)
    p.add_argument("--scale-min", type=float, default=0.9)
    p.add_argument("--scale-max", type=float, default=1.15)
    p.add_argument("--translate", type=float, default=0.05)
    p.add_argument("--min-visible", type=float, default=0.9)
    p.add_argument("--photometric", type=float, default=0.15)
    p.add_argument("--val-fraction", type=float, default=0.0, help=">0 hanya untuk tuning (split dalam)")
    p.add_argument("--select", choices=("last", "val_macro_f1", "val_qwk"), default="last")
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--use-valid-mask", action="store_true",
                   help="Abaikan area padding letterbox (dan sudut rotasi) pada loss/morfologi; butuh paket dengan kolom pad_*")
    p.add_argument("--eval-test", action="store_true", help="Buka test fold (sekali!)")
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint-every", type=int, default=1,
                   help="Simpan last_checkpoint.pt tiap N epoch (naikkan ke 5 bila menulis ke Drive)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--limit", type=int, default=0, help="Batasi jumlah baris (smoke test)")
    return p.parse_args()


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.package)
    if args.use_valid_mask and any(r["pad"] is None for r in rows):
        raise SystemExit("--use-valid-mask butuh kolom pad_x0/pad_y0/pad_w/pad_h di manifest (gunakan paket v2pad)")
    test_rows = [r for r in rows if r["fold"] == args.fold]
    train_all = [r for r in rows if r["fold"] != args.fold]
    if not test_rows:
        raise SystemExit(f"Fold {args.fold} kosong")
    train_rows, val_rows = inner_split(train_all, args.val_fraction, args.seed)
    if args.limit:
        rng = random.Random(args.seed)
        for subset in (train_rows, val_rows, test_rows):
            rng.shuffle(subset)
        train_rows, val_rows, test_rows = train_rows[:args.limit], val_rows[:args.limit], test_rows[:max(8, args.limit // 2)]
    if args.select != "last" and not val_rows:
        raise SystemExit("--select val_* butuh --val-fraction > 0")

    stats = morph_stats(train_rows)
    train_set = AcneDataset(train_rows, args.image_size, True, args, stats)
    val_set = AcneDataset(val_rows, args.image_size, False, args, stats) if val_rows else None
    test_set = AcneDataset(test_rows, args.image_size, False, args, stats)

    counts = np.bincount([r["label"] for r in train_rows], minlength=4).clip(min=1)
    weights = (counts.sum() / (4.0 * counts)) if args.class_weighting == "balanced" else np.ones(4)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    sampler = None
    if args.sampler == "class_balanced":
        sample_w = [1.0 / counts[r["label"]] for r in train_rows]
        sampler = WeightedRandomSampler(sample_w, num_samples=len(train_rows), replacement=True)
    pin = device.type == "cuda"
    make = lambda ds, shuffle, smp=None: DataLoader(  # noqa: E731
        ds, batch_size=args.batch_size, shuffle=shuffle and smp is None, sampler=smp,
        num_workers=args.num_workers, pin_memory=pin, drop_last=shuffle and len(ds) > args.batch_size)
    train_loader = make(train_set, True, sampler)
    val_loader = make(val_set, False) if val_set else None

    model = CMLDSNet(args.pretrained, args.fusion, not args.no_count_to_cls).to(device)
    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    total_epochs = args.phase1_epochs + args.phase2_epochs

    def make_optimizer(phase: int):
        model.set_encoder_trainable(phase == 2)
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.SGD(params, lr=args.phase1_lr if phase == 1 else args.phase2_lr, momentum=0.9)

    history, start_epoch, best_value, best_state = [], 0, -1.0, None
    phase = 1 if args.phase1_epochs > 0 else 2
    optimizer = make_optimizer(phase)
    ckpt_path = out_dir / "last_checkpoint.pt"
    if args.resume and ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device)
        saved_fp = ckpt.get("fingerprint")
        if saved_fp is None:
            print("⚠️  Checkpoint lama tanpa fingerprint konfigurasi; tidak bisa diverifikasi.")
        else:
            changed = {k: (saved_fp.get(k), v) for k, v in fingerprint(args).items() if saved_fp.get(k) != v}
            if changed:
                raise SystemExit("❌ Konfigurasi berbeda dari checkpoint di folder ini (checkpoint -> sekarang): "
                                 f"{changed}\nGunakan EXPERIMENT/folder baru, atau hapus folder run ini.")
        model.load_state_dict(ckpt["model"])
        start_epoch, history, best_value = ckpt["epoch"], ckpt["history"], ckpt["best_value"]
        best_state = ckpt.get("best_state")
        # Optimizer yang tersimpan milik epoch yang baru selesai: fase 1 bila epoch tersimpan <= phase1_epochs.
        # (Peralihan ke fase 2 dilakukan loop, sehingga resume tepat di batas fase juga aman.)
        phase = 1 if 0 < args.phase1_epochs and start_epoch <= args.phase1_epochs else 2
        optimizer = make_optimizer(phase)
        optimizer.load_state_dict(ckpt["optimizer"])
        if ema is not None and ckpt.get("ema"):
            ema.shadow.load_state_dict(ckpt["ema"])
        print(f"♻️  Resume dari epoch {start_epoch}")

    config = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "code_commit": git_commit(), "manifest_sha256": sha256(args.package / "manifest.csv"),
              "device": str(device), "n_train": len(train_rows), "n_val": len(val_rows), "n_test": len(test_rows),
              "class_weights": weights.tolist(), "train_label_counts": counts.tolist()}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"🚀 CM-LDS training │ fold {args.fold} │ seed {args.seed} │ 🖥  {device}\n"
          f"   📦 train {len(train_rows)} · val {len(val_rows)} · test {len(test_rows)} │ "
          f"🎯 target {args.label_target} │ 🔀 fusion {args.fusion} │ "
          f"🔢 count→classifier {'ya' if not args.no_count_to_cls else 'tidak'}\n"
          f"   ⚖️  bobot kelas {np.round(weights, 2).tolist()} │ 🎲 sampler {args.sampler} │ "
          f"🧊 {args.phase1_epochs} epoch beku + 🔥 {args.phase2_epochs} epoch penuh │ "
          f"🛡️  valid-mask {'ya' if args.use_valid_mask else 'tidak'}", flush=True)

    started = time.time()
    for epoch in range(start_epoch, total_epochs):
        if epoch == args.phase1_epochs and phase == 1:
            phase, optimizer = 2, make_optimizer(2)
        epoch_started = time.time()
        train_set.set_epoch(epoch)
        model.train()
        sums, seen = {"loss": 0.0, "seg": 0.0, "cls": 0.0, "count": 0.0, "morph": 0.0, "ord": 0.0}, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                out = model(batch["image"], batch["valid"])
            loss, parts = total_loss({k: v.float() for k, v in out.items()}, batch, class_weights, args)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            size = len(batch["label"])
            seen += size
            sums["loss"] += loss.item() * size
            for key, value in parts.items():
                sums[key] += value * size
        entry = {"epoch": epoch + 1, "phase": phase, **{k: v / max(seen, 1) for k, v in sums.items()}}
        eval_model = ema.shadow if ema is not None else model
        if val_loader is not None:
            val_metrics = summarize(predict(eval_model, val_loader, device, args.amp))
            entry.update({f"val_{k}": val_metrics[k] for k in ("accuracy", "macro_f1", "qwk", "dice")})
            if args.select != "last":
                value = val_metrics["macro_f1" if args.select == "val_macro_f1" else "qwk"]
                if value > best_value:
                    best_value = value
                    best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
                    entry["best"] = 1
        history.append(entry)
        log_epoch(entry, total_epochs, time.time() - epoch_started, total_epochs - epoch - 1, phase)
        if entry.get("best"):
            print("      🏆 checkpoint terbaik baru", flush=True)
        if (epoch + 1) % max(args.checkpoint_every, 1) == 0 or epoch + 1 == total_epochs:
            save_checkpoint(ckpt_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                        "epoch": epoch + 1, "history": history, "best_value": best_value,
                                        "best_state": best_state, "fingerprint": fingerprint(args),
                                        "ema": ema.shadow.state_dict() if ema is not None else None})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    final_model = ema.shadow if ema is not None else model
    if args.select != "last" and best_state is not None:
        final_model.load_state_dict(best_state)
    torch.save(final_model.state_dict(), out_dir / "final_model.pt")
    result = {"config": config, "epochs": total_epochs, "train_seconds": time.time() - started,
              "checkpoint": "best_" + args.select if args.select != "last" else "last"}
    if val_loader is not None:
        result["val_metrics"] = summarize(predict(final_model, val_loader, device, args.amp))
    if args.eval_test:
        test_loader = make(test_set, False)
        records = predict(final_model, test_loader, device, args.amp, keep_masks=True)
        result["test_metrics"] = summarize(records)
        with (out_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["filename", "fold", "true", "pred", "p0", "p1", "p2", "p3", "pred_count",
                             "true_count", "count_censored", "dup_label_conflict", "dice", "iou"])
            for rec in records:
                row = test_rows[rec["index"]]
                writer.writerow([row["filename"], args.fold, rec["true"], rec["pred"],
                                 *[f"{p:.5f}" for p in rec["probs"]], f"{rec['pred_count']:.2f}",
                                 rec["true_count"], rec["censored"], row["dup_conflict"],
                                 f"{rec['dice']:.4f}", f"{rec['iou']:.4f}"])
        packed = {Path(test_rows[rec["index"]]["filename"]).stem: np.packbits(rec["pred_mask"]) for rec in records}
        np.savez_compressed(out_dir / "test_pred_masks.npz", __size__=np.array(args.image_size), **packed)
        log_test(result["test_metrics"], args.fold, args.label_target)
        print("   💾 test_predictions.csv · test_pred_masks.npz · metrics.json")
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"🏁 Selesai dalam {human_time(time.time() - started)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
