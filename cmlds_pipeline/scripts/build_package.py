#!/usr/bin/env python3
"""Rakit paket data CM-LDS dari artefak lokal yang sudah ada (read-only).

Sumber:
  - Acne04-v2_annotations.json       lingkaran (cx, cy, r) + ukuran asli 1.204 citra
  - NNEW_{trainval,test}_{0-4}.txt   label RESMI + jumlah lesi (count) + fold resmi
  - bootstrap_v2/                    citra letterbox 512 (tanpa enhancement) + refined mask
  - refined_manifest_v2.csv          info fallback mask

Yang dikerjakan:
  1. Gabung label/count NNEW; verifikasi count -> label Hayashi (5/20/50) konsisten.
  2. Letterbox-kan lingkaran ke koordinat 512 (dinormalisasi 0-1).
  3. Hitung fitur morfologi GT dari refined mask.
  4. Grup duplikat (exact + near-duplicate dHash) -> satu fold.
  5. Fold = fold uji resmi NNEW; kasus tumpang tindih / tanpa fold ditetapkan deterministik.
  6. Tulis manifest, dataset_card.json, laporan audit, dan (opsional) zip.

Default DRY-RUN (hanya laporan). Tambahkan --execute untuk menulis paket, --zip untuk zip.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

TARGET = 512
HAYASHI_BORDERS = (5, 20, 50)
EXPECTED_LABELS = {0: 487, 1: 576, 2: 122, 3: 19}
N_FOLDS = 5


# ----------------------------------------------------------------- helpers
def hayashi_label(count: int) -> int:
    if count <= HAYASHI_BORDERS[0]:
        return 0
    if count <= HAYASHI_BORDERS[1]:
        return 1
    if count <= HAYASHI_BORDERS[2]:
        return 2
    return 3


def letterbox_params(width: int, height: int, target: int = TARGET):
    """Sama dengan refine_masks_color.resize_to_square (letterbox, center)."""
    scale = min(target / width, target / height)
    resized_w = max(1, int(round(width * scale)))
    resized_h = max(1, int(round(height * scale)))
    return scale, (target - resized_w) // 2, (target - resized_h) // 2, resized_w, resized_h


def circles_to_letterbox(circles, width: int, height: int, target: int = TARGET):
    """(cx, cy, r) piksel asli -> [cx, cy, r] ternormalisasi (0-1) pada kanvas letterbox."""
    scale, off_x, off_y, _, _ = letterbox_params(width, height, target)
    return [[(cx * scale + off_x) / target, (cy * scale + off_y) / target, (r * scale) / target]
            for cx, cy, r in circles]


def pad_box(width: int, height: int, target: int = TARGET):
    """Kotak konten letterbox pada kanvas 512: (x0, y0, w, h)."""
    _, off_x, off_y, rw, rh = letterbox_params(width, height, target)
    return off_x, off_y, rw, rh


def letterbox_constant(bgr: np.ndarray, target: int, color_bgr) -> np.ndarray:
    """Sama dengan refine_masks_color.resize_to_square (LANCZOS4, center) tetapi padding KONSTAN."""
    height, width = bgr.shape[:2]
    scale = min(target / width, target / height)
    rw, rh = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    resized = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LANCZOS4)
    left, top = (target - rw) // 2, (target - rh) // 2
    return cv2.copyMakeBorder(resized, top, target - rh - top, left, target - rw - left,
                              cv2.BORDER_CONSTANT, value=tuple(int(c) for c in color_bgr))


def morph_features(mask: np.ndarray) -> dict:
    """Fitur morfologi GT dari mask biner 512x512.

    Catatan: pada mask biner, area == density (proporsi piksel > 0,5), jadi 'density'
    proposal tidak informatif. Diganti jumlah komponen terhubung (proksi jumlah lesi pada mask).
    """
    binary = (mask > 127).astype(np.float32)
    height, width = binary.shape
    mass = max(float(binary.sum()), 1e-6)
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    cx = float((binary * xs).sum() / mass)
    cy = float((binary * ys).sum() / mass)
    spread_x = float((binary * np.abs(xs - cx)).sum() / mass)
    spread_y = float((binary * np.abs(ys - cy)).sum() / mass)
    components = int(cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)[0] - 1)
    return {"morph_area": float(binary.mean()), "morph_components": components,
            "morph_cx": cx, "morph_cy": cy, "morph_spread": 0.5 * (spread_x + spread_y)}


def dhash_bits(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (small[:, 1:] > small[:, :-1]).flatten()


class DisjointSet:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self.parent[max(root_a, root_b)] = min(root_a, root_b)


def assign_folds(names, labels, official_folds, groups, seed=42, n_folds=N_FOLDS):
    """Tetapkan fold deterministik.

    official_folds[name] = set fold uji resmi (kosong = tanpa fold, >1 = tumpang tindih).
    groups[name] = group_id; satu grup selalu satu fold.
    Mengembalikan (fold_by_name, status_by_name, exceptions).
    """
    members = defaultdict(list)
    for name in names:
        members[groups[name]].append(name)

    fold_of_group, status_of_group, exceptions = {}, {}, []
    pending = []
    for gid, group_names in sorted(members.items()):
        votes = Counter()
        for name in group_names:
            folds = official_folds.get(name, set())
            if len(folds) == 1:
                votes[next(iter(folds))] += 1
        if votes:
            top = max(votes.values())
            winners = sorted(f for f, v in votes.items() if v == top)
            fold_of_group[gid] = winners[0]
            if len(votes) > 1:
                status_of_group[gid] = "group_override"
                exceptions.append({"group_id": gid, "reason": "anggota grup beda fold resmi",
                                   "members": ";".join(group_names), "assigned_fold": winners[0]})
            else:
                status_of_group[gid] = "official"
        else:
            pending.append(gid)

    fold_label_counts = [Counter() for _ in range(n_folds)]
    for gid, fold in fold_of_group.items():
        for name in members[gid]:
            fold_label_counts[fold][labels[name]] += 1

    rng = random.Random(seed)
    pending.sort(key=lambda g: (-max(labels[n] for n in members[g]), g))
    for gid in pending:
        group_names = members[gid]
        candidates = sorted(set().union(*[official_folds.get(n, set()) for n in group_names])) \
            or list(range(n_folds))
        key_label = max(labels[n] for n in group_names)
        best = min(candidates, key=lambda f: (fold_label_counts[f][key_label],
                                              sum(fold_label_counts[f].values()), rng.random()))
        fold_of_group[gid] = best
        overlap = any(len(official_folds.get(n, set())) > 1 for n in group_names)
        status_of_group[gid] = "overlap_resolved" if overlap else "missing_assigned"
        exceptions.append({"group_id": gid,
                           "reason": "tumpang tindih fold resmi" if overlap else "tanpa fold resmi",
                           "members": ";".join(group_names), "assigned_fold": best})
        for name in group_names:
            fold_label_counts[best][labels[name]] += 1

    fold_by_name = {n: fold_of_group[groups[n]] for n in names}
    status_by_name = {n: status_of_group[groups[n]] for n in names}
    return fold_by_name, status_by_name, exceptions


# ----------------------------------------------------------------- loading
def read_nnew(klasifikasi_dir: Path):
    """Baca NNEW. Mengembalikan (info, test_folds).

    info[name] = {"label": int, "count": int, "censored": bool}.
    Level 3: count di file NNEW diundi seragam 51-65 dan BERBEDA tiap file fold, jadi
    tidak informatif (hanya batas bawah >50). Disimpan sebagai rata-rata bulat + censored=True.
    Level 0-2: count harus identik di semua file; jika tidak, error.
    """
    seen, test_folds = defaultdict(list), defaultdict(set)
    for fold in range(N_FOLDS):
        for part in ("trainval", "test"):
            path = klasifikasi_dir / f"NNEW_{part}_{fold}.txt"
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                name, label, count = line.split()
                seen[name].append((int(label), int(count)))
                if part == "test":
                    test_folds[name].add(fold)
    info = {}
    for name, values in seen.items():
        labels = {label for label, _ in values}
        counts = [count for _, count in values]
        if len(labels) != 1:
            raise ValueError(f"Label NNEW berbeda antar-fold untuk {name}: {sorted(labels)}")
        label = labels.pop()
        if len(set(counts)) > 1 and label != 3:
            raise ValueError(f"Count NNEW berbeda antar-fold pada non-Level-3: {name}")
        info[name] = {"label": label, "count": int(round(sum(counts) / len(counts))),
                      "censored": label == 3}
    return info, test_folds


def git_commit(root: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve()
    default_root = here.parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=default_root, help="Folder repo acne_segmentation_github")
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--nnew-dir", type=Path, default=None)
    parser.add_argument("--bootstrap-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Default cmlds_pipeline/data/package")
    parser.add_argument("--reports", type=Path, default=None, help="Default cmlds_pipeline/data/reports")
    parser.add_argument("--near-threshold", type=int, default=2,
                        help="Hamming dHash (0-64) <= nilai ini dianggap near-duplicate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--padding", choices=("reflect", "constant"), default="reflect",
                        help="reflect = pakai citra bootstrap apa adanya (paket v1); constant = isi padding warna "
                             "konstan (paket v2pad), citra dibuat ulang dari foto asli")
    parser.add_argument("--pad-color", default="124,116,104", help="RGB padding konstan (default = rata-rata ImageNet)")
    parser.add_argument("--image-dir", type=Path, default=None, help="Foto asli (hanya untuk --padding constant)")
    parser.add_argument("--zip-name", default="cmlds_package.zip")
    parser.add_argument("--execute", action="store_true", help="Tulis paket (citra, mask, manifest)")
    parser.add_argument("--zip", action="store_true", help="Buat zip paket (butuh --execute)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    dataset_root = root.parent
    annotations_path = args.annotations or dataset_root / "acne04v2" / "Acne04-v2_annotations.json"
    nnew_dir = args.nnew_dir or dataset_root / "acne04v2" / "klasifikasi"
    bootstrap = args.bootstrap_dir or root / "output" / "fresh_amfm_60_40_no_val_50e_01" / "bootstrap_v2"
    out_dir = args.out or root / "cmlds_pipeline" / "data" / "package"
    reports_dir = args.reports or root / "cmlds_pipeline" / "data" / "reports"
    constant = args.padding == "constant"
    pad_rgb = tuple(int(v) for v in args.pad_color.split(","))
    pad_bgr = pad_rgb[::-1]
    image_dir = args.image_dir or root / "datasetacne04" / "Classification" / "JPEGImages"
    if constant and not image_dir.is_dir():
        raise SystemExit(f"--image-dir tidak ditemukan: {image_dir}")
    if args.execute:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise SystemExit(f"{out_dir} tidak kosong. Kosongkan atau pilih --out lain.")
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    payload = json.loads(annotations_path.read_text(encoding="utf-8"))
    images = {item["id"]: item for item in payload["images"]}
    circles_by_name = defaultdict(list)
    for ann in payload["annotations"]:
        cx, cy = ann["coordinates"]
        circles_by_name[images[ann["image_id"]]["file_name"]].append((float(cx), float(cy), float(ann["radius"])))
    names = sorted(item["file_name"] for item in images.values())
    size_by_name = {item["file_name"]: (int(item["width"]), int(item["height"])) for item in images.values()}
    if len(names) != 1204:
        raise SystemExit(f"Diharapkan 1204 citra v2, ditemukan {len(names)}")

    nnew, test_folds = read_nnew(nnew_dir)
    missing = [n for n in names if n not in nnew]
    if missing:
        raise SystemExit(f"{len(missing)} citra v2 tidak ada di NNEW, contoh: {missing[:3]}")
    labels = {n: nnew[n]["label"] for n in names}
    counts = {n: nnew[n]["count"] for n in names}
    censored = {n: nnew[n]["censored"] for n in names}
    inconsistent = [n for n in names if hayashi_label(counts[n]) != labels[n]]
    if inconsistent:
        raise SystemExit(f"Label NNEW tidak konsisten dengan count Hayashi: {inconsistent[:5]}")
    label_counts = Counter(labels.values())
    if dict(label_counts) != EXPECTED_LABELS:
        print(f"PERINGATAN: distribusi label {dict(sorted(label_counts.items()))} != {EXPECTED_LABELS}")

    refined_rows = {}
    with (bootstrap / "refined_manifest_v2.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            refined_rows[row["filename"]] = row

    # ---- baca citra/mask, fitur, hash
    records, dhashes, pixel_hash, content_diff = {}, {}, {}, []
    for index, name in enumerate(names):
        image_path = bootstrap / "preprocessed_images" / name
        mask_path = bootstrap / "v2_masks" / (Path(name).stem + ".png")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise SystemExit(f"Citra/mask tidak terbaca: {name}")
        if image.shape[:2] != (TARGET, TARGET) or mask.shape != (TARGET, TARGET):
            raise SystemExit(f"Ukuran bukan {TARGET}x{TARGET}: {name}")
        width, height = size_by_name[name]
        x0, y0, bw, bh = pad_box(width, height)
        final_image = image
        if constant:
            original = cv2.imread(str(image_dir / name), cv2.IMREAD_COLOR)
            if original is None or original.shape[1] != width or original.shape[0] != height:
                raise SystemExit(f"Foto asli tidak cocok dengan anotasi: {name}")
            final_image = letterbox_constant(original, TARGET, pad_bgr)
            content_diff.append(float(np.abs(final_image[y0:y0 + bh, x0:x0 + bw].astype(np.int16)
                                             - image[y0:y0 + bh, x0:x0 + bw].astype(np.int16)).mean()))
            if args.execute:
                if not cv2.imwrite(str(out_dir / "images" / name), final_image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise SystemExit(f"Gagal menulis {name}")
        circles = circles_by_name[name]
        refined = refined_rows.get(name, {})
        n_circles = len(circles)
        fallback = int(float(refined.get("fallback_annotations") or 0))
        records[name] = {
            "filename": name, "label_index": labels[name], "nnew_count": counts[name],
            "count_censored": int(censored[name]),
            "n_circles": n_circles, "label_prefix_index": int(name[5]),
            "orig_width": width, "orig_height": height,
            "pad_x0": x0, "pad_y0": y0, "pad_w": bw, "pad_h": bh,
            "circles_json": json.dumps([[round(v, 5) for v in c] for c in
                                        circles_to_letterbox(circles, width, height)]),
            "fallback_annotations": fallback,
            "fallback_ratio": round(fallback / n_circles, 4) if n_circles else 0.0,
            "_image_path": None if constant else image_path, "_mask_path": mask_path,
            **morph_features(mask),
        }
        records[name]["prefix_mismatch"] = int(records[name]["label_prefix_index"] != labels[name])
        # Grup duplikat SELALU dari citra bootstrap (reflect), agar fold identik antar paket.
        # (Padding konstan membuat citra se-orientasi tampak mirip di dHash -> near-duplicate palsu.)
        dhashes[name] = dhash_bits(image)
        pixel_hash[name] = hashlib.sha256(image.tobytes()).hexdigest()
        if (index + 1) % 200 == 0:
            print(f"  dibaca {index + 1}/{len(names)}", flush=True)

    # ---- grup duplikat (exact + near)
    dsu = DisjointSet(names)
    by_pixel = defaultdict(list)
    for name in names:
        by_pixel[pixel_hash[name]].append(name)
    exact_groups = [g for g in by_pixel.values() if len(g) > 1]
    for group in exact_groups:
        for other in group[1:]:
            dsu.union(group[0], other)
    matrix = np.stack([dhashes[n] for n in names])
    near_pairs = []
    for i in range(len(names)):
        distance = (matrix[i + 1:] != matrix[i]).sum(axis=1)
        for j in np.nonzero(distance <= args.near_threshold)[0]:
            other = names[i + 1 + int(j)]
            near_pairs.append((names[i], other, int(distance[j])))
            dsu.union(names[i], other)
    group_root = {n: dsu.find(n) for n in names}
    group_sizes = Counter(group_root.values())
    groups = {n: f"g_{group_root[n]}" if group_sizes[group_root[n]] > 1 else f"s_{n}" for n in names}

    folds, status, exceptions = assign_folds(
        names, labels, {n: test_folds.get(n, set()) for n in names}, groups, seed=args.seed)

    # ---- laporan
    fold_table = [{"fold": f, **{f"label{l}": sum(1 for n in names if folds[n] == f and labels[n] == l)
                                 for l in range(4)}, "total": sum(1 for n in names if folds[n] == f)}
                  for f in range(N_FOLDS)]
    group_rows = []
    for gid in sorted({g for g in groups.values() if g.startswith("g_")}):
        members = [n for n in names if groups[n] == gid]
        group_rows.append({"group_id": gid, "n": len(members), "members": ";".join(members),
                           "labels": ";".join(str(labels[n]) for n in members),
                           "folds_official": ";".join(sorted({str(sorted(test_folds.get(n, set()))) for n in members})),
                           "assigned_fold": folds[members[0]],
                           "label_conflict": int(len({labels[n] for n in members}) > 1)})
    near_rows = [{"a": a, "b": b, "hamming": d, "label_a": labels[a], "label_b": labels[b],
                  "same_label": int(labels[a] == labels[b]), "exact": int(pixel_hash[a] == pixel_hash[b])}
                 for a, b, d in near_pairs]
    reports_dir.mkdir(parents=True, exist_ok=True)
    write_csv(reports_dir / "fold_label_table.csv", fold_table)
    write_csv(reports_dir / "fold_exceptions.csv", exceptions,
              ["group_id", "reason", "members", "assigned_fold"])
    write_csv(reports_dir / "duplicate_groups.csv", group_rows,
              ["group_id", "n", "members", "labels", "folds_official", "assigned_fold", "label_conflict"])
    write_csv(reports_dir / "near_duplicate_pairs.csv", near_rows,
              ["a", "b", "hamming", "label_a", "label_b", "same_label", "exact"])

    fallback_images = sum(1 for r in records.values() if r["fallback_annotations"] > 0)
    mean_fallback = float(np.mean([r["fallback_ratio"] for r in records.values()]))
    status_counts = Counter(status.values())
    lines = [
        "# Audit paket data CM-LDS", "",
        f"- Citra: {len(names)} | label NNEW: {dict(sorted(label_counts.items()))}",
        f"- Level 3: count NNEW diundi acak (51-65) dan beda per file fold -> ditandai count_censored=1 ({sum(censored.values())} citra)",
        f"- Count -> label Hayashi konsisten: {len(names) - len(inconsistent)}/{len(names)}",
        f"- Prefix nama file != label NNEW: {sum(r['prefix_mismatch'] for r in records.values())} citra",
        f"- Grup duplikat exact: {len(exact_groups)} | pasangan near (hamming <= {args.near_threshold}): {len(near_pairs)}",
        f"- Grup berukuran >1: {len(group_rows)} | konflik label dalam grup: {sum(r['label_conflict'] for r in group_rows)}",
        f"- Status fold (per grup): {dict(status_counts)}",
        f"- Citra dengan fallback lingkaran: {fallback_images} | rata-rata rasio fallback: {mean_fallback:.3f}",
        f"- n_circles vs nnew_count: median selisih {int(np.median([abs(r['n_circles'] - r['nnew_count']) for r in records.values()]))}",
        f"- Padding: {args.padding}" + (f" (warna RGB {pad_rgb}); selisih piksel rata-rata di area konten vs citra bootstrap: "
                                          f"rata-rata {np.mean(content_diff):.3f}, maks {np.max(content_diff):.3f} (0-255, efek kompresi JPEG di tepi)" if constant else
                                          " (pantulan citra; area padding tanpa anotasi)"),
        f"- Padding > 25% luas kanvas: {sum(1 for r in records.values() if 1 - r['pad_w'] * r['pad_h'] / TARGET ** 2 > 0.25)} citra",
        "", "## Fold x label", "", "| fold | L0 | L1 | L2 | L3 | total |", "|---|---|---|---|---|---|",
        *[f"| {r['fold']} | {r['label0']} | {r['label1']} | {r['label2']} | {r['label3']} | {r['total']} |"
          for r in fold_table], "",
        "Catatan: pada mask biner `area == density`, sehingga `morph_density` diganti `morph_components`.",
    ]
    (reports_dir / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if not args.execute:
        print("\nDRY-RUN: laporan ada di", reports_dir, "| tambahkan --execute untuk menulis paket.")
        return 0

    # ---- tulis paket (folder sudah dibuat di awal)
    conflict_groups = {r["group_id"] for r in group_rows if r["label_conflict"]}
    rows = []
    for name in names:
        record = records[name]
        if record["_image_path"] is not None:
            shutil.copy2(record["_image_path"], out_dir / "images" / name)
        shutil.copy2(record["_mask_path"], out_dir / "masks" / (Path(name).stem + ".png"))
        row = {k: v for k, v in record.items() if not k.startswith("_")}
        row.update({"fold": folds[name], "group_id": groups[name], "fold_status": status[name],
                    "dup_label_conflict": int(groups[name] in conflict_groups),
                    "image_path": f"images/{name}", "mask_path": f"masks/{Path(name).stem}.png"})
        rows.append(row)
    fields = ["filename", "label_index", "nnew_count", "n_circles", "count_censored", "fold", "group_id", "fold_status", "dup_label_conflict",
              "image_path", "mask_path", "orig_width", "orig_height", "pad_x0", "pad_y0", "pad_w", "pad_h", "circles_json",
              "morph_area", "morph_components", "morph_cx", "morph_cy", "morph_spread",
              "fallback_annotations", "fallback_ratio", "label_prefix_index", "prefix_mismatch"]
    write_csv(out_dir / "manifest.csv", rows, fields)
    card = {
        "dataset": "ACNE04-v2 (1204)", "n_images": len(rows),
        "label_counts": dict(sorted(label_counts.items())), "image_size": TARGET,
        "resize_mode": "letterbox", "enhancement": "none",
        "padding": args.padding, "pad_color_rgb": list(pad_rgb) if constant else None,
        "pad_box_columns": "pad_x0,pad_y0,pad_w,pad_h (kotak konten pada kanvas 512)",
        "count_target": "nnew_count (Level 3 = tersensor, batas bawah 51; count NNEW L3 diundi acak 51-65)", "hayashi_borders": list(HAYASHI_BORDERS),
        "folds": "official NNEW test folds; grup duplikat satu fold", "n_folds": N_FOLDS,
        "near_duplicate_hamming_threshold": args.near_threshold, "seed": args.seed,
        "code_commit": git_commit(root), "manifest_sha256": sha256_file(out_dir / "manifest.csv"),
        "sources": {"annotations": str(annotations_path), "nnew_dir": str(nnew_dir), "bootstrap": str(bootstrap)},
    }
    (out_dir / "dataset_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print("Paket ditulis:", out_dir)

    if args.zip:
        zip_path = out_dir.parent / args.zip_name
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as archive:
            for path in sorted(out_dir.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(out_dir))
        print("Zip:", zip_path, f"({zip_path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
