#!/usr/bin/env python3
"""Buat refined_manifest_v2.csv dari citra + anotasi v2 + daftar NNEW.

Dipakai kalau `step36_full_v2/refined_manifest_v2.csv` belum ada, tanpa harus
mengulang Step 31/34. Script ini:

1. Membaca nama citra dari Acne04-v2_annotations.json.
2. Mengambil label/split dari NNEW fold (default fold 0).
3. Menulis base_manifest.csv.
4. Menjalankan refine_masks_color_v2.py untuk seluruh citra (per-level 0).
5. Memastikan refined_manifest_v2.csv terbentuk.

Default DRY-RUN. Tambahkan --execute untuk benar-benar memproses 1.204 citra.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import uuid
from collections import Counter
from pathlib import Path

LABELS = ["levle0", "levle1", "levle2", "levle3"]


def read_nnew(path: Path) -> dict[str, tuple[int, int]]:
    rows: dict[str, tuple[int, int]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"Baris NNEW tidak valid: {line!r}")
            name, label, count = parts
            rows[name] = (int(label), int(count))
    return rows


def build_base_manifest(annotations: Path, classification_dir: Path,
                        fold: int) -> list[dict[str, str]]:
    payload = json.loads(annotations.read_text(encoding="utf-8"))
    names = [image["file_name"] for image in payload["images"]]
    trainval = read_nnew(classification_dir / f"NNEW_trainval_{fold}.txt")
    test = read_nnew(classification_dir / f"NNEW_test_{fold}.txt")

    rows: list[dict[str, str]] = []
    missing: list[str] = []
    for name in names:
        if name in trainval:
            label, count = trainval[name]
            split = "train"
        elif name in test:
            label, count = test[name]
            split = "test"
        else:
            missing.append(name)
            continue
        rows.append({
            "filename": name,
            "label_name": LABELS[label],
            "label_index": str(label),
            "split": split,
            "nnew_count": str(count),
        })
    if missing:
        raise ValueError(f"{len(missing)} citra v2 tidak ada di NNEW fold {fold}: {missing[:5]}")
    split_order = {"train": 0, "test": 1}
    rows.sort(key=lambda row: (split_order.get(row["split"], 9),
                               row["label_index"], row["filename"]))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scripts-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--classification-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--sigma", type=float, default=1.2)
    parser.add_argument("--morph-kernel", type=int, default=1)
    parser.add_argument("--min-candidate-ratio", type=float, default=0.02)
    parser.add_argument("--annulus-radius-factor", type=float, default=3.0)
    parser.add_argument("--min-valid-pixels", type=int, default=10)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    refine = args.scripts_dir / "refine_masks_color_v2.py"
    for path, label in ((refine, "refine_masks_color_v2.py"),
                        (args.annotations, "annotations"),
                        (args.image_dir, "image dir"),
                        (args.classification_dir / f"NNEW_trainval_{args.fold}.txt", "NNEW trainval"),
                        (args.classification_dir / f"NNEW_test_{args.fold}.txt", "NNEW test")):
        if not path.exists():
            raise FileNotFoundError(f"{label} tidak ada: {path}")
    if not args.image_dir.is_dir():
        raise FileNotFoundError(f"image dir bukan folder: {args.image_dir}")
    # refine_masks_color_v2.py refuses *any existing* output directory. Keep
    # its input manifest as a sibling, not inside the output directory.
    if args.output_dir.exists():
        raise FileExistsError(f"Output dir harus belum ada: {args.output_dir}")

    rows = build_base_manifest(args.annotations, args.classification_dir, args.fold)
    expected_names = {row["filename"] for row in rows}
    image_paths = [path for path in args.image_dir.rglob("*")
                   if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}]
    by_name: dict[str, list[Path]] = {}
    for path in image_paths:
        by_name.setdefault(path.name, []).append(path)
    duplicate_names = sorted(name for name, paths in by_name.items() if len(paths) > 1
                             and name in expected_names)
    if duplicate_names:
        raise ValueError(f"Nama gambar ambigu/duplikat: {duplicate_names[:10]}")
    missing_images = sorted(expected_names - set(by_name))
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} dari {len(expected_names)} gambar anotasi tidak ada "
            f"di {args.image_dir}; contoh: {missing_images[:10]}")

    counts = Counter(row["split"] for row in rows)
    print(f"Citra v2: {len(rows)} | train {counts['train']} | test {counts['test']}")
    print("Distribusi label:", dict(sorted(Counter(row["label_name"] for row in rows).items())))

    if not args.execute:
        print("[DRY-RUN] Base manifest akan ditulis ke:", args.output_dir / "base_manifest.csv")
        print("[DRY-RUN] Lalu refine_masks_color_v2.py akan memproses", len(rows), "citra.")
        print("Tambahkan --execute untuk menjalankan.")
        return 0

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    base_manifest = args.output_dir.parent / (
        f".{args.output_dir.name}.base_manifest_{uuid.uuid4().hex}.csv")
    with base_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "filename", "label_name", "label_index", "split", "nnew_count"])
        writer.writeheader()
        writer.writerows(rows)

    command = [
        sys.executable, "-u", str(refine),
        "--image-dir", str(args.image_dir),
        "--annotations", str(args.annotations),
        "--manifest", str(base_manifest),
        "--per-level", "0",
        "--levels", ",".join(reversed(LABELS)),
        "--output-dir", str(args.output_dir),
        "--sigma", str(args.sigma),
        "--morph-kernel", str(args.morph_kernel),
        "--min-candidate-ratio", str(args.min_candidate_ratio),
        "--annulus-radius-factor", str(args.annulus_radius_factor),
        "--min-valid-pixels", str(args.min_valid_pixels),
        "--grid-samples", "0", "--no-overlays",
    ]
    if args.max_images > 0:
        command += ["--max-images", str(args.max_images)]
    print("\n$ " + " ".join(command))
    try:
        result = subprocess.run(command)
        if result.returncode:
            raise RuntimeError(f"refine_masks_color_v2.py gagal (exit {result.returncode}).")
    finally:
        base_manifest.unlink(missing_ok=True)

    manifest = args.output_dir / "refined_manifest_v2.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest output tidak terbentuk: {manifest}")
    print("\nManifest siap:", manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
