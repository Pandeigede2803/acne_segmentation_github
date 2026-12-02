#!/usr/bin/env python3
"""Crop the lesion region from a prepared 512 manifest.

The 512 preprocessing keeps the whole photo, so background and body context can
dominate the classification signal. This step crops a square window around the
annotated lesions instead of using Haar face boxes: QC found Haar sometimes
locking onto an ear or missing close-up faces, which can remove the lesions.

The crop is the lesion bounding box expanded by ``--margin``, with a minimum
side of ``--min-side-ratio`` of the image and a maximum of the full image. Every
annotated lesion pixel is therefore kept. Image and mask use identical geometry;
labels, split, group_id, n_circles and filenames are not changed.

Run this on a non-augmented manifest, then run controlled augmentation on the
cropped manifest.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

SYNTHETIC_MARKERS = ("__offaug_", "__syn_", "__aug_")
IMAGE_FIELDS = ("preprocessed_path", "image_path")
MASK_FIELDS = ("mask_path", "refined_mask", "circle_mask")
NEW_FIELDS = ["lesion_crop_box", "lesion_crop_empty_mask", "lesion_crop_expand",
              "lesion_crop_side_ratio", "lesion_crop_source_image"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def first_present(row: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = (row.get(key) or "").strip()
        if value:
            return value
    return ""


def resolve(raw: str, manifest_dir: Path, fallback_dir: Path | None) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = manifest_dir / path
    if path.is_file():
        return path
    if fallback_dir is not None and (fallback_dir / Path(raw).name).is_file():
        return fallback_dir / Path(raw).name
    raise FileNotFoundError(f"File tidak ditemukan: {raw}")


def lesion_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Bounding box (left, top, width, height) of mask pixels above 127."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(cols[0]), int(cols[-1]) + 1
    return left, top, right - left, bottom - top


def square_crop_box(bbox: tuple[int, int, int, int] | None, width: int, height: int,
                    margin: float, min_side_ratio: float) -> tuple[int, int, int, int]:
    """Square box around bbox, expanded and clamped to the image."""
    base = max(width, height) if bbox is None else max(bbox[2], bbox[3])
    side = base * (1.0 + 2.0 * margin) if bbox is not None else float(min(width, height))
    side = max(side, min_side_ratio * min(width, height))
    side = min(side, float(min(width, height)))
    side = max(1.0, side)
    if bbox is None:
        center_x, center_y = width / 2.0, height / 2.0
    else:
        center_x = bbox[0] + bbox[2] / 2.0
        center_y = bbox[1] + bbox[3] / 2.0
    left = int(round(center_x - side / 2.0))
    top = int(round(center_y - side / 2.0))
    size = int(round(side))
    left = min(max(0, left), width - size)
    top = min(max(0, top), height - size)
    return left, top, size, size


def crop_and_resize(image: Image.Image, mask: Image.Image, box: tuple[int, int, int, int],
                    target_size: int) -> tuple[Image.Image, Image.Image]:
    left, top, width, height = box
    if width <= 0 or height <= 0:
        raise ValueError(f"Box crop tidak valid: {box}")
    right, bottom = left + width, top + height
    image_crop = image.convert("RGB").crop((left, top, right, bottom))
    mask_crop = mask.convert("L").crop((left, top, right, bottom))
    if image_crop.size != (target_size, target_size):
        image_crop = image_crop.resize((target_size, target_size), Image.Resampling.LANCZOS)
    if mask_crop.size != (target_size, target_size):
        mask_crop = mask_crop.resize((target_size, target_size), Image.Resampling.NEAREST)
    return image_crop, mask_crop


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path,
                        help="Manifest original train/val/test dengan gambar 512 dan refined mask.")
    parser.add_argument("--output-dir", type=Path,
                        help="Folder output baru; menolak folder yang sudah berisi file.")
    parser.add_argument("--target-size", type=int, default=512)
    parser.add_argument("--margin", type=float, default=0.35,
                        help="Margin di sekitar kotak lesi, fraksi dari sisi kotak (0 sampai 2).")
    parser.add_argument("--min-side-ratio", type=float, default=0.5,
                        help="Sisi minimum crop sebagai fraksi sisi terpendek gambar.")
    parser.add_argument("--image-dir", type=Path, default=None,
                        help="Folder cadangan bila path gambar tidak ditemukan.")
    parser.add_argument("--mask-dir", type=Path, default=None,
                        help="Folder cadangan bila path mask tidak ditemukan.")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        empty = np.zeros((100, 100), dtype=np.uint8)
        assert lesion_bbox(empty) is None
        assert square_crop_box(None, 100, 100, 0.35, 0.5) == (0, 0, 100, 100)
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[40:60, 30:50] = 255
        assert lesion_bbox(mask) == (30, 40, 20, 20)
        box = square_crop_box(lesion_bbox(mask), 100, 100, 0.35, 0.5)
        assert box == (15, 25, 50, 50)
        image = Image.new("RGB", (100, 100), (10, 20, 30))
        cropped_image, cropped_mask = crop_and_resize(
            image, Image.fromarray(mask), box, 64)
        assert cropped_image.size == (64, 64) and cropped_mask.size == (64, 64)
        print("PASS self-test: crop geometry")
        return

    if args.manifest is None or args.output_dir is None:
        raise SystemExit("Provide --manifest and --output-dir (or use --self-test).")
    if not 0.0 <= args.margin <= 2.0:
        raise ValueError("--margin harus antara 0 dan 2.")
    if not 0.0 < args.min_side_ratio <= 1.0:
        raise ValueError("--min-side-ratio harus di antara 0 dan 1.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"{args.output_dir} sudah berisi file. Pakai folder baru.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_out = args.output_dir / "images"
    mask_out = args.output_dir / "masks"
    image_out.mkdir(exist_ok=True)
    mask_out.mkdir(exist_ok=True)

    manifest_dir = args.manifest.parent
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise ValueError(f"Manifest kosong: {args.manifest}")
    if not {"filename", "label_index", "split"} <= set(fields):
        raise KeyError("Manifest butuh filename, label_index, split.")
    if any((row.get("augmentation_source") or "").strip() for row in rows) or any(
            marker in row["filename"] for row in rows for marker in SYNTHETIC_MARKERS):
        raise ValueError("Manifest memuat baris sintetis; jalankan crop sebelum augmentasi.")

    output_rows: list[dict] = []
    empty_masks = 0
    side_ratios: list[float] = []
    for number, row in enumerate(rows, start=1):
        image_raw = first_present(row, IMAGE_FIELDS)
        mask_raw = first_present(row, MASK_FIELDS)
        if not image_raw or not mask_raw:
            raise KeyError(f"Baris tanpa path gambar/mask: {row.get('filename')}")
        image_path = resolve(image_raw, manifest_dir, args.image_dir)
        mask_path = resolve(mask_raw, manifest_dir, args.mask_dir)

        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        with Image.open(mask_path) as opened:
            mask = opened.convert("L")
        if image.size != mask.size:
            raise ValueError(f"Ukuran gambar dan mask berbeda untuk {row['filename']}: "
                             f"{image.size} vs {mask.size}")

        width, height = image.size
        mask_array = np.asarray(mask)
        bbox = lesion_bbox(mask_array)
        if bbox is None:
            empty_masks += 1
        box = square_crop_box(bbox, width, height, args.margin, args.min_side_ratio)
        cropped_image, cropped_mask = crop_and_resize(image, mask, box, args.target_size)

        stem = Path(row["filename"]).stem
        new_image = image_out / f"{stem}.jpg"
        new_mask = mask_out / f"{stem}.png"
        cropped_image.save(new_image, quality=95)
        cropped_mask.save(new_mask)

        updated = dict(row)
        updated["preprocessed_path"] = str(new_image.resolve())
        updated["refined_mask"] = str(new_mask.resolve())
        updated["lesion_crop_box"] = " ".join(str(value) for value in box)
        updated["lesion_crop_empty_mask"] = int(bbox is None)
        updated["lesion_crop_expand"] = args.margin
        updated["lesion_crop_side_ratio"] = round(box[2] / min(width, height), 4)
        updated["lesion_crop_source_image"] = str(image_path)
        output_rows.append(updated)
        side_ratios.append(box[2] / min(width, height))
        if number % 50 == 0 or number == len(rows):
            print(f"[{number}/{len(rows)}] crop selesai | mask kosong={empty_masks}")

    output_fields = fields + [key for key in NEW_FIELDS if key not in fields]
    manifest_out = args.output_dir / "lesion_crop_manifest.csv"
    with manifest_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)

    splits: dict[str, int] = {}
    for row in output_rows:
        splits[row["split"]] = splits.get(row["split"], 0) + 1
    provenance = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_manifest": str(args.manifest.resolve()),
        "source_manifest_sha256": sha256_file(args.manifest),
        "output_manifest": str(manifest_out.resolve()),
        "target_size": args.target_size,
        "margin": args.margin,
        "min_side_ratio": args.min_side_ratio,
        "rows": len(output_rows),
        "splits": splits,
        "empty_masks_fallback_full_image": empty_masks,
        "mean_side_ratio": round(sum(side_ratios) / len(side_ratios), 4),
        "min_side_ratio_observed": round(min(side_ratios), 4),
        "max_side_ratio_observed": round(max(side_ratios), 4),
        "note": "Crop berbasis bounding box lesi pada mask; semua piksel lesi dipertahankan. "
                "Label/split/group/count tidak diubah.",
    }
    (args.output_dir / "lesion_crop_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print("PASS:", splits)
    print("Manifest:", manifest_out)
    print(f"Mask kosong (crop gambar penuh): {empty_masks}/{len(output_rows)}")


if __name__ == "__main__":
    main()
