#!/usr/bin/env python3
"""Perbaiki path absolut lokal di manifest agar cocok dengan Drive/Colab.

Contoh pemakaian di Colab setelah Drive ter-mount:

    python fix_manifest_paths.py \
        --root "/content/drive/MyDrive/acne_project/output/fresh_amfm_60_40_no_val_50e_01" \
        --apply --check

Default: dry-run (hanya menampilkan file yang akan diubah).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

DEFAULT_OLD_REPO = Path("/Users/macbookprom1/Kuliah s2/dataset-acne/acne_segmentation_github")
DEFAULT_REPO_PREFIX = "/content/acne_segmentation_github_fresh"
DEFAULT_IMAGES_PREFIX = "/content/drive/MyDrive/dataset-acne/datasetacne04/Classification/JPEGImages"
DEFAULT_ACNE04V2_PREFIX = "/content/drive/MyDrive/dataset-acne/acne04v2"


def build_mapping(args, root: Path) -> list[tuple[str, str]]:
    old_repo = args.old_repo.expanduser()
    old_exp = (args.old_exp or old_repo / "output" / root.name).expanduser()
    return [
        (str(old_exp), str(root)),
        (str(old_repo / "datasetacne04/Classification/JPEGImages"), args.images_prefix),
        (str(old_repo.parent / "acne04v2"), args.acne04v2_prefix),
        (str(old_repo), args.repo_prefix),
    ]


def rewrite_files(root: Path, mapping: list[tuple[str, str]], apply: bool) -> int:
    changed = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".json"}:
            continue
        text = path.read_text(encoding="utf-8")
        updated = text
        for old, new in mapping:
            updated = updated.replace(old, new)
        if updated == text:
            continue
        changed += 1
        print(("[APPLY] " if apply else "[DRY-RUN] ") + str(path.relative_to(root)))
        if apply:
            path.write_text(updated, encoding="utf-8")
    return changed


def check_manifest(path: Path) -> tuple[int, list[str]]:
    if not path.is_file():
        return 0, [f"manifest tidak ada: {path}"]
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    missing = []
    for row in rows:
        for key in ("preprocessed_path", "refined_mask"):
            value = (row.get(key) or "").strip()
            if value and not Path(value).is_file():
                missing.append(value)
    return len(rows), missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True,
                        help="Folder experiment di Drive/Colab.")
    parser.add_argument("--old-repo", type=Path, default=DEFAULT_OLD_REPO)
    parser.add_argument("--old-exp", type=Path, default=None,
                        help="Default: <old-repo>/output/<nama folder root>.")
    parser.add_argument("--repo-prefix", default=DEFAULT_REPO_PREFIX)
    parser.add_argument("--images-prefix", default=DEFAULT_IMAGES_PREFIX)
    parser.add_argument("--acne04v2-prefix", default=DEFAULT_ACNE04V2_PREFIX)
    parser.add_argument("--apply", action="store_true", help="Tulis perubahan (default dry-run).")
    parser.add_argument("--check", action="store_true",
                        help="Setelah apply, cek semua preprocessed_path/refined_mask ada.")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"[ERROR] Folder tidak ditemukan: {root}")

    mapping = build_mapping(args, root)
    changed = rewrite_files(root, mapping, args.apply)
    print(f"\nFile diubah: {changed} (mode: {'apply' if args.apply else 'dry-run'})")

    if args.check and args.apply:
        aug = root / "augmentation_target300_cap7/controlled_aug_manifest.csv"
        split = root / "split_60_40_no_val/split_manifest.csv"
        for manifest in (aug, split):
            total, missing = check_manifest(manifest)
            print(f"{manifest.relative_to(root)}: {total} baris | file hilang: {len(missing)}")
            for value in missing[:5]:
                print("  -", value)
        print("Kalau 0 file hilang, manifest siap dipakai training di Colab.")


if __name__ == "__main__":
    main()
