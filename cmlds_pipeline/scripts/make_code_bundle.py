#!/usr/bin/env python3
"""Buat cmlds_code.zip: kode minimum untuk Colab (tanpa perlu git push).

Susunan di dalam zip meniru repo, sehingga train_cmlds.py menemukan scripts/ lewat jalur relatifnya:
  scripts/lds_targets.py
  scripts/train_proposal_hybrid_resnet50_malds.py   (hanya diimpor: encoder/decoder)
  cmlds_pipeline/scripts/{train_cmlds,evaluate_pooled,make_visuals}.py
  cmlds_pipeline/configs/protocol.json

Jalankan lokal:  ../.venv/bin/python cmlds_pipeline/scripts/make_code_bundle.py
Unggah cmlds_code.zip ke Drive bersama cmlds_package.zip.
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FILES = [
    "scripts/lds_targets.py",
    "scripts/train_proposal_hybrid_resnet50_malds.py",
    "cmlds_pipeline/scripts/train_cmlds.py",
    "cmlds_pipeline/scripts/evaluate_pooled.py",
    "cmlds_pipeline/scripts/make_visuals.py",
    "cmlds_pipeline/configs/protocol.json",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "cmlds_pipeline" / "data" / "cmlds_code.zip")
    args = parser.parse_args()
    missing = [f for f in FILES if not (REPO / f).is_file()]
    if missing:
        raise SystemExit(f"File tidak ada: {missing}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            data = (REPO / name).read_bytes()
            manifest[name] = hashlib.sha256(data).hexdigest()[:16]
            archive.writestr(name, data)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"Bundel kode: {args.out} ({args.out.stat().st_size / 1e3:.0f} KB)")
    for name, short in manifest.items():
        print(f"  {short}  {name}")
    print(f"SHA-256 bundel: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
