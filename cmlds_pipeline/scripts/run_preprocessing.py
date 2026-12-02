#!/usr/bin/env python3
"""Preprocessing LOKAL satu perintah: foto asli -> paket data siap unggah ke Colab.

Tahap 1 (refine)  : scripts/bootstrap_v2_manifest.py -> refine_masks_color_v2.py
                    foto asli -> letterbox 512 (warna asli, TANPA enhancement) + refined mask
                    + circle mask. Parameter sama persis dengan run sebelumnya.
Tahap 2 (package) : cmlds_pipeline/scripts/build_package.py
                    gabung NNEW (label+count), grup duplikat, fold, lingkaran, morfologi -> zip.
Verifikasi        : bandingkan hasil tahap 1 dengan bootstrap_v2 lama (hash per file) agar
                    terbukti identik / selisihnya diketahui.

Default DRY-RUN (hanya menampilkan rencana). Tambahkan --execute untuk menjalankan.
Training/testing/evaluasi dilakukan di Colab, bukan di sini.

Contoh:
  ../.venv/bin/python cmlds_pipeline/scripts/run_preprocessing.py
  ../.venv/bin/python cmlds_pipeline/scripts/run_preprocessing.py --execute
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
PIPELINE = HERE.parents[1]
REPO = HERE.parents[2]
DATASET_ROOT = REPO.parent
OLD_BOOTSTRAP = REPO / "output" / "fresh_amfm_60_40_no_val_50e_01" / "bootstrap_v2"

# Parameter run lama (bootstrap_v2/config.json).
REFINE_PARAMS = {"sigma": "1.2", "morph-kernel": "1", "min-candidate-ratio": "0.02",
                 "annulus-radius-factor": "3.0", "min-valid-pixels": "10"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_inside(path: Path, parent: Path) -> None:
    """Penjaga: hanya boleh menghapus di dalam cmlds_pipeline/data."""
    if parent.resolve() not in path.resolve().parents:
        raise SystemExit(f"Menolak menghapus di luar {parent}: {path}")


def run(cmd: list, log: list[dict]) -> None:
    printable = " ".join(str(part) for part in cmd)
    print("$", printable, flush=True)
    started = time.time()
    subprocess.run([str(part) for part in cmd], check=True)
    log.append({"cmd": printable, "seconds": round(time.time() - started, 1)})


def compare_with_old(new_dir: Path, old_dir: Path, sample: int) -> dict:
    """Bandingkan hash file hasil tahap 1 dengan bootstrap_v2 lama."""
    report = {}
    for sub, pattern in (("preprocessed_images", "*.jpg"), ("v2_masks", "*.png"), ("circle_masks", "*.png")):
        new_files = sorted((new_dir / sub).glob(pattern))
        if sample:
            new_files = new_files[:sample]
        same = different = missing = 0
        examples = []
        for path in new_files:
            old = old_dir / sub / path.name
            if not old.is_file():
                missing += 1
            elif sha256_file(path) == sha256_file(old):
                same += 1
            else:
                different += 1
                if len(examples) < 5:
                    examples.append(path.name)
        report[sub] = {"checked": len(new_files), "identical": same, "different": different,
                       "missing_in_old": missing, "different_examples": examples}
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("all", "refine", "package"), default="all")
    parser.add_argument("--execute", action="store_true", help="Jalankan (default dry-run)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Hapus hasil lama di cmlds_pipeline/data (preprocess_v2, package, zip)")
    parser.add_argument("--image-dir", type=Path, default=REPO / "datasetacne04" / "Classification" / "JPEGImages")
    parser.add_argument("--annotations", type=Path, default=DATASET_ROOT / "acne04v2" / "Acne04-v2_annotations.json")
    parser.add_argument("--classification-dir", type=Path, default=DATASET_ROOT / "acne04v2" / "klasifikasi")
    parser.add_argument("--work-dir", type=Path, default=PIPELINE / "data",
                        help="Folder kerja (preprocess_v2/, package/, reports/)")
    parser.add_argument("--old-bootstrap", type=Path, default=OLD_BOOTSTRAP,
                        help="Hasil lama untuk perbandingan hash (lewati jika tidak ada)")
    parser.add_argument("--max-images", type=int, default=0, help="Uji cepat tahap refine (tahap package butuh 1204)")
    parser.add_argument("--compare-sample", type=int, default=0, help="0 = bandingkan semua file")
    parser.add_argument("--near-threshold", type=int, default=2)
    parser.add_argument("--padding", choices=("reflect", "constant"), default="reflect",
                        help="reflect = paket v1 (pantulan, identik run lama); constant = paket v2pad "
                             "(padding warna konstan; hasil tahap refine yang sudah ada dipakai ulang)")
    parser.add_argument("--pad-color", default="124,116,104", help="RGB padding konstan")
    args = parser.parse_args()

    work = args.work_dir
    refine_dir = work / "preprocess_v2"
    package_dir = work / "package"
    zip_path = work / "cmlds_package.zip"
    reports = work / "reports"
    scripts = REPO / "scripts"

    for label, path in (("image-dir", args.image_dir), ("annotations", args.annotations),
                        ("classification-dir", args.classification_dir),
                        ("refine script", scripts / "refine_masks_color_v2.py"),
                        ("bootstrap script", scripts / "bootstrap_v2_manifest.py")):
        if not path.exists():
            raise SystemExit(f"{label} tidak ditemukan: {path}")

    constant = args.padding == "constant"
    if constant:
        package_dir, zip_path, reports = work / "package_v2pad", work / "cmlds_package_v2pad.zip", work / "reports_v2pad"
    reuse_refine = constant and (refine_dir / "refined_manifest_v2.csv").is_file()
    do_refine = args.stage in ("all", "refine") and not reuse_refine
    do_package = args.stage in ("all", "package")
    if reuse_refine:
        print(f"Memakai ulang hasil tahap refine yang ada: {refine_dir}")
    if do_package and args.max_images:
        raise SystemExit("--max-images hanya untuk uji tahap refine (--stage refine).")

    print("Rencana:")
    print(f"  tahap 1 refine : {args.image_dir} -> {refine_dir}" if do_refine else "  tahap 1 refine : dilewati")
    print(f"  tahap 2 package: {refine_dir} -> {package_dir} + {zip_path.name}" if do_package else "  tahap 2 package: dilewati")
    print("  parameter refine:", REFINE_PARAMS)
    targets = ([refine_dir] if do_refine else []) + ([package_dir, zip_path] if do_package else [])
    existing = [t for t in targets if t.exists()]
    if existing:
        print("  SUDAH ADA:", [str(t) for t in existing])
        if not args.overwrite:
            print("\nBerhenti: hasil lama sudah ada. Gunakan --overwrite untuk membuat ulang "
                  "(hanya menghapus di dalam folder kerja).")
            return 0 if not args.execute else 1
    if not args.execute:
        print("\nDRY-RUN. Tambahkan --execute untuk menjalankan.")
        return 0

    for target in existing:
        ensure_inside(target, work)
        shutil.rmtree(target) if target.is_dir() else target.unlink()
        print("  dihapus:", target)

    work.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    log: list[dict] = []
    started = time.time()
    summary = {"stage": args.stage, "params": REFINE_PARAMS, "max_images": args.max_images, "padding": args.padding}

    if do_refine:
        cmd = [sys.executable, scripts / "bootstrap_v2_manifest.py",
               "--scripts-dir", scripts, "--image-dir", args.image_dir, "--annotations", args.annotations,
               "--classification-dir", args.classification_dir, "--output-dir", refine_dir, "--fold", 0]
        for key, value in REFINE_PARAMS.items():
            cmd += [f"--{key}", value]
        if args.max_images:
            cmd += ["--max-images", args.max_images]
        cmd.append("--execute")
        run(cmd, log)
        if not (refine_dir / "refined_manifest_v2.csv").is_file():
            raise SystemExit("refined_manifest_v2.csv tidak terbentuk; tahap refine gagal.")
        if args.old_bootstrap.is_dir():
            print("\nMembandingkan dengan bootstrap_v2 lama (hash per file)...", flush=True)
            summary["compare_with_old"] = compare_with_old(refine_dir, args.old_bootstrap, args.compare_sample)
            for sub, info in summary["compare_with_old"].items():
                print(f"  {sub}: identik {info['identical']}/{info['checked']} | beda {info['different']} | "
                      f"tidak ada di lama {info['missing_in_old']}")
        else:
            print("Folder lama tidak ada; perbandingan dilewati.")

    if do_package:
        cmd = [sys.executable, PIPELINE / "scripts" / "build_package.py", "--bootstrap-dir", refine_dir,
               "--out", package_dir, "--reports", reports, "--near-threshold", args.near_threshold,
               "--execute", "--zip", "--zip-name", zip_path.name]
        if constant:
            cmd += ["--padding", "constant", "--pad-color", args.pad_color, "--image-dir", args.image_dir]
        run(cmd, log)
        summary["package"] = str(package_dir)
        summary["zip"] = str(zip_path)
        summary["zip_mb"] = round(zip_path.stat().st_size / 1e6, 1) if zip_path.is_file() else None
        summary["zip_sha256"] = sha256_file(zip_path) if zip_path.is_file() else None

    summary["commands"] = log
    summary["total_seconds"] = round(time.time() - started, 1)
    record_name = "preprocessing_run_v2pad.json" if constant else "preprocessing_run.json"
    (reports / record_name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSelesai dalam {summary['total_seconds']} detik. Catatan: {reports / record_name}")
    if do_package:
        print(f"Unggah ke Drive: {zip_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
