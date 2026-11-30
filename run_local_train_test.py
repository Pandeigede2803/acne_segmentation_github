#!/usr/bin/env python3
"""Runner training + testing ACNE04-v2 hybrid AMFM (lokal/Colab).

Default path di blok KONFIGURASI menunjuk ke paket Drive hasil prep. Di Colab:

    !ACNE_PROJECT_DIR=/content/acne_segmentation_github_fresh \\
      python "/content/drive/MyDrive/acne_project/output/fresh_amfm_60_40_no_val_50e_01/run_local_train_test.py" \\
      --stage train --allow-train

    !ACNE_PROJECT_DIR=/content/acne_segmentation_github_fresh \\
      python "/content/drive/MyDrive/acne_project/output/fresh_amfm_60_40_no_val_50e_01/run_local_train_test.py" \\
      --stage test

Path juga bisa di-override lewat CLI tanpa mengedit file, misalnya:
    python run_local_train_test.py --stage test \\
        --manifest /path/manifest.csv --run-dir /path/training_runs/run01
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ===================== KONFIGURASI (ISI MANUAL) =====================
# Manifest yang dipakai training (wajib). Default: folder Drive hasil prep.
TRAIN_MANIFEST = Path(r"/content/drive/MyDrive/acne_project/output/fresh_amfm_60_40_no_val_50e_01/augmentation_target300_cap7/controlled_aug_manifest.csv")

# Manifest split asli untuk evaluasi (opsional).
EVAL_MANIFEST = Path(r"/content/drive/MyDrive/acne_project/output/fresh_amfm_60_40_no_val_50e_01/split_60_40_no_val/split_manifest.csv")

# Folder output training + testing.
RUN_DIR = Path(r"/content/drive/MyDrive/acne_project/output/fresh_amfm_60_40_no_val_50e_01/training_runs/fresh_amfm_60_40_no_val_50e_01")

# Checkpoint untuk testing. None = RUN_DIR/best_model.pt
CHECKPOINT = None
# ====================================================================

# Folder repo yang berisi scripts/. Bisa dioverride lewat env ACNE_PROJECT_DIR.
PROJECT_DIR = Path(os.environ.get("ACNE_PROJECT_DIR", Path(__file__).resolve().parent)).expanduser()
SCRIPTS_DIR = PROJECT_DIR / "scripts"
TRAIN_SCRIPT = SCRIPTS_DIR / "train_proposal_hybrid_resnet50_malds.py"
INFER_SCRIPT = SCRIPTS_DIR / "infer_testing_images.py"
EVAL_SCRIPT = SCRIPTS_DIR / "evaluate_final_experiment.py"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Training + testing lokal untuk ACNE04-v2 hybrid AMFM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--stage", choices=("train", "test", "all"), default="all")
    parser.add_argument("--manifest", type=Path, default=TRAIN_MANIFEST,
                        help="Manifest training (default: TRAIN_MANIFEST di file ini).")
    parser.add_argument("--eval-manifest", type=Path, default=EVAL_MANIFEST,
                        help="Manifest split asli untuk evaluasi (opsional).")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR,
                        help="Folder output training/testing.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT,
                        help="Checkpoint testing (default: RUN_DIR/best_model.pt).")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--phase1-epochs", type=int, default=30)
    parser.add_argument("--phase2-epochs", type=int, default=20)
    parser.add_argument("--phase1-lr", type=float, default=1e-3)
    parser.add_argument("--phase2-lr", type=float, default=1e-4)
    parser.add_argument("--count-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--input-normalization", choices=("auto", "none", "imagenet"),
                        default="auto")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Jangan pakai bobot ImageNet (default: pretrained).")
    parser.add_argument("--allow-train", action="store_true",
                        help="Wajib ditambahkan agar training berjalan.")
    parser.add_argument("--force-test", action="store_true",
                        help="Hapus isi test_inference/ dan test_report/ sebelum testing.")
    return parser


def reject_placeholder(value, label: str) -> None:
    if value is not None and "ISI_" in str(value).upper():
        raise SystemExit(
            f"[ERROR] {label} belum diisi. Edit blok KONFIGURASI di run_local_train_test.py "
            "atau lewatkan nilainya via argumen CLI."
        )


def require_file(value, label: str) -> Path:
    path = Path(value).expanduser()
    if not str(value).strip() or not path.is_file():
        raise SystemExit(f"[ERROR] {label} tidak ditemukan: {path}")
    return path


def find_experiment_root(manifest: Path) -> Path:
    for parent in [manifest.parent, *manifest.parents]:
        if (parent / "bootstrap_v2").is_dir():
            return parent
    return manifest.parent


def repair_manifest_paths(experiment_root: Path) -> int:
    """Ganti path absolut mesin lama di manifest dengan lokasi folder ini."""
    manifest = experiment_root / "augmentation_target300_cap7/controlled_aug_manifest.csv"
    if not manifest.is_file():
        return 0
    rows = list(csv.DictReader(manifest.open(newline="", encoding="utf-8")))
    old_roots = set()
    for row in rows:
        for key in ("preprocessed_path", "refined_mask"):
            value = row.get(key) or ""
            for marker in ("/bootstrap_v2/", "/augmentation_target300_cap7/"):
                if marker in value and not Path(value).is_file():
                    old_roots.add(value.split(marker)[0])
    if not old_roots:
        return 0
    changed = 0
    for path in experiment_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".json"}:
            continue
        text = path.read_text(encoding="utf-8")
        updated = text
        for old in old_roots:
            updated = updated.replace(old, str(experiment_root))
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            changed += 1
    return changed


def check_environment() -> None:
    missing = [path for path in (TRAIN_SCRIPT, INFER_SCRIPT, EVAL_SCRIPT) if not path.is_file()]
    if missing:
        raise SystemExit(f"[ERROR] Script tidak ditemukan di {SCRIPTS_DIR}: {[p.name for p in missing]}")
    needed = (("torch", "torch"), ("torchvision", "torchvision"),
              ("numpy", "numpy"), ("PIL", "Pillow"))
    absent = [package for module, package in needed if importlib.util.find_spec(module) is None]
    if absent:
        raise SystemExit(
            f"[ERROR] Kernel {sys.executable} belum punya: {', '.join(absent)}. "
            "Pakai venv yang sudah terpasang torch, misalnya "
            f"{PROJECT_DIR.parent / '.venv' / 'bin' / 'python'}."
        )


def run_train(args, manifest: Path, run_dir: Path) -> None:
    if not args.allow_train:
        raise SystemExit("[ERROR] Training terkunci. Tambahkan --allow-train secara sengaja.")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"[ERROR] RUN_DIR tidak kosong: {run_dir}. Gunakan folder baru.")

    cmd = [sys.executable, "-u", str(TRAIN_SCRIPT),
           "--manifest", str(manifest), "--output-dir", str(run_dir),
           "--image-size", str(args.image_size), "--batch-size", str(args.batch_size),
           "--phase1-epochs", str(args.phase1_epochs), "--phase2-epochs", str(args.phase2_epochs),
           "--phase1-lr", str(args.phase1_lr), "--phase2-lr", str(args.phase2_lr),
           "--variant", "proposed", "--label-distribution", "malds",
           "--class-weighting", "none", "--count-head", "--count-weight", str(args.count_weight),
           "--count-loss", "smooth_l1", "--no-validation", "--skip-test-eval",
           "--seed", str(args.seed), "--device", str(args.device),
           "--num-workers", str(args.num_workers)]
    if not args.no_pretrained:
        cmd.append("--pretrained")

    print("\n=== TRAINING ===")
    print("$", " ".join(cmd))
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "training.log"
    print("Log per epoch:", log_path)
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            exit_code = process.wait()
    if exit_code:
        raise subprocess.CalledProcessError(exit_code, cmd)

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["config"]["count_head"] is True
    assert metrics["config"]["no_validation"] is True
    assert metrics["checkpoint_selection"] == "final_epoch_no_validation"
    assert metrics["test_metrics"] is None
    assert metrics["epochs_completed"] == args.phase1_epochs + args.phase2_epochs
    assert metrics["best_epoch"] == metrics["epochs_completed"]
    print(f"Training selesai | epoch {metrics['best_epoch']} | "
          f"optimizer steps {metrics['optimizer_steps_total']}")


def run_test(args, manifest: Path, run_dir: Path) -> None:
    checkpoint = Path(args.checkpoint).expanduser() if args.checkpoint else run_dir / "best_model.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"[ERROR] Checkpoint tidak ditemukan: {checkpoint}")

    metrics_path = checkpoint.parent / "metrics.json"
    if not metrics_path.is_file():
        metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file() and args.input_normalization == "auto":
        raise SystemExit(
            "[ERROR] metrics.json tidak ditemukan. Sediakan metrics.json atau set "
            "--input-normalization imagenet / none."
        )

    pred_dir = run_dir / "test_inference"
    report_dir = run_dir / "test_report"
    if (pred_dir.exists() and any(pred_dir.iterdir())) or (report_dir.exists() and any(report_dir.iterdir())):
        if not args.force_test:
            raise SystemExit(
                f"[ERROR] {pred_dir} atau {report_dir} sudah berisi output. "
                "Tambahkan --force-test untuk menghapus dan mengulang."
            )
        shutil.rmtree(pred_dir, ignore_errors=True)
        shutil.rmtree(report_dir, ignore_errors=True)

    infer_cmd = [sys.executable, "-u", str(INFER_SCRIPT),
                 "--manifest", str(manifest), "--checkpoint", str(checkpoint),
                 "--output-dir", str(pred_dir), "--split", "test",
                 "--image-size", str(args.image_size), "--model-type", "proposal",
                 "--input-normalization", str(args.input_normalization),
                 "--variant", "auto", "--device", str(args.device)]
    print("\n=== INFERENCE TEST ===")
    print("$", " ".join(infer_cmd))
    subprocess.run(infer_cmd, check=True)

    eval_cmd = [sys.executable, "-u", str(EVAL_SCRIPT),
                "--predictions", str(pred_dir / "testing_predictions.csv"),
                "--output-dir", str(report_dir), "--bootstrap", "2000", "--seed", str(args.seed),
                "--title", "Final test evaluation"]
    if metrics_path.is_file():
        eval_cmd += ["--metrics", str(metrics_path)]
    if args.eval_manifest is not None:
        eval_cmd += ["--manifest", str(require_file(args.eval_manifest, "EVAL_MANIFEST"))]
    print("\n=== EVALUASI TEST ===")
    print("$", " ".join(eval_cmd))
    subprocess.run(eval_cmd, check=True)

    result = json.loads((report_dir / "test_metrics.json").read_text(encoding="utf-8"))
    print(f"\nTest Macro F1: {result['macro_f1']:.4f} | Accuracy: {result['accuracy']:.4f}")
    print("Per-class report:")
    print((report_dir / "classification_report.csv").read_text(encoding="utf-8"))
    print("Count head:", result.get("counting"))
    print("Artifacts:", report_dir)


def main() -> None:
    args = build_parser().parse_args()
    reject_placeholder(args.manifest, "TRAIN_MANIFEST / --manifest")
    reject_placeholder(args.run_dir, "RUN_DIR / --run-dir")
    if args.eval_manifest is not None:
        reject_placeholder(args.eval_manifest, "EVAL_MANIFEST / --eval-manifest")
    if args.checkpoint is not None:
        reject_placeholder(args.checkpoint, "CHECKPOINT / --checkpoint")

    check_environment()
    manifest = require_file(args.manifest, "TRAIN_MANIFEST")
    run_dir = Path(args.run_dir).expanduser()
    run_dir.parent.mkdir(parents=True, exist_ok=True)

    experiment_root = find_experiment_root(manifest)
    repaired = repair_manifest_paths(experiment_root)
    if repaired:
        print(f"Path manifest diperbaiki otomatis: {repaired} file di {experiment_root}")

    print("Scripts :", SCRIPTS_DIR)
    print("Manifest:", manifest)
    print("Run dir :", run_dir)
    print("Device  :", args.device)

    if args.stage in {"train", "all"}:
        run_train(args, manifest, run_dir)
    if args.stage in {"test", "all"}:
        run_test(args, manifest, run_dir)


if __name__ == "__main__":
    main()
