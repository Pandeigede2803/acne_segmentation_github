#!/usr/bin/env python3
"""Fresh end-to-end E5a 100-epoch run: Step 42 -> 48 in one folder.

Tujuan: menghindari folder lama, auto-skip yang membingungkan, dan path
hardcoded. Semua output masuk ke satu ``--work-root`` baru.

Default adalah DRY-RUN: perintah dicetak, tidak dijalankan. Tambahkan
``--execute`` untuk benar-benar menjalankan. Training hanya berjalan bila
``--train`` diberikan; evaluasi test hanya bila ``--eval`` diberikan.

Contoh kering:
    python scripts/run_e5a_100ep_fresh.py \
      --scripts-dir /content/.../scripts \
      --work-root /content/drive/MyDrive/.../e5a_100ep_fresh_2026-11-30 \
      --original-manifest /path/refined_manifest_v2.csv \
      --annotations /path/Acne04-v2_annotations.json \
      --classification-dir /content/acne_images/Classification \
      --image-dir /content/acne_images/Classification/JPEGImages \
      --visual-report /path/step44/augmentation_quality_report.md

Eksekusi penuh:
    ... --execute --train --eval
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "detect_exact_duplicates.py", "build_grouped_split.py",
    "build_controlled_augmentation.py", "audit_class_weighting.py",
    "train_proposal_hybrid_resnet50_malds.py", "infer_testing_images.py",
    "evaluate_final_experiment.py", "recovery_common.py", "lds_targets.py",
    "build_ground_truth_manifest.py", "apply_ground_truth_labels.py",
    "summarize_training_data.py",
]
LABEL_COLUMNS = {"filename", "label_index", "image_path"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_columns(path: Path) -> set[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return set(reader.fieldnames or [])


def require_file(path: Path | None, label: str) -> Path:
    if path is None or not path.is_file():
        raise FileNotFoundError(f"{label} tidak ada: {path}")
    return path


def run_command(command: list[str], log_path: Path, dry_run: bool) -> int:
    print("\n$ " + " ".join(shlex.quote(part) for part in command))
    if dry_run:
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end="")
            handle.write(line)
            handle.flush()
        return process.wait()


def run_step(command: list[str], log_path: Path, dry_run: bool, name: str) -> None:
    print(f"\n=== {name} ===")
    code = run_command(command, log_path, dry_run)
    if code:
        raise RuntimeError(f"{name} gagal (exit {code}). Log: {log_path}")


def manifest_has_counts(path: Path) -> bool:
    return "nnew_count" in read_columns(path)


def counts_are_populated(path: Path) -> bool:
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = str(row.get("nnew_count", "")).strip().lower()
            if value in {"", "nan", "none"}:
                return False
    return True


def prepare_labels(args: argparse.Namespace, work: Path, dry_run: bool) -> Path:
    gt_dir = work / "ground_truth"
    gt_manifest = gt_dir / "ground_truth_manifest_nnew.csv"
    patched = work / "refined_manifest_v2_nnew.csv"
    run_step([
        sys.executable, str(args.scripts_dir / "build_ground_truth_manifest.py"),
        "--classification-dir", str(args.classification_dir),
        "--annotations", str(args.annotations),
        "--image-dir", str(args.image_dir),
        "--out-dir", str(gt_dir),
    ], work / "logs" / "00_ground_truth.log", dry_run, "Ground truth manifest")
    run_step([
        sys.executable, str(args.scripts_dir / "apply_ground_truth_labels.py"),
        "--manifest", str(args.original_manifest),
        "--ground-truth", str(gt_manifest),
        "--output", str(patched),
    ], work / "logs" / "01_apply_labels.log", dry_run, "Patch label NNEW")
    return patched


def check_training_metrics(metrics: dict, epochs: int) -> list[str]:
    errors = []
    if not bool(metrics.get("config", {}).get("count_head", False)):
        errors.append("config.count_head bukan true")
    if metrics.get("test_metrics") is not None:
        errors.append("test_metrics tidak null; test sudah dibuka")
    if metrics.get("epochs_completed") != epochs:
        errors.append(f"epochs_completed={metrics.get('epochs_completed')} != {epochs}")
    if metrics.get("checkpoint_selection") != "final_epoch_no_validation":
        errors.append("checkpoint_selection bukan final_epoch_no_validation")
    if not isinstance(metrics.get("optimizer_steps_total"), int) or metrics["optimizer_steps_total"] <= 0:
        errors.append("optimizer_steps_total tidak valid")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scripts-dir", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--original-manifest", type=Path, required=True,
                        help="refined_manifest_v2.csv sebelum patch label.")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--classification-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--visual-report", type=Path, default=None,
                        help="augmentation_quality_report.md Step 44.")
    parser.add_argument("--skip-visual-audit", action="store_true",
                        help="Catat audit visual sebagai DEFERRED (fresh run tanpa Step 44).")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--phase1", type=int, default=40)
    parser.add_argument("--phase2", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--prepare-labels", action="store_true",
                        help="Paksa build GT + patch walaupun nnew_count sudah ada.")
    parser.add_argument("--execute", action="store_true", help="Jalankan, bukan dry-run.")
    parser.add_argument("--train", action="store_true", help="Termasuk Step 47.")
    parser.add_argument("--eval", action="store_true", help="Termasuk Step 48; butuh --train.")
    args = parser.parse_args()

    if args.phase1 + args.phase2 != args.epochs:
        raise ValueError("phase1 + phase2 harus sama dengan --epochs.")
    if args.eval and not args.train:
        raise ValueError("--eval membutuhkan --train.")

    for name in SCRIPTS:
        require_file(args.scripts_dir / name, f"Script {name}")
    require_file(args.original_manifest, "Manifest asli")
    require_file(args.annotations, "Annotations JSON")
    if not args.skip_visual_audit:
        require_file(args.visual_report, "Visual audit report Step 44")
    if not args.classification_dir.is_dir():
        raise FileNotFoundError(f"classification dir tidak ada: {args.classification_dir}")
    for fold_file in ("NNEW_trainval_0.txt", "NNEW_test_0.txt"):
        require_file(args.classification_dir / fold_file, f"File NNEW {fold_file}")
    if not args.image_dir.is_dir():
        raise FileNotFoundError(f"image dir tidak ada: {args.image_dir}")

    work = args.work_root
    if work.exists() and any(work.iterdir()):
        raise FileExistsError(f"Work root sudah berisi file: {work}. Gunakan folder baru.")
    if not args.execute:
        print("[DRY-RUN] Tidak ada file yang ditulis. Tambahkan --execute.")

    columns = read_columns(args.original_manifest)
    missing = LABEL_COLUMNS - columns
    if missing:
        raise ValueError(f"Manifest asli tidak punya kolom: {sorted(missing)}")

    dry = not args.execute
    work.mkdir(parents=True, exist_ok=True) if not dry else None

    source = args.original_manifest
    if (args.prepare_labels or not manifest_has_counts(source)
            or not counts_are_populated(source)):
        if dry:
            print("[DRY-RUN] Label NNEW akan dibuat dan di-patch ke", work / "refined_manifest_v2_nnew.csv")
            source = work / "refined_manifest_v2_nnew.csv"
        else:
            source = prepare_labels(args, work, dry)
    if not dry and (not manifest_has_counts(source) or not counts_are_populated(source)):
        raise ValueError(f"Manifest hasil patch tidak punya nnew_count lengkap: {source}")

    step42 = work / "step42_exact"
    clean = step42 / "clean_original_manifest.csv"
    run_step([
        sys.executable, str(args.scripts_dir / "detect_exact_duplicates.py"),
        "--manifest", str(source), "--output-dir", str(step42),
        "--canonical-rule", "first_filename", "--image-dir", str(args.image_dir),
    ], work / "logs" / "42_exact.log", dry, "Step 42")
    if not dry:
        require_file(clean, "clean_original_manifest.csv")

    step43 = work / "step43_split"
    split_manifest = step43 / "split_manifest.csv"
    split_integrity = step43 / "split_integrity.json"
    run_step([
        sys.executable, str(args.scripts_dir / "build_grouped_split.py"),
        "--manifest", str(clean), "--exact-groups", str(step42 / "exact_duplicate_groups.csv"),
        "--skip-near-review", "--output-dir", str(step43),
        "--train-ratio", "0.6", "--val-ratio", "0.0", "--test-ratio", "0.4", "--seed", "42",
    ], work / "logs" / "43_split.log", dry, "Step 43B")
    if not dry:
        require_file(split_manifest, "split_manifest.csv")
        if read_json(split_integrity).get("status") != "PASS":
            raise RuntimeError(f"Split tidak PASS: {split_integrity}")

    step45 = work / "step45_controlled"
    controlled = step45 / "controlled_aug_manifest.csv"
    controlled_integrity = step45 / "controlled_aug_integrity.json"
    run_step([
        sys.executable, str(args.scripts_dir / "build_controlled_augmentation.py"),
        "--manifest", str(split_manifest), "--output-dir", str(step45),
        "--target-per-class", "300", "--cap", "7", "--seed", "42",
    ], work / "logs" / "45_controlled.log", dry, "Step 45")
    if not dry:
        require_file(controlled, "controlled_aug_manifest.csv")
        if read_json(controlled_integrity).get("status") != "PASS":
            raise RuntimeError(f"Controlled augmentation tidak PASS: {controlled_integrity}")

    run_step([
        sys.executable, str(args.scripts_dir / "summarize_training_data.py"),
        "--manifest", str(controlled), "--batch-size", str(args.batch_size),
        "--epochs", str(args.epochs), "--output-dir", str(work),
    ], work / "logs" / "45b_training_data.log", dry, "Training data summary")
    if not dry:
        require_file(work / "training_data_summary.json", "training_data_summary.json")

    if args.skip_visual_audit:
        visual_report = work / "visual_audit_deferred.md"
        if not dry:
            visual_report.write_text(
                "# Visual audit DEFERRED\n\n"
                "Run ini tidak menjalankan audit visual Step 44. Gate Step 46\n"
                "menerima file ini sebagai penanda deferral, bukan bukti audit.\n"
                "Catat sebagai batasan di laporan.\n", encoding="utf-8")
    else:
        visual_report = args.visual_report

    step46 = work / "step46_gate"
    gate_metrics = step46 / "step46_metrics.json"
    run_step([
        sys.executable, str(args.scripts_dir / "audit_class_weighting.py"),
        "--manifest", str(controlled), "--weight-manifest", str(split_manifest),
        "--output-dir", str(step46), "--batch-size", str(args.batch_size),
        "--reference-train-size", "0", "--budget-epochs", str(args.epochs),
        "--clean-manifest", str(clean), "--split-integrity", str(split_integrity),
        "--visual-report", str(visual_report),
        "--controlled-integrity", str(controlled_integrity),
    ], work / "logs" / "46_gate.log", dry, "Step 46")
    if not dry:
        gate = read_json(gate_metrics)
        if not gate.get("ready_for_gpu"):
            raise RuntimeError(f"Gate Step 46 belum PASS: {step46 / 'pretraining_go_no_go.md'}")
        if int(gate.get("budget", {}).get("reference_epochs", 0)) != args.epochs:
            raise RuntimeError("budget.reference_epochs Step 46 tidak sama dengan --epochs.")

    if not args.train:
        print(f"\nSelesai sampai Step 46. Output: {work}")
        print("Tambahkan --train --eval untuk lanjut ke training dan evaluasi.")
        return 0

    train_dir = work / "training_run"
    trainer_metrics = train_dir / "metrics.json"
    trainer_cmd = [
        sys.executable, str(args.scripts_dir / "train_proposal_hybrid_resnet50_malds.py"),
        "--manifest", str(controlled), "--output-dir", str(train_dir),
        "--image-size", str(args.image_size), "--batch-size", str(args.batch_size),
        "--phase1-epochs", str(args.phase1), "--phase2-epochs", str(args.phase2),
        "--pretrained", "--num-workers", "2", "--device", "auto",
        "--class-weighting", "none", "--max-optimizer-steps", "0",
        "--skip-test-eval", "--count-head", "--count-weight", "0.1",
        "--no-validation", "--early-stopping-patience", "0", "--seed", "42",
    ]
    run_step(trainer_cmd, work / "logs" / "47_train.log", dry, "Step 47")
    if not dry:
        errors = check_training_metrics(read_json(trainer_metrics), args.epochs)
        if errors:
            raise RuntimeError("; ".join(errors))

    if not args.eval:
        print(f"\nTraining selesai. Output: {train_dir}")
        return 0

    infer_dir = work / "step48_infer"
    report_dir = work / "step48_report"
    run_step([
        sys.executable, str(args.scripts_dir / "infer_testing_images.py"),
        "--manifest", str(controlled), "--checkpoint", str(train_dir / "best_model.pt"),
        "--output-dir", str(infer_dir), "--split", "test",
        "--image-size", str(args.image_size), "--threshold", "0.5",
        "--device", "auto", "--model-type", "proposal",
    ], work / "logs" / "48_infer.log", dry, "Step 48 inference")
    run_step([
        sys.executable, str(args.scripts_dir / "evaluate_final_experiment.py"),
        "--predictions", str(infer_dir / "testing_predictions.csv"),
        "--output-dir", str(report_dir),
        "--metrics", str(trainer_metrics), "--manifest", str(controlled),
        "--title", f"E5a {args.epochs} epoch - hybrid AMFM + count head, 60/40",
    ], work / "logs" / "48_eval.log", dry, "Step 48 evaluation")
    if not dry:
        require_file(report_dir / "test_metrics.json", "test_metrics.json")

    status = {
        "work_root": str(work.resolve()),
        "epochs": args.epochs,
        "source_manifest": str(source),
        "controlled_manifest": str(controlled),
        "training_run": str(train_dir),
        "evaluation": str(report_dir),
        "trainer_metrics_sha256": sha256_file(trainer_metrics),
        "visual_audit": "deferred" if args.skip_visual_audit else "provided",
    }
    (work / "run_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
