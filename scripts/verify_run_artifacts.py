#!/usr/bin/env python3
"""Verifikasi artefak run E5a setelah training dan setelah backup.

Memeriksa:
- `metrics.json` ada dan `config.count_head == true`
- `test_metrics` masih null (test belum dibuka)
- `optimizer_steps_total` sama dengan budget yang disepakati
- `best_model.pt` dan `epoch_metrics.csv` ada dan tidak kosong
- opsional: hash file sama dengan salinan backup/Drive

Contoh:
    python scripts/verify_run_artifacts.py \
        --run-dir /path/training_runs/recovery_E5a_..._02 \
        --expected-updates 8500 \
        --backup-dir /content/drive/MyDrive/acne_project/output/training_runs/recovery_E5a_..._02
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REQUIRED_ARTIFACTS = ("metrics.json", "best_model.pt", "epoch_metrics.csv")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(run_dir: Path, expected_updates: int | None, expected_count_head: bool,
           backup_dir: Path | None = None,
           expected_epochs: int | None = None) -> dict:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    metrics_path = run_dir / "metrics.json"
    add("metrics.json ada", metrics_path.is_file(), str(metrics_path))
    metrics = {}
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            add("metrics.json valid", False, str(error))
    add("metrics.json valid", bool(metrics), "")

    config = metrics.get("config", {}) if metrics else {}
    actual_count_head = bool(config.get("count_head", False))
    add("count_head sesuai", actual_count_head == expected_count_head,
        f"expected={expected_count_head} actual={actual_count_head}")

    test_metrics = metrics.get("test_metrics") if metrics else "missing"
    add("test_metrics null", test_metrics is None, f"actual={test_metrics!r}")

    actual_updates = metrics.get("optimizer_steps_total") if metrics else None
    if expected_updates is not None:
        add("optimizer_steps_total sesuai", actual_updates == expected_updates,
            f"expected={expected_updates} actual={actual_updates}")
    else:
        add("optimizer_steps_total > 0", isinstance(actual_updates, int) and actual_updates > 0,
            f"actual={actual_updates}")

    actual_epochs = metrics.get("epochs_completed") if metrics else None
    if expected_epochs is not None:
        add("epochs_completed sesuai", actual_epochs == expected_epochs,
            f"expected={expected_epochs} actual={actual_epochs}")

    stopped_reason = metrics.get("stopped_reason", "") if metrics else ""
    add("stopped_reason wajar",
        stopped_reason in {"max_optimizer_steps", "completed_epochs", ""},
        f"actual={stopped_reason!r}")

    checkpoint_selection = metrics.get("checkpoint_selection", "") if metrics else ""
    add("checkpoint tanpa validation",
        checkpoint_selection == "final_epoch_no_validation",
        f"actual={checkpoint_selection!r}")

    for artifact in REQUIRED_ARTIFACTS:
        path = run_dir / artifact
        exists = path.is_file() and path.stat().st_size > 0
        add(f"{artifact} ada dan tidak kosong", exists,
            f"size={path.stat().st_size if path.is_file() else 'missing'}")

    if backup_dir is not None:
        for artifact in REQUIRED_ARTIFACTS:
            source = run_dir / artifact
            backup = backup_dir / artifact
            if not source.is_file() or not backup.is_file():
                add(f"backup {artifact} ada", False,
                    f"source={source.is_file()} backup={backup.is_file()}")
                continue
            source_hash = sha256_file(source)
            backup_hash = sha256_file(backup)
            add(f"backup {artifact} cocok", source_hash == backup_hash,
                f"{source_hash[:12]} vs {backup_hash[:12]}")

    return {
        "run_dir": str(run_dir.resolve()),
        "backup_dir": str(backup_dir.resolve()) if backup_dir else None,
        "expected_updates": expected_updates,
        "expected_epochs": expected_epochs,
        "expected_count_head": expected_count_head,
        "passed": all(check["ok"] for check in checks),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--expected-updates", type=int, default=None,
                        help="Nilai budget.reference_updates Step 46, atau update aktual fixed-epoch.")
    parser.add_argument("--expected-epochs", type=int, default=None,
                        help="Untuk run fixed-epoch, mis. 100.")
    parser.add_argument("--count-head", action=argparse.BooleanOptionalAction,
                        default=True, help="Default true; pakai --no-count-head untuk E2.")
    parser.add_argument("--backup-dir", type=Path, default=None,
                        help="Salinan Drive; hash dibandingkan dengan run-dir.")
    args = parser.parse_args()

    if not args.run_dir.is_dir():
        raise FileNotFoundError(f"Run dir tidak ada: {args.run_dir}")
    if args.expected_updates is None and args.expected_epochs is None:
        raise ValueError("Isi --expected-updates atau --expected-epochs.")
    result = verify(args.run_dir, args.expected_updates, args.count_head,
                    args.backup_dir, args.expected_epochs)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["passed"]:
        failed = [check["check"] for check in result["checks"] if not check["ok"]]
        print("GAGAL: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
