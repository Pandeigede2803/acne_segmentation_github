"""Tests for the fresh E5a 100-epoch orchestrator."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.run_e5a_100ep_fresh import (check_training_metrics, counts_are_populated,
                                         manifest_has_counts, read_columns)

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_e5a_100ep_fresh.py"
ALL_SCRIPTS = [
    "detect_exact_duplicates.py", "build_grouped_split.py",
    "build_controlled_augmentation.py", "audit_class_weighting.py",
    "train_proposal_hybrid_resnet50_malds.py", "infer_testing_images.py",
    "evaluate_final_experiment.py", "recovery_common.py", "lds_targets.py",
    "build_ground_truth_manifest.py", "apply_ground_truth_labels.py",
    "summarize_training_data.py",
]


def write_manifest(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "filename", "label_name", "label_index", "split", "image_path",
            "nnew_count", "n_circles"])
        writer.writeheader()
        writer.writerow({"filename": "levle0_1.jpg", "label_name": "levle0",
                         "label_index": 0, "split": "train",
                         "image_path": "/tmp/a.jpg", "nnew_count": 3, "n_circles": 10})


class HelperTests(unittest.TestCase):
    def test_manifest_columns_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.csv"
            write_manifest(path)
            self.assertIn("nnew_count", read_columns(path))
            self.assertTrue(manifest_has_counts(path))
            self.assertTrue(counts_are_populated(path))

    def test_empty_count_triggers_label_prep(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.csv"
            write_manifest(path)
            rows = path.read_text(encoding="utf-8").replace(",3,10", ",,10")
            path.write_text(rows, encoding="utf-8")
            self.assertFalse(counts_are_populated(path))

    def test_training_metrics_pass(self):
        metrics = {
            "config": {"count_head": True},
            "test_metrics": None,
            "epochs_completed": 100,
            "checkpoint_selection": "final_epoch_no_validation",
            "optimizer_steps_total": 25000,
        }
        self.assertEqual(check_training_metrics(metrics, 100), [])

    def test_training_metrics_catch_wrong_epoch_and_test(self):
        metrics = {
            "config": {"count_head": True},
            "test_metrics": {"accuracy": 0.9},
            "epochs_completed": 99,
            "checkpoint_selection": "final_epoch_no_validation",
            "optimizer_steps_total": 25000,
        }
        errors = check_training_metrics(metrics, 100)
        self.assertTrue(any("test_metrics" in error for error in errors))
        self.assertTrue(any("epochs_completed" in error for error in errors))


class DryRunTests(unittest.TestCase):
    def _layout(self, tmp: Path) -> dict:
        scripts = tmp / "scripts"
        scripts.mkdir()
        for name in ALL_SCRIPTS:
            (scripts / name).write_text("", encoding="utf-8")
        manifest = tmp / "manifest.csv"
        write_manifest(manifest)
        annotations = tmp / "annotations.json"
        annotations.write_text("{}", encoding="utf-8")
        classification = tmp / "Classification"
        classification.mkdir()
        (classification / "NNEW_trainval_0.txt").write_text("", encoding="utf-8")
        (classification / "NNEW_test_0.txt").write_text("", encoding="utf-8")
        images = tmp / "images"
        images.mkdir()
        visual = tmp / "visual.md"
        visual.write_text("# audit\n", encoding="utf-8")
        return {
            "scripts": scripts, "manifest": manifest, "annotations": annotations,
            "classification": classification, "images": images, "visual": visual,
            "work": tmp / "work",
        }

    def _command(self, layout: dict, *extra: str) -> list[str]:
        return [sys.executable, str(SCRIPT),
                "--scripts-dir", str(layout["scripts"]),
                "--work-root", str(layout["work"]),
                "--original-manifest", str(layout["manifest"]),
                "--annotations", str(layout["annotations"]),
                "--classification-dir", str(layout["classification"]),
                "--image-dir", str(layout["images"]),
                "--visual-report", str(layout["visual"]), *extra]

    def test_dry_run_prints_plan_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = self._layout(Path(tmp))
            result = subprocess.run(self._command(layout), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Step 42", result.stdout)
            self.assertIn("Training data summary", result.stdout)
            self.assertIn("Step 46", result.stdout)
            self.assertIn("Selesai sampai Step 46", result.stdout)
            self.assertFalse(layout["work"].exists())

    def test_dry_run_train_includes_count_head_and_zero_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = self._layout(Path(tmp))
            result = subprocess.run(self._command(layout, "--train"),
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--count-head", result.stdout)
            self.assertIn("--max-optimizer-steps", result.stdout)
            self.assertIn(" 0", result.stdout)

    def test_visual_audit_can_be_deferred(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = self._layout(Path(tmp))
            command = [sys.executable, str(SCRIPT),
                       "--scripts-dir", str(layout["scripts"]),
                       "--work-root", str(layout["work"]),
                       "--original-manifest", str(layout["manifest"]),
                       "--annotations", str(layout["annotations"]),
                       "--classification-dir", str(layout["classification"]),
                       "--image-dir", str(layout["images"]),
                       "--skip-visual-audit"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Step 46", result.stdout)

    def test_visual_report_required_without_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = self._layout(Path(tmp))
            command = [sys.executable, str(SCRIPT),
                       "--scripts-dir", str(layout["scripts"]),
                       "--work-root", str(layout["work"]),
                       "--original-manifest", str(layout["manifest"]),
                       "--annotations", str(layout["annotations"]),
                       "--classification-dir", str(layout["classification"]),
                       "--image-dir", str(layout["images"])]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)

    def test_existing_work_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = self._layout(Path(tmp))
            layout["work"].mkdir()
            (layout["work"] / "old.txt").write_text("x", encoding="utf-8")
            result = subprocess.run(self._command(layout), capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Work root sudah berisi file", result.stderr)


if __name__ == "__main__":
    unittest.main()
