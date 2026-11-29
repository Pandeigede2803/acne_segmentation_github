"""Tests for the E5a run artifact verifier."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.verify_run_artifacts import verify


def write_run(root: Path, *, count_head=True, updates=8500, test_metrics=None,
              checkpoint=True, epochs=100) -> None:
    root.mkdir(parents=True, exist_ok=True)
    metrics = {
        "config": {"count_head": count_head},
        "optimizer_steps_total": updates,
        "epochs_completed": epochs,
        "test_metrics": test_metrics,
        "stopped_reason": "max_optimizer_steps",
        "checkpoint_selection": "final_epoch_no_validation",
    }
    (root / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (root / "epoch_metrics.csv").write_text("epoch,loss\n1,1.0\n", encoding="utf-8")
    if checkpoint:
        (root / "best_model.pt").write_bytes(b"checkpoint")


class VerifyRunTests(unittest.TestCase):
    def test_passing_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            write_run(run)
            result = verify(run, 8500, True)
        self.assertTrue(result["passed"])

    def test_wrong_count_head_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            write_run(run, count_head=False)
            result = verify(run, 8500, True)
        self.assertFalse(result["passed"])

    def test_test_metrics_must_be_null(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            write_run(run, test_metrics={"accuracy": 0.9})
            result = verify(run, 8500, True)
        self.assertFalse(result["passed"])

    def test_wrong_update_budget_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            write_run(run, updates=8499)
            result = verify(run, 8500, True)
        self.assertFalse(result["passed"])

    def test_expected_epochs_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            write_run(run, epochs=99, updates=25000)
            result = verify(run, 25000, True, expected_epochs=100)
        self.assertFalse(result["passed"])

    def test_expected_epochs_can_be_the_primary_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            write_run(run, epochs=100, updates=25000)
            result = verify(run, None, True, expected_epochs=100)
        self.assertTrue(result["passed"])

    def test_missing_checkpoint_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            write_run(run, checkpoint=False)
            result = verify(run, 8500, True)
        self.assertFalse(result["passed"])

    def test_backup_hash_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            backup = Path(tmp) / "backup"
            write_run(run)
            write_run(backup)
            good = verify(run, 8500, True, backup)
            self.assertTrue(good["passed"])
            (backup / "best_model.pt").write_bytes(b"other")
            bad = verify(run, 8500, True, backup)
        self.assertFalse(bad["passed"])


if __name__ == "__main__":
    unittest.main()
