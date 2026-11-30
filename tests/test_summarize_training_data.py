"""Tests for the training data summarizer."""

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_training_data import summarize


FIELDS = ["filename", "split", "label_index", "nnew_count",
          "augmentation_source", "augmentation_index"]


def write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def base_rows() -> list[dict]:
    rows = []
    for label in range(4):
        for index in range(2):
            rows.append({"filename": f"levle{label}_{index}.jpg", "split": "train",
                         "label_index": label, "nnew_count": 3 + label * 10,
                         "augmentation_source": "", "augmentation_index": ""})
        rows.append({"filename": f"test_{label}.jpg", "split": "test",
                     "label_index": label, "nnew_count": 3 + label * 10,
                     "augmentation_source": "", "augmentation_index": ""})
    rows.append({"filename": "levle3_synth.jpg", "split": "train", "label_index": 3,
                 "nnew_count": 55, "augmentation_source": "levle3_0.jpg",
                 "augmentation_index": 1})
    return rows


class SummaryTests(unittest.TestCase):
    def test_counts_and_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.csv"
            write_manifest(path, base_rows())
            summary = summarize(path, batch_size=4, epochs=100)
        self.assertEqual(summary["splits"]["train"]["rows"], 9)
        self.assertEqual(summary["splits"]["train"]["synthetic"], 1)
        self.assertEqual(summary["splits"]["test"]["rows"], 4)
        self.assertEqual(summary["updates_per_epoch"], 3)  # ceil(9/4)
        self.assertEqual(summary["expected_updates"], 300)
        self.assertEqual(summary["train_count_stats"]["levle3"]["n"], 3)

    def test_missing_count_warns(self):
        rows = base_rows()
        rows[0]["nnew_count"] = ""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.csv"
            write_manifest(path, rows)
            summary = summarize(path, batch_size=4, epochs=100)
        self.assertTrue(any("tanpa nnew_count" in item for item in summary["warnings"]))

    def test_synthetic_in_test_warns(self):
        rows = base_rows()
        rows[1]["split"] = "test"
        rows[1]["augmentation_source"] = "levle0_0.jpg"
        rows[1]["augmentation_index"] = "2"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.csv"
            write_manifest(path, rows)
            summary = summarize(path, batch_size=4, epochs=100)
        self.assertTrue(any("sintetis di test" in item for item in summary["warnings"]))


if __name__ == "__main__":
    unittest.main()
