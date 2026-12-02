import csv
import importlib.util
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ev = _load("evaluate_pooled")


def test_metrics_match_training_script_metrics():
    tc = _load("train_cmlds")
    rng = np.random.default_rng(0)
    true = rng.integers(0, 4, 300)
    pred = np.where(rng.random(300) < 0.6, true, rng.integers(0, 4, 300))
    a = ev.metrics_from_arrays(true, pred)
    b = tc.classification_metrics(true.tolist(), pred.tolist())
    for key_a, key_b in (("accuracy", "accuracy"), ("macro_f1", "macro_f1"), ("kappa", "kappa"),
                         ("qwk", "qwk"), ("adjacent_accuracy", "adjacent_accuracy"), ("ordinal_mae", "ordinal_mae")):
        assert abs(a[key_a] - b[key_b]) < 1e-9, key_a
    assert np.allclose([a[f"recall_{k}"] for k in range(4)], b["recall"])


def test_wilson_interval_for_zero_of_eight_matches_report():
    lo, hi = ev.wilson(0, 8)
    assert lo == 0.0 or lo < 1e-9
    assert 0.30 < hi < 0.34          # laporan lama: ~0-32%


def _write_run(root: Path, variant: str, accuracy: float, seed=42, n_per_fold=40):
    rng = np.random.default_rng(hash(variant) % 1000 + seed)
    names = []
    for fold in range(5):
        path = root / "exp" / variant / f"f{fold}_s{seed}"
        path.mkdir(parents=True)
        with (path / "test_predictions.csv").open("w", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["filename", "fold", "true", "pred", "p0", "p1", "p2", "p3", "pred_count", "true_count",
                        "count_censored", "dup_label_conflict", "dice", "iou"])
            for i in range(n_per_fold):
                true = int(rng.choice(4, p=[0.4, 0.4, 0.15, 0.05]))
                pred = true if rng.random() < accuracy else int(rng.integers(0, 4))
                name = f"img_{fold}_{i}.jpg"
                names.append(name)
                w.writerow([name, fold, true, pred, 0.25, 0.25, 0.25, 0.25, 10.0, 8.0,
                            int(true == 3), int(i == 0), 0.5, 0.35])
    return names


def test_end_to_end_report_and_paired_comparison(tmp_path=None):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_run(root, "A3", 0.55)
        _write_run(root, "A4", 0.8)
        out = root / "rep"
        argv = ["--runs-dir", str(root), "--experiment", "exp", "--variants", "A3", "A4",
                "--compare", "A4:A3", "--out", str(out), "--bootstrap", "200"]
        import sys
        old = sys.argv
        sys.argv = ["evaluate_pooled.py", *argv]
        try:
            assert ev.main() == 0
        finally:
            sys.argv = old
        report = (out / "pooled_report.md").read_text()
        assert "A4 - A3" in report and "recall L3 (Wilson" in report and "dup_label_conflict" in report
        results = __import__("json").loads((out / "pooled_results.json").read_text())
        diff = results["comparisons"]["A4:A3"]["accuracy"]
        assert diff["diff"] > 0.1 and diff["excludes_zero"]
        pooled = results["results"]["A4_s42"]["pooled"]["accuracy"]
        assert pooled["lo"] <= pooled["value"] <= pooled["hi"]
        assert results["results"]["A4_s42"]["n"] == 200
