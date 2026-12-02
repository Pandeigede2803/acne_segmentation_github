#!/usr/bin/env python3
"""Evaluasi pooled out-of-fold untuk run CM-LDS (numpy saja; jalan di Colab maupun lokal).

Membaca  <runs>/<experiment>/<varian>/f{fold}_s{seed}/test_predictions.csv  untuk kelima fold,
menggabungkannya (setiap citra tepat sekali), lalu melaporkan:
  - metrik pooled + 95% CI (bootstrap per GRUP duplikat, bukan per citra)
  - recall per kelas; Level 3 dengan CI Wilson (n sangat kecil)
  - versi tanpa citra `dup_label_conflict` (label konflik pada duplikat identik)
  - perbandingan berpasangan antar varian (selisih + CI bootstrap berpasangan)
  - bila ada beberapa seed: mean +- sd lintas seed

Contoh:
  python evaluate_pooled.py --runs-dir /content/drive/MyDrive/cmlds/runs --experiment exp01 \
      --variants A3 A4 --compare A4:A3 --package /content/cmlds_work/package
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

CENSOR_COUNT = 51
METRIC_KEYS = ["accuracy", "macro_f1", "kappa", "qwk", "adjacent_accuracy", "ordinal_mae",
               "recall_0", "recall_1", "recall_2", "recall_3"]
QWK_W = np.array([[(i - j) ** 2 / 9.0 for j in range(4)] for i in range(4)])


# ------------------------------------------------------------------ metrik
def confusion(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.bincount(true * 4 + pred, minlength=16).reshape(4, 4)


def metrics_from_arrays(true: np.ndarray, pred: np.ndarray) -> dict:
    cm = confusion(true, pred)
    total = cm.sum()
    if total == 0:
        return {k: float("nan") for k in METRIC_KEYS}
    support, predicted, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    recall = np.divide(tp, support, out=np.zeros(4), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(4), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(4), where=(precision + recall) > 0)
    acc = tp.sum() / total
    expected = (support * predicted).sum() / total ** 2
    kappa = (acc - expected) / (1 - expected) if expected < 1 else 0.0
    exp_mat = np.outer(support, predicted) / total
    qwk = 1 - (QWK_W * cm).sum() / max((QWK_W * exp_mat).sum(), 1e-12)
    out = {"accuracy": float(acc), "macro_f1": float(f1.mean()), "kappa": float(kappa), "qwk": float(qwk),
           "adjacent_accuracy": float((np.abs(true - pred) <= 1).mean()),
           "ordinal_mae": float(np.abs(true - pred).mean())}
    for k in range(4):
        out[f"recall_{k}"] = float(recall[k]) if support[k] else float("nan")
    return out


def wilson(successes: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (center - half, center + half)


# ------------------------------------------------------------------ data
def load_variant(runs_dir: Path, experiment: str, variant: str, seed: int, folds=range(5)) -> dict:
    rows, found = [], []
    for fold in folds:
        path = runs_dir / experiment / variant / f"f{fold}_s{seed}" / "test_predictions.csv"
        if not path.is_file():
            continue
        found.append(fold)
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    names = [r["filename"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit(f"{variant} seed {seed}: ada citra yang muncul lebih dari sekali")
    order = sorted(range(len(rows)), key=lambda i: names[i])
    rows = [rows[i] for i in order]
    return {"variant": variant, "seed": seed, "folds": found, "filenames": [r["filename"] for r in rows],
            "true": np.array([int(r["true"]) for r in rows]), "pred": np.array([int(r["pred"]) for r in rows]),
            "pred_count": np.array([float(r["pred_count"]) for r in rows]),
            "true_count": np.array([float(r["true_count"]) for r in rows]),
            "censored": np.array([int(r["count_censored"]) for r in rows]),
            "dup_conflict": np.array([int(r["dup_label_conflict"]) for r in rows]),
            "dice": np.array([float(r["dice"]) for r in rows]), "iou": np.array([float(r["iou"]) for r in rows])}


def load_groups(package: Path | None, filenames: list[str]) -> np.ndarray:
    """Indeks grup per citra (bootstrap per grup duplikat). Tanpa manifest: tiap citra satu grup."""
    if package is None or not (package / "manifest.csv").is_file():
        return np.arange(len(filenames))
    with (package / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        group_of = {r["filename"]: r["group_id"] for r in csv.DictReader(handle)}
    ids = {}
    return np.array([ids.setdefault(group_of.get(n, n), len(ids)) for n in filenames])


def subset(data: dict, mask: np.ndarray) -> dict:
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in data.items()
            if k not in ("filenames",)} | {"filenames": [n for n, keep in zip(data["filenames"], mask) if keep]}


def point_metrics(data: dict) -> dict:
    out = metrics_from_arrays(data["true"], data["pred"])
    out["dice"], out["iou"] = float(data["dice"].mean()), float(data["iou"].mean())
    regular = data["censored"] == 0
    out["count_mae_l0_l2"] = float(np.abs(data["pred_count"][regular] - data["true_count"][regular]).mean()) \
        if regular.any() else float("nan")
    cens = data["censored"] == 1
    out["l3_count_below_51"] = float((data["pred_count"][cens] < CENSOR_COUNT).mean()) if cens.any() else float("nan")
    return out


def bootstrap_indices(groups: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in unique}
    for _ in range(n_boot):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        yield np.concatenate([members[g] for g in chosen])


def ci_table(data: dict, groups: np.ndarray, n_boot: int, seed: int) -> dict:
    keys = METRIC_KEYS
    draws = {k: [] for k in keys}
    for idx in bootstrap_indices(groups, n_boot, seed):
        m = metrics_from_arrays(data["true"][idx], data["pred"][idx])
        for k in keys:
            draws[k].append(m[k])
    point = metrics_from_arrays(data["true"], data["pred"])
    out = {}
    for k in keys:
        arr = np.array(draws[k], dtype=float)
        arr = arr[~np.isnan(arr)]
        lo, hi = (np.percentile(arr, 2.5), np.percentile(arr, 97.5)) if len(arr) else (float("nan"),) * 2
        out[k] = {"value": point[k], "lo": float(lo), "hi": float(hi)}
    return out


def paired_difference(a: dict, b: dict, groups: np.ndarray, n_boot: int, seed: int) -> dict:
    keys = ["accuracy", "macro_f1", "qwk", "adjacent_accuracy", "recall_3"]
    pa, pb = metrics_from_arrays(a["true"], a["pred"]), metrics_from_arrays(b["true"], b["pred"])
    draws = {k: [] for k in keys}
    for idx in bootstrap_indices(groups, n_boot, seed):
        ma = metrics_from_arrays(a["true"][idx], a["pred"][idx])
        mb = metrics_from_arrays(b["true"][idx], b["pred"][idx])
        for k in keys:
            draws[k].append(ma[k] - mb[k])
    out = {}
    for k in keys:
        arr = np.array(draws[k], dtype=float)
        arr = arr[~np.isnan(arr)]
        lo, hi = np.percentile(arr, [2.5, 97.5]) if len(arr) else (float("nan"),) * 2
        out[k] = {"diff": float(pa[k] - pb[k]), "lo": float(lo), "hi": float(hi),
                  "excludes_zero": bool(lo > 0 or hi < 0)}
    return out


def fmt(entry: dict) -> str:
    return f"{entry['value']:.3f} [{entry['lo']:.3f}, {entry['hi']:.3f}]"


# ------------------------------------------------------------------ main
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--compare", nargs="*", default=[], help="pasangan A:B, mis. A4:A3")
    p.add_argument("--package", type=Path, default=None, help="folder paket (untuk grup duplikat)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()

    out_dir = args.out or args.runs_dir / args.experiment / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    primary_seed = args.seeds[0]
    results, lines = {}, [f"# Evaluasi pooled: {args.experiment}", ""]
    loaded = {}
    for variant in args.variants:
        for seed in args.seeds:
            data = load_variant(args.runs_dir, args.experiment, variant, seed)
            if not data["folds"]:
                print(f"[lewati] {variant} seed {seed}: tidak ada test_predictions.csv")
                continue
            loaded[(variant, seed)] = data
    if not loaded:
        raise SystemExit("Tidak ada prediksi ditemukan.")

    lines += ["Bootstrap per grup duplikat, 95% CI.", ""]
    for (variant, seed), data in sorted(loaded.items()):
        complete = len(data["folds"]) == 5
        groups = load_groups(args.package, data["filenames"])
        table = ci_table(data, groups, args.bootstrap, args.seed)
        point = point_metrics(data)
        n_l3 = int((data["true"] == 3).sum())
        l3_hit = int(((data["true"] == 3) & (data["pred"] == 3)).sum())
        w_lo, w_hi = wilson(l3_hit, n_l3)
        clean = data["dup_conflict"] == 0
        clean_point = metrics_from_arrays(data["true"][clean], data["pred"][clean])
        results[f"{variant}_s{seed}"] = {"folds": data["folds"], "n": len(data["true"]), "pooled": table,
                                          "extra": point, "l3_wilson": [w_lo, w_hi],
                                          "no_dup_conflict": clean_point, "n_no_dup_conflict": int(clean.sum())}
        lines += [f"## {variant} (seed {seed}) | fold: {data['folds']} | n={len(data['true'])}"
                  + ("" if complete else "  **PERINGATAN: fold belum lengkap**"), "",
                  "| metrik | nilai [95% CI] |", "|---|---|"]
        for key in ["accuracy", "macro_f1", "kappa", "qwk", "adjacent_accuracy", "ordinal_mae"]:
            lines.append(f"| {key} | {fmt(table[key])} |")
        for k in range(4):
            lines.append(f"| recall L{k} | {fmt(table[f'recall_{k}'])} |")
        lines += [f"| recall L3 (Wilson, {l3_hit}/{n_l3}) | {l3_hit / n_l3 if n_l3 else float('nan'):.3f} [{w_lo:.3f}, {w_hi:.3f}] |",
                  f"| Dice / IoU | {point['dice']:.3f} / {point['iou']:.3f} |",
                  f"| Count MAE (L0-L2) | {point['count_mae_l0_l2']:.2f} |",
                  f"| L3 dengan prediksi count < 51 | {point['l3_count_below_51']:.3f} |", "",
                  f"Tanpa `dup_label_conflict` (n={int(clean.sum())}): acc {clean_point['accuracy']:.3f}, "
                  f"macro-F1 {clean_point['macro_f1']:.3f}, QWK {clean_point['qwk']:.3f}, "
                  f"recall L3 {clean_point['recall_3']:.3f}", "",
                  "Confusion matrix (baris = asli):", "", "| asli \\ pred | L0 | L1 | L2 | L3 |", "|---|---|---|---|---|"]
        cm = confusion(data["true"], data["pred"])
        lines += [f"| L{i} | " + " | ".join(str(v) for v in cm[i]) + " |" for i in range(4)] + [""]

    seeds_by_variant = {}
    for (variant, seed) in loaded:
        seeds_by_variant.setdefault(variant, []).append(seed)
    multi = {v: s for v, s in seeds_by_variant.items() if len(s) > 1}
    if multi:
        lines += ["## Lintas seed (mean +- sd dari metrik pooled per seed)", "",
                  "| varian | seeds | macro-F1 | QWK | recall L3 |", "|---|---|---|---|---|"]
        for variant, seeds in multi.items():
            vals = {k: np.array([results[f"{variant}_s{s}"]["pooled"][k]["value"] for s in seeds])
                    for k in ("macro_f1", "qwk", "recall_3")}
            lines.append(f"| {variant} | {seeds} | " + " | ".join(
                f"{vals[k].mean():.3f} +- {vals[k].std(ddof=1):.3f}" for k in ("macro_f1", "qwk", "recall_3")) + " |")
        lines.append("")

    comparisons = {}
    for pair in args.compare:
        a_name, b_name = pair.split(":")
        a, b = loaded.get((a_name, primary_seed)), loaded.get((b_name, primary_seed))
        if a is None or b is None:
            print(f"[lewati] perbandingan {pair}: data seed {primary_seed} tidak lengkap")
            continue
        if a["filenames"] != b["filenames"]:
            common = sorted(set(a["filenames"]) & set(b["filenames"]))
            ia = [a["filenames"].index(n) for n in common]
            ib = [b["filenames"].index(n) for n in common]
            a, b = subset(a, np.isin(np.arange(len(a["filenames"])), ia)), subset(b, np.isin(np.arange(len(b["filenames"])), ib))
        groups = load_groups(args.package, a["filenames"])
        diff = paired_difference(a, b, groups, args.bootstrap, args.seed)
        comparisons[pair] = diff
        lines += [f"## Perbandingan berpasangan {a_name} - {b_name} (seed {primary_seed})", "",
                  "| metrik | selisih [95% CI] | CI tidak memuat 0 |", "|---|---|---|"]
        for key, d in diff.items():
            lines.append(f"| {key} | {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | {'ya' if d['excludes_zero'] else 'tidak'} |")
        lines.append("")

    (out_dir / "pooled_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "pooled_results.json").write_text(
        json.dumps({"results": results, "comparisons": comparisons}, indent=2, default=float) + "\n", encoding="utf-8")
    with (out_dir / "pooled_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "n", *[f"{k}_{s}" for k in METRIC_KEYS for s in ("value", "lo", "hi")]])
        for name, res in results.items():
            writer.writerow([name, res["n"], *[round(res["pooled"][k][s], 5) for k in METRIC_KEYS
                                              for s in ("value", "lo", "hi")]])

    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = list(results)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        width = 0.8 / max(len(names), 1)
        for i, name in enumerate(names):
            vals = [results[name]["pooled"][f"recall_{k}"] for k in range(4)]
            y = np.array([v["value"] for v in vals])
            err = np.array([[v["value"] - v["lo"] for v in vals], [v["hi"] - v["value"] for v in vals]])
            axes[0].bar(np.arange(4) + i * width, y, width, yerr=np.nan_to_num(err), label=name, capsize=2)
        axes[0].set(xticks=np.arange(4) + 0.4, xticklabels=[f"L{k}" for k in range(4)], ylim=(0, 1),
                    title="Recall per kelas (pooled, 95% CI)", ylabel="recall")
        axes[0].legend(fontsize=8)
        for i, name in enumerate(names):
            vals = [results[name]["pooled"][k] for k in ("accuracy", "macro_f1", "qwk")]
            y = np.array([v["value"] for v in vals])
            err = np.array([[v["value"] - v["lo"] for v in vals], [v["hi"] - v["value"] for v in vals]])
            axes[1].bar(np.arange(3) + i * width, y, width, yerr=np.nan_to_num(err), label=name, capsize=2)
        axes[1].set(xticks=np.arange(3) + 0.4, xticklabels=["accuracy", "macro-F1", "QWK"], ylim=(0, 1),
                    title="Metrik utama (pooled, 95% CI)")
        fig.tight_layout()
        fig.savefig(out_dir / "pooled_summary.png", dpi=150)
        plt.close(fig)

    print("\n".join(lines))
    print(f"\nLaporan: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
