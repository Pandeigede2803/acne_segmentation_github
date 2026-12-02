#!/usr/bin/env python3
"""Visualisasi hasil CM-LDS: chart training/test, confusion matrix, galeri citra salah tebak.

Membaca  <runs>/<experiment>/<varian>/f{fold}_s{seed}/  berisi history.json, test_predictions.csv,
test_pred_masks.npz (dari train_cmlds.py) dan citra/mask dari paket data. Menulis PNG + CSV ke --out.

Keluaran per varian:
  📈 training_curves_<v>.png      loss total + komponen (cls, count, seg, morph), per fold
  🧮 confusion_<v>.png            pooled: jumlah + ternormalisasi per baris
  🧮 confusion_by_fold_<v>.png    confusion tiap fold
  📊 test_metrics_<v>.png         akurasi / macro-F1 / QWK per fold + pooled, recall per kelas
  🔢 count_<v>.png                prediksi count vs count NNEW (L0-L2) dan sebaran count Level 3
  🖼️ errors_<v>_pN.png            citra salah tebak (terparah dulu); hijau = mask GT, merah = mask prediksi
  🔬 level3_<v>.png               SEMUA citra Level 3 (benar/salah)
  📝 misclassified_<v>.csv        daftar lengkap kesalahan
  ⚖️ compare_variants.png         bila >= 2 varian

Contoh:
  python make_visuals.py --runs-dir <drive>/runs --experiment exp01 --variants A3 A4 \
      --package /content/cmlds_work/package --out <drive>/runs/exp01/visuals
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_pooled import confusion, metrics_from_arrays, wilson  # noqa: E402

CLASS_NAMES = ["L0 ringan", "L1 sedang", "L2 berat", "L3 sangat berat"]
COLORS = ["#2a9d8f", "#e9c46a", "#f4a261", "#e63946"]


# ------------------------------------------------------------------ pemuatan
def load_runs(runs_dir: Path, experiment: str, variant: str, seed: int) -> dict:
    folds = {}
    for fold in range(5):
        run = runs_dir / experiment / variant / f"f{fold}_s{seed}"
        if not run.is_dir():
            continue
        entry = {"dir": run, "history": None, "rows": None, "masks": None}
        if (run / "history.json").is_file():
            entry["history"] = json.loads((run / "history.json").read_text())
        if (run / "test_predictions.csv").is_file():
            with (run / "test_predictions.csv").open(newline="", encoding="utf-8") as handle:
                entry["rows"] = list(csv.DictReader(handle))
        if (run / "test_pred_masks.npz").is_file():
            entry["masks"] = run / "test_pred_masks.npz"
        folds[fold] = entry
    return folds


def pooled_rows(folds: dict) -> list[dict]:
    rows = []
    for fold, entry in sorted(folds.items()):
        for r in entry["rows"] or []:
            rows.append({**r, "fold": int(fold), "true": int(r["true"]), "pred": int(r["pred"]),
                         "probs": [float(r[f"p{k}"]) for k in range(4)], "pred_count": float(r["pred_count"]),
                         "true_count": float(r["true_count"]), "censored": int(r["count_censored"]),
                         "dup_conflict": int(r["dup_label_conflict"])})
    return rows


def load_pred_mask(folds: dict, fold: int, filename: str, size: int = 512):
    path = folds[fold]["masks"]
    if path is None:
        return None
    with np.load(path) as data:
        key = Path(filename).stem
        if key not in data.files:
            return None
        side = int(data["__size__"])
        bits = np.unpackbits(data[key])[: side * side].reshape(side, side).astype(np.uint8) * 255
    image = Image.fromarray(bits)
    return np.asarray(image.resize((size, size), Image.Resampling.NEAREST)) > 127 if side != size else bits > 127


# ------------------------------------------------------------------ chart
def plot_training(folds: dict, variant: str, out: Path) -> Path | None:
    histories = {f: e["history"] for f, e in folds.items() if e["history"]}
    if not histories:
        return None
    keys = [("loss", "Loss total"), ("cls", "Loss klasifikasi (KL)"), ("count", "Loss count"),
            ("seg", "Loss segmentasi"), ("morph", "Loss morfologi")]
    has_val = any("val_macro_f1" in h[0] for h in histories.values() if h)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, (key, title) in zip(axes.flat, keys):
        for fold, history in histories.items():
            ax.plot([h["epoch"] for h in history], [h[key] for h in history], alpha=0.8, label=f"fold {fold}")
        ax.set(title=title, xlabel="epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.25)
    ax = axes.flat[5]
    if has_val:
        for fold, history in histories.items():
            vals = [(h["epoch"], h["val_macro_f1"], h["val_qwk"]) for h in history if "val_macro_f1" in h]
            if vals:
                ax.plot([v[0] for v in vals], [v[1] for v in vals], label=f"F1 fold {fold}")
                ax.plot([v[0] for v in vals], [v[2] for v in vals], "--", label=f"QWK fold {fold}")
        ax.set(title="Validasi (split dalam)", xlabel="epoch", ylim=(0, 1))
    else:
        ax.text(0.5, 0.5, "Tidak ada validasi\n(run final memakai epoch terakhir)", ha="center", va="center",
                transform=ax.transAxes)
        ax.axis("off")
    first = next(iter(histories.values()))
    switch = next((h["epoch"] for h in first if h.get("phase") == 2), None)
    for ax in axes.flat:
        if switch and ax.get_visible() and ax.has_data():
            ax.axvline(switch - 0.5, color="gray", linestyle=":")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"Kurva training {variant} (garis putus-putus = encoder dibuka)")
    fig.tight_layout()
    path = out / f"training_curves_{variant}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def draw_confusion(ax, cm: np.ndarray, title: str, normalize: bool) -> None:
    values = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set(xticks=range(4), yticks=range(4), xticklabels=["L0", "L1", "L2", "L3"],
           yticklabels=["L0", "L1", "L2", "L3"], xlabel="prediksi", ylabel="asli", title=title)
    top = 1.0 if normalize else (values.max() if values.size else 1)
    for i in range(4):
        for j in range(4):
            text = f"{values[i, j]:.2f}" if normalize else str(int(values[i, j]))
            ax.text(j, i, text, ha="center", va="center", fontsize=10,
                    color="white" if values[i, j] > 0.6 * top else "black",
                    fontweight="bold" if i == j else "normal")


def plot_confusions(folds: dict, rows: list[dict], variant: str, out: Path) -> list[Path]:
    paths = []
    true, pred = np.array([r["true"] for r in rows]), np.array([r["pred"] for r in rows])
    cm = confusion(true, pred)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    draw_confusion(axes[0], cm, f"{variant}: pooled (jumlah, n={len(rows)})", False)
    draw_confusion(axes[1], cm, f"{variant}: pooled (per baris = recall)", True)
    fig.tight_layout()
    paths.append(out / f"confusion_{variant}.png")
    fig.savefig(paths[-1], dpi=140)
    plt.close(fig)
    present = sorted({r["fold"] for r in rows})
    fig, axes = plt.subplots(1, len(present), figsize=(4.2 * len(present), 4), squeeze=False)
    for ax, fold in zip(axes[0], present):
        sel = [r for r in rows if r["fold"] == fold]
        draw_confusion(ax, confusion(np.array([r["true"] for r in sel]), np.array([r["pred"] for r in sel])),
                       f"fold {fold} (n={len(sel)})", False)
    fig.tight_layout()
    paths.append(out / f"confusion_by_fold_{variant}.png")
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)
    return paths


def plot_test_metrics(rows: list[dict], variant: str, out: Path) -> Path:
    present = sorted({r["fold"] for r in rows})
    names = ("accuracy", "macro_f1", "qwk")
    per_fold = []
    for fold in present:
        sel = [r for r in rows if r["fold"] == fold]
        per_fold.append(metrics_from_arrays(np.array([r["true"] for r in sel]), np.array([r["pred"] for r in sel])))
    pooled = metrics_from_arrays(np.array([r["true"] for r in rows]), np.array([r["pred"] for r in rows]))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    width = 0.8 / (len(present) + 1)
    for i, name in enumerate(names):
        for j, fold in enumerate(present):
            axes[0].bar(i + j * width, per_fold[j][name], width, color=plt.cm.Blues(0.35 + 0.4 * j / max(len(present), 1)),
                        label=f"fold {fold}" if i == 0 else None)
        axes[0].bar(i + len(present) * width, pooled[name], width, color="#1d3557", label="pooled" if i == 0 else None)
    lowest = min([pooled[n] for n in names] + [m[n] for m in per_fold for n in names] + [0.0])
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set(xticks=np.arange(3) + 0.4, xticklabels=["akurasi", "macro-F1", "QWK"],
                ylim=(min(lowest - 0.05, 0.0), 1), title=f"{variant}: metrik test per fold")
    axes[0].legend(fontsize=8, ncol=2)
    true = np.array([r["true"] for r in rows])
    pred = np.array([r["pred"] for r in rows])
    recalls = [pooled[f"recall_{k}"] for k in range(4)]
    bars = axes[1].bar(range(4), np.nan_to_num(recalls), color=COLORS)
    for k, bar in enumerate(bars):
        n_k, hit = int((true == k).sum()), int(((true == k) & (pred == k)).sum())
        lo, hi = wilson(hit, n_k)
        point = hit / max(n_k, 1)
        if n_k:
            axes[1].errorbar(k, point, yerr=[[max(point - lo, 0.0)], [max(hi - point, 0.0)]], color="black", capsize=4)
        axes[1].text(k, min(max(hi, point) + 0.03, 1.02) if n_k else 0.03, f"{hit}/{n_k}", ha="center", fontsize=10)
    axes[1].set(xticks=range(4), xticklabels=CLASS_NAMES, ylim=(0, 1.1), title=f"{variant}: recall per kelas (pooled, CI Wilson)")
    plt.setp(axes[1].get_xticklabels(), fontsize=8)
    fig.tight_layout()
    path = out / f"test_metrics_{variant}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_counts(rows: list[dict], variant: str, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    regular = [r for r in rows if not r["censored"]]
    for k in range(3):
        sel = [r for r in regular if r["true"] == k]
        axes[0].scatter([r["true_count"] for r in sel], [r["pred_count"] for r in sel], s=14, alpha=0.6, color=COLORS[k], label=CLASS_NAMES[k])
    top = max([r["true_count"] for r in regular] + [r["pred_count"] for r in regular] + [10])
    axes[0].plot([0, top], [0, top], "k--", linewidth=1)
    for border in (5, 20, 50):
        axes[0].axvline(border, color="gray", linestyle=":")
        axes[0].axhline(border, color="gray", linestyle=":")
    mae = np.mean([abs(r["pred_count"] - r["true_count"]) for r in regular]) if regular else float("nan")
    axes[0].set(xlabel="count NNEW (asli)", ylabel="count prediksi", title=f"{variant}: count L0-L2 (MAE {mae:.2f})")
    axes[0].legend(fontsize=8)
    l3 = [r["pred_count"] for r in rows if r["censored"]]
    if l3:
        axes[1].hist(l3, bins=15, color=COLORS[3], alpha=0.85)
        axes[1].axvline(51, color="black", linestyle="--", label="batas Level 3 (51)")
        below = np.mean([c < 51 for c in l3])
        axes[1].set(title=f"{variant}: prediksi count Level 3 ({100 * below:.0f}% < 51)", xlabel="count prediksi")
        axes[1].legend()
    else:
        axes[1].axis("off")
    fig.tight_layout()
    path = out / f"count_{variant}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ galeri citra
def draw_tile(ax, row: dict, folds: dict, package: Path, show_marker: bool = True) -> None:
    stem = Path(row["filename"]).stem
    ax.imshow(Image.open(package / "images" / row["filename"]).convert("RGB"))
    gt_path = package / "masks" / f"{stem}.png"
    if gt_path.is_file():
        gt = np.asarray(Image.open(gt_path).convert("L")) > 127
        if gt.any():
            ax.contour(gt, levels=[0.5], colors="#00ff66", linewidths=0.6)
    pm = load_pred_mask(folds, row["fold"], row["filename"])
    if pm is not None and pm.any():
        ax.contour(pm, levels=[0.5], colors="#ff2d2d", linewidths=0.6)
    ok = row["true"] == row["pred"]
    tag = " [duplikat berlabel konflik]" if row["dup_conflict"] else ""
    count_asli = ">50" if row["censored"] else f"{row['true_count']:.0f}"
    ax.set_title(f"{stem}{tag}\nasli L{row['true']} -> prediksi L{row['pred']} (p={row['probs'][row['pred']]:.2f})\n"
                 f"count {row['pred_count']:.0f} (asli {count_asli}) | fold {row['fold']}",
                 fontsize=7.5, color="#1b7f3b" if ok else "#c1121f")
    ax.set_xticks([])
    ax.set_yticks([])
    if show_marker:
        for spine in ax.spines.values():
            spine.set_edgecolor("#1b7f3b" if ok else "#c1121f")
            spine.set_linewidth(3)


def gallery(rows: list[dict], folds: dict, package: Path, path_stem: Path, title: str, per_page: int, max_pages: int,
            cols: int = 4) -> list[Path]:
    paths = []
    pages = [rows[i:i + per_page] for i in range(0, len(rows), per_page)][:max_pages]
    for number, page in enumerate(pages, 1):
        n_rows = (len(page) + cols - 1) // cols
        fig, axes = plt.subplots(n_rows, cols, figsize=(4.4 * cols, 4.3 * n_rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, row in zip(axes.flat, page):
            ax.axis("on")
            draw_tile(ax, row, folds, package)
        fig.suptitle(f"{title} (halaman {number}/{len(pages)}) | hijau = mask GT, merah = mask prediksi", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = path_stem.with_name(f"{path_stem.name}_p{number}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths


def compare_plot(summary: dict, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    names = list(summary)
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        vals = [summary[name][k] for k in ("accuracy", "macro_f1", "qwk", "adjacent_accuracy")]
        axes[0].bar(np.arange(4) + i * width, vals, width, label=name)
        axes[1].bar(np.arange(4) + i * width, [np.nan_to_num(summary[name][f"recall_{k}"]) for k in range(4)], width, label=name)
    axes[0].set(xticks=np.arange(4) + 0.4, xticklabels=["akurasi", "macro-F1", "QWK", "akurasi ±1"], ylim=(0, 1), title="Metrik pooled")
    axes[1].set(xticks=np.arange(4) + 0.4, xticklabels=["L0", "L1", "L2", "L3"], ylim=(0, 1), title="Recall per kelas (pooled)")
    axes[0].legend()
    fig.tight_layout()
    path = out / "compare_variants.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--per-page", type=int, default=12)
    parser.add_argument("--max-error-pages", type=int, default=2)
    args = parser.parse_args()

    out = args.out or args.runs_dir / args.experiment / "visuals"
    out.mkdir(parents=True, exist_ok=True)
    produced, summary = [], {}
    for variant in args.variants:
        folds = load_runs(args.runs_dir, args.experiment, variant, args.seed)
        if not folds:
            print(f"⚠️  {variant}: tidak ada run seed {args.seed}")
            continue
        print(f"\n🔎 {variant}: fold ditemukan {sorted(folds)}")
        path = plot_training(folds, variant, out)
        if path:
            produced.append(path)
            print(f"   📈 {path.name}")
        rows = pooled_rows(folds)
        if not rows:
            print("   ⏭️  belum ada test_predictions.csv (run tuning?), lewati chart test")
            continue
        for path in plot_confusions(folds, rows, variant, out):
            produced.append(path)
            print(f"   🧮 {path.name}")
        produced.append(plot_test_metrics(rows, variant, out))
        print(f"   📊 {produced[-1].name}")
        produced.append(plot_counts(rows, variant, out))
        print(f"   🔢 {produced[-1].name}")
        summary[variant] = metrics_from_arrays(np.array([r["true"] for r in rows]), np.array([r["pred"] for r in rows]))

        wrong = [r for r in rows if r["true"] != r["pred"]]
        wrong.sort(key=lambda r: (-abs(r["true"] - r["pred"]), -r["probs"][r["pred"]]))
        with (out / f"misclassified_{variant}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["filename", "fold", "true", "pred", "p_pred", "p_true", "pred_count", "true_count",
                             "count_censored", "dup_label_conflict"])
            for r in wrong:
                writer.writerow([r["filename"], r["fold"], r["true"], r["pred"], f"{r['probs'][r['pred']]:.3f}",
                                 f"{r['probs'][r['true']]:.3f}", f"{r['pred_count']:.1f}", r["true_count"],
                                 r["censored"], r["dup_conflict"]])
        print(f"   ❗ salah tebak {len(wrong)}/{len(rows)} -> misclassified_{variant}.csv")
        for path in gallery(wrong, folds, args.package, out / f"errors_{variant}",
                            f"{variant}: citra salah tebak (terparah dulu)", args.per_page, args.max_error_pages):
            produced.append(path)
            print(f"   🖼️  {path.name}")
        level3 = sorted([r for r in rows if r["true"] == 3], key=lambda r: (r["true"] == r["pred"], r["filename"]))
        if level3:
            for path in gallery(level3, folds, args.package, out / f"level3_{variant}",
                                f"{variant}: SEMUA citra Level 3 (border hijau = benar, merah = salah)", 20, 1, cols=5):
                produced.append(path)
                print(f"   🔬 {path.name}")
    if len(summary) >= 2:
        produced.append(compare_plot(summary, out))
        print(f"\n⚖️  {produced[-1].name}")
    (out / "visuals_index.json").write_text(json.dumps([str(p.name) for p in produced], indent=2) + "\n", encoding="utf-8")
    print(f"\n✅ {len(produced)} gambar tersimpan di {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
