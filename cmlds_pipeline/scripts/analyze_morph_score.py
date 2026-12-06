#!/usr/bin/env python3
"""Analisis LOKAL skor morfologi `m` (tanpa GPU, tanpa training).

Menjawab: apakah `m` membawa informasi BARU di luar jumlah lesi (count)?
Dan: pada LAM berapa target A4 benar-benar berbeda dari A3?

Contoh:
  ../.venv/bin/python cmlds_pipeline/scripts/analyze_morph_score.py
  ../.venv/bin/python cmlds_pipeline/scripts/analyze_morph_score.py --package cmlds_pipeline/data/package --lams 0.5 1.5 3.0
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PIPELINE = HERE.parents[1]
SPEC = importlib.util.spec_from_file_location("train_cmlds", HERE.parent / "train_cmlds.py")
tc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tc)

FEATURES = ("area", "comps", "spread")


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    out = np.empty(len(values))
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        out[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return out


def spearman(a, b) -> float:
    a, b = ranks(np.asarray(a, float)), ranks(np.asarray(b, float))
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def r2_of_regression(y: np.ndarray, columns: list[np.ndarray]) -> float:
    x = np.column_stack([np.ones(len(y))] + columns)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    return float(1.0 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, default=PIPELINE / "data" / "package")
    parser.add_argument("--lams", type=float, nargs="+", default=[0.5, 1.5, 3.0])
    parser.add_argument("--sigma", type=float, default=3.0)
    parser.add_argument("--sigma-min", type=float, default=1.5)
    parser.add_argument("--sigma-max", type=float, default=6.0)
    parser.add_argument("--eps-min", type=float, default=0.6)
    parser.add_argument("--out", type=Path, default=PIPELINE / "data" / "reports" / "morph_score_analysis.csv")
    args = parser.parse_args()

    rows = tc.load_rows(args.package)
    stats = tc.morph_stats(rows)                     # statistik semua baris: cukup untuk analisis deskriptif
    m = np.array([tc.morph_score(r, stats) for r in rows])
    count = np.array([r["count"] for r in rows], float)
    label = np.array([r["label"] for r in rows])
    censored = np.array([r["censored"] for r in rows]) == 1
    log_count = np.log1p(count)
    ok = ~censored                                   # count Level 3 acak (tersensor): jangan dipakai korelasi
    print(f"📦 {len(rows)} citra | Level 3 tersensor dikeluarkan dari korelasi count: {int(censored.sum())}")
    print(f"🎚️ skor m: min {m.min():.3f}  median {np.median(m):.3f}  maks {m.max():.3f}  std {m.std():.3f}\n")

    print("🔗 1) Apakah m cuma mengulang count? (Spearman, L0–L2)")
    print(f"   m vs count        : {spearman(m[ok], count[ok]):+.3f}")
    print(f"   m vs label        : {spearman(m, label):+.3f}  (semua kelas)")
    for name in FEATURES:
        v = np.array([r[name] for r in rows], float)
        print(f"   {name:<7} vs count : {spearman(v[ok], count[ok]):+.3f}")
    r2 = r2_of_regression(log_count[ok], [m[ok]])
    print(f"   R² log-count dari m saja: {r2:.3f}  → {r2 * 100:.0f}% variasi count dijelaskan oleh m")

    print("\n🧩 2) Informasi di luar count: korelasi m vs count DI DALAM tiap kelas")
    for k in range(4):
        sel = (label == k) & ok
        if sel.sum() >= 10:
            print(f"   Level {k}: n={int(sel.sum()):>3}  m vs count {spearman(m[sel], count[sel]):+.3f}  "
                  f"std m {m[sel].std():.3f}")
        else:
            print(f"   Level {k}: n={int(sel.sum()):>3}  (terlalu sedikit/tersensor)")

    print("\n🎛️ 3) Seberapa beda target A4 dari A3 pada tiap LAM")
    base_args = argparse.Namespace(sigma=args.sigma, sigma_min=args.sigma_min, sigma_max=args.sigma_max,
                                   lam=0.0, eps_min=args.eps_min)
    a3 = np.array([tc.make_target4(r, "lds_count", stats, base_args) for r in rows])
    near = np.array([min(abs(r["count"] - b) for b in (5.5, 20.5, 50.5)) <= 4 for r in rows])
    table = []
    for lam in args.lams:
        a = argparse.Namespace(**{**vars(base_args), "lam": lam})
        a4 = np.array([tc.make_target4(r, "cm_lds", stats, a) for r in rows])
        sig = np.array([float(np.clip(args.sigma * (1 + lam * (mi - 0.5)), args.sigma_min, args.sigma_max)) for mi in m])
        l1 = np.abs(a4 - a3).sum(1)
        flip = (a4.argmax(1) != a3.argmax(1)).mean()
        table.append((lam, sig.min(), sig.max(), l1.mean(), np.percentile(l1, 95), (l1 > 0.05).mean(),
                      l1[near].mean() if near.any() else float("nan"), flip))
        print(f"   LAM {lam:<4}: sigma {sig.min():.2f}–{sig.max():.2f} | selisih L1 rata-rata {l1.mean():.3f} "
              f"(p95 {np.percentile(l1, 95):.3f}) | {100 * (l1 > 0.05).mean():.0f}% citra berubah >0,05 | "
              f"dekat batas kelas {l1[near].mean():.3f} | argmax berubah {100 * flip:.1f}%")

    print("\n🩺 4) Pembacaan cepat")
    r_mc = spearman(m[ok], count[ok])
    if abs(r_mc) > 0.8:
        print(f"   ⚠️ |m vs count| = {abs(r_mc):.2f} tinggi: m hampir cuma mengulang count → A4 sulit melampaui A3.")
    elif abs(r_mc) < 0.3:
        print(f"   ⚠️ |m vs count| = {abs(r_mc):.2f} rendah: m hampir tak berhubungan dengan jumlah lesi → mungkin hanya derau.")
    else:
        print(f"   ✅ |m vs count| = {abs(r_mc):.2f} sedang: m berkaitan dengan keparahan tetapi tidak identik dengan count.")
    print("   Target A4 baru berarti kalau selisih L1 rata-rata ≳ 0,05 dan terpusat di dekat batas kelas.")
    print("   (Ini analisis deskriptif; bukti manfaatnya tetap harus dari A4 vs A3 pada pooled out-of-fold.)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["filename", "label", "count", "censored", "m", "area", "comps", "spread"])
        for r, mi in zip(rows, m):
            w.writerow([r["filename"], r["label"], r["count"], r["censored"], f"{mi:.4f}",
                        r["area"], r["comps"], r["spread"]])
    print(f"\n💾 Per-citra: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
