#!/usr/bin/env python3
"""Ringkas data training dari manifest controlled augmentation.

Menjawab: berapa baris per split/kelas, berapa sintetis, statistik count,
dan berapa optimizer update yang diharapkan untuk jumlah epoch tertentu.

Contoh:
    python scripts/summarize_training_data.py \
      --manifest step45_controlled/controlled_aug_manifest.csv \
      --batch-size 4 --epochs 100 --output-dir .
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ["levle0", "levle1", "levle2", "levle3"]


def is_synthetic(row: dict[str, str]) -> bool:
    return bool(str(row.get("augmentation_source", "")).strip()
                or str(row.get("augmentation_index", "")).strip())


def count_value(row: dict[str, str]) -> float | None:
    raw = row.get("nnew_count")
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def summarize(manifest: Path, batch_size: int, epochs: int) -> dict:
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Manifest kosong: {manifest}")

    by_split: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_split[row.get("split", "")].append(row)

    summary = {
        "manifest": str(manifest),
        "batch_size": batch_size,
        "epochs": epochs,
        "splits": {},
        "warnings": [],
    }
    for split in ("train", "val", "test"):
        split_rows = by_split.get(split, [])
        if not split_rows and split == "val":
            continue
        class_total = Counter(int(row["label_index"]) for row in split_rows)
        class_synth = Counter(int(row["label_index"]) for row in split_rows if is_synthetic(row))
        class_real = {cls: class_total[cls] - class_synth[cls] for cls in range(4)}
        summary["splits"][split] = {
            "rows": len(split_rows),
            "synthetic": sum(class_synth.values()),
            "by_class": {
                LABELS[cls]: {
                    "total": class_total[cls],
                    "original": class_real[cls],
                    "synthetic": class_synth[cls],
                }
                for cls in range(4)
            },
        }

    train = by_split.get("train", [])
    test = by_split.get("test", [])
    updates_per_epoch = math.ceil(len(train) / batch_size) if train else 0
    summary["updates_per_epoch"] = updates_per_epoch
    summary["expected_updates"] = updates_per_epoch * epochs
    summary["test_rows"] = len(test)

    counts_by_class: dict[int, list[float]] = defaultdict(list)
    missing_counts = 0
    for row in train:
        value = count_value(row)
        if value is None:
            missing_counts += 1
            continue
        counts_by_class[int(row["label_index"])].append(value)
    summary["train_count_stats"] = {
        LABELS[cls]: {
            "n": len(values),
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        }
        for cls, values in sorted(counts_by_class.items())
    }

    train_synth = summary["splits"].get("train", {}).get("synthetic", 0)
    if train:
        synth_share = train_synth / len(train)
        summary["synthetic_share"] = synth_share
        if synth_share > 0.7:
            summary["warnings"].append(
                f"Synthetic share tinggi: {synth_share:.1%} dari train.")
    if missing_counts:
        summary["warnings"].append(
            f"{missing_counts} baris train tanpa nnew_count; count loss akan fallback/0.")
    if any(is_synthetic(row) for row in test):
        summary["warnings"].append("Ada baris sintetis di test; ini tidak boleh terjadi.")
    l3_train = summary["splits"].get("train", {}).get("by_class", {}).get("levle3", {})
    if l3_train.get("original", 0) < 20:
        summary["warnings"].append(
            f"Level 3 original train hanya {l3_train.get('original', 0)} citra; CI akan lebar.")
    return summary


def render_markdown(summary: dict) -> str:
    lines = [
        "# Training data summary", "",
        f"- Manifest: `{summary['manifest']}`",
        f"- Batch: {summary['batch_size']}; epoch: {summary['epochs']}",
        f"- Updates/epoch: **{summary['updates_per_epoch']}**; "
        f"expected total updates: **{summary['expected_updates']}**", "",
    ]
    for split, data in summary["splits"].items():
        lines += [f"## {split}", "",
                  "| Kelas | Original | Synthetic | Total |",
                  "|---|---:|---:|---:|"]
        for label, values in data["by_class"].items():
            lines.append(f"| {label} | {values['original']} | {values['synthetic']} | {values['total']} |")
        lines += [f"| **Total** | **{data['rows'] - data['synthetic']}** | "
                  f"**{data['synthetic']}** | **{data['rows']}** |", ""]
    if summary.get("train_count_stats"):
        lines += ["## Count NNEW (train)", "",
                  "| Kelas | n | Median | Min | Max |", "|---|---:|---:|---:|---:|"]
        for label, stats in summary["train_count_stats"].items():
            lines.append(f"| {label} | {stats['n']} | {stats['median']} | "
                         f"{stats['min']} | {stats['max']} |")
        lines.append("")
    if summary["warnings"]:
        lines += ["## Peringatan", ""] + [f"- {item}" for item in summary["warnings"]] + [""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    summary = summarize(args.manifest, args.batch_size, args.epochs)
    markdown = render_markdown(summary)
    print(markdown)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "training_data_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (args.output_dir / "training_data_summary.md").write_text(
            markdown + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
