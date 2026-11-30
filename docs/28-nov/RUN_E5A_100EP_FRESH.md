# RUN E5a 100ep — Fresh Folder (Step 50)

Satu langkah untuk menjalankan **E5a fixed 100 epoch** dari awal di folder baru,
tanpa menimpa hasil lama dan tanpa bergantung pada folder Step 42–46 yang lama.

Orkestrator: `scripts/run_e5a_100ep_fresh.py`
Cell notebook: **Step 50 — Fresh E5a 100 epoch**.
Panduan konsep dan metrik: `docs/28-nov/E5A_GUIDE.md`.

---

## 1. Apa yang dijalankan

| Tahap | Script | Output di `work_root` |
|---|---|---|
| Label NNEW (bila perlu) | `build_ground_truth_manifest.py` + `apply_ground_truth_labels.py` | `ground_truth/`, `refined_manifest_v2_nnew.csv` |
| Step 42 | `detect_exact_duplicates.py` | `step42_exact/` |
| Step 43B | `build_grouped_split.py` (`--skip-near-review`) | `step43_split/` |
| Step 45 | `build_controlled_augmentation.py` | `step45_controlled/` |
| Step 45b | `summarize_training_data.py` | `training_data_summary.json/md` |
| Step 46 | `audit_class_weighting.py` (`--budget-epochs 100`) | `step46_gate/` |
| Step 47 | trainer (`--count-head`, `--max-optimizer-steps 0`) | `training_run/` |
| Step 48 | inference + evaluation | `step48_infer/`, `step48_report/` |

Semua log ada di `work_root/logs/`.

---

## 2. Prasyarat

1. Script sudah di-commit dan **di-push ke GitHub main**. Cell Step 50 mengambil
   script dari main dengan `force=True`.
2. Manifest v2 dari Step 36 (`FULL_MASK_BASE/refined_manifest_v2.csv`)
   tersedia; kalau tidak, `REFINED_MANIFEST` dipakai sebagai fallback.
3. `ANNOT_JSON` dan folder `Classification` berisi `NNEW_trainval_0.txt` /
   `NNEW_test_0.txt` tersedia.
4. `IMAGE_DIR` berisi 1.204 citra.
5. Laporan audit Step 44 tersedia:
   `augmentation_quality_report.md`.
6. GPU/Colab siap untuk Step 47.

Kalau salah satu tidak ada, Step 50 berhenti di preflight dengan pesan path yang
kurang—bukan gagal di tengah training.

### Step sebelumnya: wajib atau tidak?

| Kebutuhan | Dibuat oleh | Wajib? |
|---|---|---|
| Drive/akses | Step 4 | Ya |
| `SCRIPTS_DIR` | Step 7/15 | Ya |
| Helper audit dataset | Step 8 | Ya, untuk preprocessing/audit |
| `refined_manifest_v2.csv` | Step 34 → 36 | **Ya** (sumber utama) |
| `REFINED_MANIFEST` | Step 18/23 | Fallback bila manifest v2 tidak ada |
| `ANNOT_JSON`, `IMAGE_DIR`, `Classification` | Setup | Ya |
| `augmentation_quality_report.md` | Step 44 | Ya, untuk gate Step 46 |
| Step 42, 43, 45, 46, 47, 48 | — | **Tidak**; Step 50 menjalankannya |
| Step 49 | — | **Tidak**; Step 50 punya preset sendiri |

Urutan minimal:

1. **Step 4, 7, 8** — environment, script, audit dataset.
2. **Step 34 → 36** — kalau `step36_full_v2/refined_manifest_v2.csv` belum ada.
   Kalau sudah ada, cukup set `FULL_MASK_BASE` ke folder itu.
3. **Step 44** — kalau `augmentation_quality_report.md` belum ada. Kalau sudah
   ada dari run sebelumnya, boleh dipakai ulang.
4. **Step 50** — jalankan `'dry_run'`, cek path, lalu `'cpu'`, lalu `'full'`.

Jangan menjalankan Step 42–49 secara manual kalau memakai Step 50; itu akan
menduplikasi output dan waktu.

---

## 3. Cara menjalankan

Buka cell **Step 50**. Default-nya langsung eksekusi penuh:

```python
FRESH_STAGE = 'full'   # 'dry_run' | 'cpu' | 'full'
```

| Stage | Yang dijalankan |
|---|---|
| `dry_run` | Cek path + cetak perintah; tidak menulis file |
| `cpu` | Label prep → Step 42 → 43B → 45 → 46 |
| `full` | Semua di atas → Step 47 (100 epoch) → Step 48 |

Untuk pertama kali, disarankan:

1. Set `FRESH_STAGE = 'dry_run'`, jalankan, periksa path.
2. Set `FRESH_STAGE = 'cpu'`, jalankan sampai gate Step 46.
3. Set `FRESH_STAGE = 'full'`, jalankan training + evaluasi.

Kalau path sudah yakin, langsung `'full'` juga boleh.

Path yang dicetak:

- `FRESH_ROOT` (folder baru bertimestamp)
- manifest
- visual report
- classification/image dir

---

## 4. Struktur output

```
work_root/
├── ground_truth/                     # bila label perlu dibuat
├── refined_manifest_v2_nnew.csv      # bila label perlu dipatch
├── step42_exact/
├── step43_split/
├── step45_controlled/
├── training_data_summary.json        # jumlah train/test, synthetic, update
├── training_data_summary.md
├── step46_gate/
├── training_run/
│   ├── best_model.pt
│   ├── metrics.json
│   └── epoch_metrics.csv
├── step48_infer/
├── step48_report/
├── logs/
└── run_status.json                   # setelah evaluasi
```

---

## 5. Verifikasi

Setelah training:

```bash
python scripts/verify_run_artifacts.py \
  --run-dir <work_root>/training_run \
  --expected-epochs 100 \
  --backup-dir <backup>/training_run
```

Sebelum training, baca `training_data_summary.md` untuk jumlah train/test per
kelas, synthetic share, dan `expected_updates`.

Yang harus benar:

- `config.count_head == true`
- `epochs_completed == 100`
- `test_metrics == null`
- `checkpoint_selection == final_epoch_no_validation`
- `best_model.pt` dan `epoch_metrics.csv` ada
- hash sama dengan backup

`optimizer_steps_total` mengikuti data: `100 × ceil(train_controlled / batch)`.
Kalau train controlled 1.000, hasilnya 25.000.

---

## 6. Kenapa aman dari timpa-menimpa

- `FRESH_ROOT` memakai timestamp: `e5a_100ep_fresh_YYYYmmdd_HHMMSS`.
- Script menolak `work_root` yang sudah berisi file.
- Semua output baru; tidak ada path Step 42–48 lama yang dipakai.
- Near-duplicate dilewati secara eksplisit (`--skip-near-review`).
- Gate Step 46 baru; bukan gate 50 epoch.

---

## 7. Troubleshooting

| Gejala | Penyebab | Solusi |
|---|---|---|
| `Work root sudah berisi file` | Folder timestamp sudah ada | Jalankan ulang; timestamp baru |
| Manifest v2 tidak ada | Step 36 belum selesai | Jalankan Step 36 atau set `REFINED_MANIFEST` |
| `Visual audit report tidak ada` | Step 44 belum/tidak ditemukan | Set `STEP44_OUTPUT` atau jalankan Step 44 |
| `NNEW_trainval_0.txt tidak ada` | `classification-dir` salah | Arahkan ke folder `Classification` |
| Gate Step 46 belum PASS | Artefak/audit tidak lengkap | Baca `step46_gate/pretraining_go_no_go.md` |
| `epochs_completed != 100` | Phase bukan 40+60 atau early stop | Cek argumen script |
| `test_metrics tidak null` | Test sudah dibuka | Jangan evaluasi ulang; pakai run baru |

---

## 8. Catatan protokol

- Ini **fixed-epoch**, bukan fixed-update. 100 epoch penuh; batas update Step 46
  dimatikan.
- Jangan membandingkan langsung dengan E2 50 epoch untuk klaim efek count head.
  Untuk itu, E2 harus dijalankan dengan mode 100 epoch yang sama.
- Near-duplicate tidak diperiksa; split hanya exact-duplicate-grouped.
- Laporan visual Step 44 yang dipakai adalah audit skema augmentasi lama; gate
  Step 46 hanya memeriksa keberadaannya. Audit visual controlled augmentation
  yang baru belum dijalankan dalam alur fresh ini.
- Test dibuka sekali per run.

---

## 9. Perintah manual (tanpa notebook)

```bash
python scripts/run_e5a_100ep_fresh.py \
  --scripts-dir /content/.../scripts \
  --work-root /content/drive/MyDrive/.../e5a_100ep_fresh_2026-11-30 \
  --original-manifest /path/step36_full_v2/refined_manifest_v2.csv \
  --annotations /path/Acne04-v2_annotations.json \
  --classification-dir /content/acne_images/Classification \
  --image-dir /content/acne_images/Classification/JPEGImages \
  --visual-report /path/step44/augmentation_quality_report.md \
  --epochs 100 --phase1 40 --phase2 60 \
  --execute --train --eval
```

Tanpa `--execute`, script hanya dry-run.
