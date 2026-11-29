# RUN E5a-100ep — Hybrid AMFM + Counting Head, Budget 100 Epoch

**Protokol:** 60/40 tanpa validation · controlled augmentation (300/class, cap 7×)
· model hibrida AMFM · auxiliary counting head · **budget referensi 100 epoch**.

Dokumen ini adalah varian long-run dari `RUN_E5A_COUNT_60_40.md`. Semua
prasyarat data, label, dan gate tetap sama; yang berubah hanya budget epoch,
folder Step 46, run ID Step 47, dan folder evaluasi Step 48.

---

## 1. Definisi run

| Komponen | Nilai |
|---|---|
| Run ID | `recovery_E5a_controlled300_cap7_100ep_01` |
| Model | `ProposalHybridResNet50`, `variant=proposed` (AMFM aktif) |
| Tugas | segmentasi + grading + morfologi + regresi jumlah lesi |
| Target count | `nnew_count` (NNEW), fallback `n_circles` hanya bila tidak ada |
| Split | 60% train / 0% val / 40% test |
| Augmentasi | controlled: target 300/class, cap 7×, seed 42 |
| Class weighting | `none` (uniform) |
| Epoch | phase1 40 + phase2 60 = **100** |
| Gate budget | `STEP46_BUDGET_EPOCHS = 100` |
| Checkpoint | epoch terakhir pada budget tetap; tanpa early stopping |
| Test | dibuka sekali di Step 48, setelah checkpoint terkunci |

Run ini **bukan** E2 dan **bukan** E5a 50 epoch. Jangan mencampur folder, gate,
atau hasilnya.

---

## 2. Perbedaan dengan E5a 50 epoch

| Item | E5a 50ep | E5a 100ep |
|---|---|---|
| `STEP46_BUDGET_EPOCHS` | 50 | 100 |
| Phase 1 / 2 | 20 / 30 | 40 / 60 |
| Step 46 output | `step46_weighting_60_40_e5a` | `step46_weighting_60_40_e5a_100ep` |
| Step 47 run ID | `..._02` | `..._100ep_01` |
| Step 48 folder | `..._e5a` | `..._e5a_100ep` |
| Update budget | 8.500 (contoh) | 17.000 (2×) |

Selain itu, konfigurasi model, split, augmentasi, dan seed harus identik.

---

## 3. Prasyarat

Sama seperti E5a 50 epoch:

0. Perbaikan `count_head` sudah di-commit dan **di-push ke GitHub main**.
   Notebook mengambil trainer dari main, jadi tanpa push Colab akan memakai
   kode lama.
1. Manifest sumber memakai label NNEW dan punya kolom `nnew_count`.
2. Step 42 dijalankan ulang dari manifest baru.
3. Step 43B 60/40 selesai, dengan near-duplicate **dilewati**
   (`STEP43_SKIP_NEAR_REVIEW=True`).
4. Step 45 controlled augmentation PASS.
5. Gate Step 46 untuk budget 100 epoch **PASS**.
6. E2 sudah dijalankan dengan budget yang sama **jika** ingin klaim efek count
   head. Kalau tidak, hasil 100 epoch hanya boleh dilaporkan sebagai long-run.

Rincian prasyarat data dan audit ada di `RUN_E5A_COUNT_60_40.md`.

---

## 4. Step 49 — preset 100 epoch

Jalankan cell terakhir notebook **sebelum** Step 46:

```python
LONG_RUN_ENABLED = True
LONG_RUN_EPOCHS = 100
LONG_RUN_PHASE1 = 40
LONG_RUN_PHASE2 = 60
LONG_RUN_TAG = '100ep'
```

Preset mengatur:

| Variabel | Nilai |
|---|---|
| `STEP46_OUTPUT` | `RECOVERY_ROOT/'step46_weighting_60_40_e5a_100ep'` |
| `STEP46_BUDGET_EPOCHS` | `100` |
| `STEP47_RUN_ID` | `recovery_E5a_controlled300_cap7_100ep_01` |
| `STEP47_PHASE1_EPOCHS` | `40` |
| `STEP47_PHASE2_EPOCHS` | `60` |
| `STEP47_COUNT_HEAD` | `True` |
| `STEP47_COUNT_WEIGHT` | `0.1` |
| `STEP47_MAX_OPTIMIZER_STEPS` | `None` (ambil dari gate) |
| `STEP47_MANIFEST_OVERRIDE` | `STEP45_OUTPUT/'controlled_aug_manifest.csv'` |
| `STEP48_INFER_OUTPUT` | `RECOVERY_ROOT/'step48_test_infer_e5a_100ep'` |
| `STEP48_REPORT_OUTPUT` | `RECOVERY_ROOT/'step48_final_report_e5a_100ep'` |

Cell ini hanya mengatur variabel. Ia tidak menjalankan training.

---

## 5. Urutan eksekusi

**Wajib:** Step 49 → Step 46 → Step 47 → Step 48.

### 5.1 Step 46 — gate budget 100

Setelah preset:

```python
RUN_STEP46_WEIGHTING = True
```

Step 46 harus membuat gate baru di
`step46_weighting_60_40_e5a_100ep/pretraining_go_no_go.md`.

Gate lama 50 epoch **tidak boleh** dipakai. Notebook sekarang memeriksa
`budget.reference_epochs`; kalau folder gate berisi 50, Step 46 tidak akan
auto-skip dan akan meminta folder baru.

### 5.2 Step 47 — training

```python
STEP46_APPROVED = True   # setelah gate PASS dan disetujui
RUN_STEP47_TRAINING = True
```

Guard baru akan menolak training kalau:

```
STEP47_PHASE1_EPOCHS + STEP47_PHASE2_EPOCHS != gate.budget.reference_epochs
```

Jadi 40 + 60 = 100 harus sama dengan gate 100. Kalau gate masih 50, training
tidak akan jalan—bukan berhenti diam-diam di epoch 33.

### 5.3 Step 48 — evaluasi test sekali

Gunakan folder baru:

```python
STEP48_INFER_OUTPUT = RECOVERY_ROOT / 'step48_test_infer_e5a_100ep'
STEP48_REPORT_OUTPUT = RECOVERY_ROOT / 'step48_final_report_e5a_100ep'
STEP48_TITLE = 'E5a 100 epoch — hybrid AMFM + count head, 60/40'
RUN_STEP48_EVAL = True
```

Test hanya dibuka sekali untuk run ini.

---

## 6. Budget 100 epoch

Step 46 menghitung:

```
reference_updates = ceil(reference_train_size / batch_size) × 100
```

Kalau gate 50 epoch mencatat **8.500 update**, gate 100 epoch menjadi
**17.000 update**. Nilai pastinya tetap diambil dari
`step46_metrics.json → budget.reference_updates`.

Ilustrasi:

| Ukuran | Nilai |
|---|---:|
| Update referensi 100ep | 17.000 |
| Train setelah controlled aug | ±1.031 |
| Update/epoch | 258 |
| Epoch aktual | `ceil(17.000/258) ≈ 66` |

Jadi "100 epoch" adalah **budget referensi**, bukan 100 pass atas data
augmentasi. Kalau `stopped_reason = max_optimizer_steps`, itu benar.

Jangan mengubah `STEP47_MAX_OPTIMIZER_STEPS` secara manual. Nilainya harus
sama dengan `reference_updates` dari gate.

---

## 7. Verifikasi setelah training

```bash
python scripts/verify_run_artifacts.py \
  --run-dir /path/training_runs/recovery_E5a_controlled300_cap7_100ep_01 \
  --expected-updates 17000 \
  --backup-dir /path/backup/recovery_E5a_controlled300_cap7_100ep_01
```

Yang harus lolos:

- `config.count_head == true`
- `test_metrics == null`
- `optimizer_steps_total == 17000`
- `checkpoint_selection == final_epoch_no_validation`
- `best_model.pt` dan `epoch_metrics.csv` ada dan tidak kosong
- hash ketiga artefak sama dengan salinan backup/Drive

Kalau `expected-updates` berbeda, pakai nilai gate, bukan angka 17.000.

---

## 8. Metrik yang dilaporkan

| Metrik | Alasan |
|---|---|
| Macro F1 | metrik utama, tidak didominasi kelas mayoritas |
| Recall L2/L3 | fokus masalah |
| Confusion matrix | arah kesalahan |
| Accuracy | sekunder |
| `count_mae`, `count_bias` | apakah counter benar-benar belajar |
| `pred_count_grade` vs `pred_class` | apakah jalur count lebih baik |
| CI 95% | L3 test sangat kecil |

Dengan L3 test sekitar 8 citra, satu citra = 12,5% recall. Jangan mengklaim
perbaikan dari selisih satu citra.

---

## 9. Aturan perbandingan

| Perbandingan | Boleh? | Catatan |
|---|---|---|
| E5a 100ep vs E5a 50ep | Boleh | Menjawab efek budget, bukan efek count head |
| E5a 100ep vs E2 50ep | **Tidak** untuk klaim count head | Budget berbeda |
| E5a 100ep vs E2 100ep | Boleh | E2 harus dijalankan dengan gate 100ep |
| E5a 100ep vs Prokhorov | Hati-hati | Split, data, dan protokol checkpoint berbeda |

Kalau ingin mengklaim "count head menaikkan akurasi pada budget 100 epoch",
E2 juga harus dijalankan pada budget 100 epoch dengan split dan seed yang sama.

Jangan memilih run berdasarkan skor test. Test dibuka sekali per run.

---

## 10. Guardrail

1. Jangan hanya mengubah Step 47; Step 46 harus ikut 100 epoch.
2. Jangan memakai gate 50 epoch untuk run 100 epoch.
3. Jangan memakai folder `_100ep` untuk hasil 50 epoch, atau sebaliknya.
4. Jangan memakai `n_circles` v2 bila `nnew_count` ada.
5. Jangan mencampur `class_weighting='balanced'` (itu E4).
6. Jangan memilih checkpoint atau bobot count dari test.
7. Jangan mengevaluasi test lebih dari sekali per run.
8. Catat near-duplicate dilewati; split hanya exact-duplicate-grouped.

---

## 11. Troubleshooting

| Gejala | Penyebab | Solusi |
|---|---|---|
| Step 46 minta folder baru | Gate lama 50 epoch, budget berubah | Pakai output `..._100ep` |
| Step 47 error `Phase epochs (...) != budget Step 46 (...)` | Phase dan gate tidak sama | Jalankan Step 46 budget 100, atau samakan phase |
| Training berhenti di ±33 epoch | Gate masih 50 epoch | Ulangi Step 46 dengan budget 100 |
| `optimizer_steps_total` 8.500 | Budget 50 epoch | Cek `budget.reference_epochs` |
| `count_head: false` | Flag tidak aktif | Jalankan Step 49, cek run ID baru |
| `test_metrics` tidak null | Test sudah dibuka | Jangan evaluasi ulang; pakai run baru |

---

## 12. Checklist

- [ ] Perbaikan `count_head` sudah di-push ke main.
- [ ] Manifest NNEW + `nnew_count` siap.
- [ ] Step 42–45 selesai untuk split 60/40.
- [ ] Near-duplicate dilewati dan dicatat.
- [ ] Step 49 dijalankan **sebelum** Step 46.
- [ ] Step 46 budget 100 PASS; `reference_updates` tercatat.
- [ ] Step 47 phase 40 + 60 = 100; run ID `_100ep_01`.
- [ ] `count_head=true`; `optimizer_steps_total == reference_updates`.
- [ ] Step 48 folder `_100ep`; test dibuka sekali.
- [ ] Verifier lolos dengan `--expected-updates` dari gate.
- [ ] Backup/Drive cocok hash-nya.
- [ ] Laporan menyebut budget 100 epoch dan batasan near-duplicate.
