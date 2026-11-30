# E5a — Panduan Lengkap: Tujuan, Varian, Cara Jalan, Testing, dan Metrik

Dokumen ini menjelaskan **E5a** dari awal sampai pelaporan: apa yang diuji,
varian yang tersedia, cara menjalankan, bagaimana test dibuka, metrik apa yang
dibaca, dan bagaimana menafsirkan hasilnya.

## 0. TL;DR

| Pertanyaan | Jawaban singkat |
|---|---|
| E5a menguji apa? | Apakah counting head menaikkan grading, terutama L2/L3 |
| Modelnya apa? | Hybrid AMFM yang sudah ada + head regresi lesi |
| Cara cepat | Step 50, `FRESH_STAGE='full'` |
| Split | 60/40, tanpa validation |
| Kapan test dibuka? | Sekali, di Step 48, setelah checkpoint dikunci |
| Metrik utama | Macro F1; pendukung recall L2/L3, count MAE/bias, CI |
| Pembanding sah | E2 pada budget yang sama |

**Alur cepat:**

```python
# Step 50
FRESH_STAGE = 'full'   # 'dry_run' | 'cpu' | 'full'
```

**Metrik yang wajib ada di laporan:**

```
Macro F1, recall L2, recall L3, confusion matrix,
count_mae, count_bias per grade, CI 95%
```

---

## Isi

1. Tujuan
2. Posisi E5a
3. Varian E5a
4. Model dan loss
5. Data dan split
6. Cara menjalankan
6b. Detail setiap step
6c. Data training
6d. Checkpoint
6e. Log epoch
7. Testing
8. Metrik
9. Interpretasi
10. Perbandingan
11. Verifikasi
12. Troubleshooting
13. Checklist
14. Ringkasan

Runbook operasional:

- `docs/28-nov/RUN_E5A_COUNT_60_40.md` — E5a 50 epoch
- `docs/28-nov/RUN_E5A_COUNT_100EP.md` — E5a fixed 100 epoch
- `docs/28-nov/RUN_E5A_100EP_FRESH.md` — Step 50, satu folder baru

---

## 1. Tujuan E5a

E5a menguji satu pertanyaan:

> Apakah supervisi eksplisit untuk **menghitung lesi** meningkatkan kualitas
> grading acne—terutama recall Level 2 dan Level 3—tanpa merusak performa
> kelas lain?

E5a **bukan** model baru dan bukan pengganti AMFM. Model tetap
`ProposalHybridResNet50` dengan AMFM. Yang ditambahkan hanya satu output:
regresi jumlah lesi.

### Hipotesis

| Hipotesis | Yang diharapkan |
|---|---|
| H1 | Count head menaikkan Macro F1 dibanding E2 |
| H2 | Count head menaikkan recall L2/L3 tanpa menjatuhkan L1 |
| H3 | Prediksi count cukup akurat (MAE/bias kecil), sehingga sinyalnya masuk akal |
| H4 | Grade dari count prediksi (`pred_count_grade`) mendekati atau melengkapi classifier |

### Bukan tujuan E5a

- Mengejar angka 84,11% Prokhorov; split, data, dan protokol checkpoint berbeda.
- Menggantikan segmentasi atau AMFM.
- Memilih checkpoint berdasarkan test.
- Menghapus ambiguitas label secara ajaib; label tetap NNEW.

---

## 2. Posisi E5a dalam rangkaian eksperimen

| ID | Data | Class weight | Count head | Tujuan |
|---|---|---|---|---|
| E1 | Tanpa augmentasi | Uniform | Tidak | Kontrol data asli |
| E2 | Controlled 300/cap7 | Uniform | Tidak | Baseline augmentasi |
| E3 | Legacy 1000/class | Uniform | Tidak | Pembanding skema lama (opsional) |
| E4 | Controlled 300/cap7 | Balanced | Tidak | Efek class weighting |
| **E5a** | Controlled 300/cap7 | Uniform | **Ya** | **Efek counting head** |
| E5b | Controlled 300/cap7 | Uniform | Count-primary LDS | Alternatif Prokhorov-style (belum di-wire) |

E5a selalu memakai data dan model yang sama dengan E2. Satu-satunya perbedaan
adalah count head. Tanpa E2, klaim “count head membantu” tidak sah.

---

## 3. Varian E5a

“E5a” adalah keluarga run. Yang membedakan adalah budget/epoch dan cara
menjalankan, bukan arsitektur.

| Varian | Run ID / folder | Budget | Catatan |
|---|---|---|---|
| **E5a-50ep** | `recovery_E5a_controlled300_cap7_02` | Fixed-update dari gate 50 epoch | Pembanding utama terhadap E2 50ep |
| **E5a-100ep** | `recovery_E5a_controlled300_cap7_100ep_01` | Fixed 100 epoch (`--max-optimizer-steps 0`) | Long-run; butuh gate 100ep |
| **E5a-100ep fresh** | `e5a_100ep_fresh_<timestamp>` | Fixed 100 epoch | Step 50; satu folder, tanpa menimpa |
| **E5a-AMFM-off** | Manual `--variant no_amfm` | Ikut run yang dipilih | Ablation AMFM; belum disediakan di Step 50 |

### Yang **bukan** E5a

- **E4 + count head**: itu dua variabel berubah sekaligus; tidak bisa
  memisahkan efek weighting dan counting.
- **E5b**: count-primary 65 bin + LDS. Berbeda loss dan berbeda jalur prediksi.
- **E5a dengan target count v2**: itu mencampur protokol NNEW dan v2.

### E5a-50ep vs E5a-100ep

| | E5a-50ep | E5a-100ep |
|---|---|---|
| Cara berhenti | `reference_updates` Step 46 | 100 epoch penuh |
| Update aktual | ±8.500 | ±25.000 (tergantung data) |
| Epoch aktual | ±34 | 100 |
| Pembanding yang sah | E2 50ep | E2 100ep (jika ada) |

Jangan membandingkan E5a-100ep dengan E2-50ep untuk klaim efek count head.

---

## 4. Model dan loss

Model: `ProposalHybridResNet50`, `variant='proposed'`.

Alur singkat:

```
ResNet-50 encoder
  → spatial attention
  → decoder segmentasi
  → morphology vector
  → AMFM (adaptive fusion)
  → classifier 4 kelas
  → count head (regresi)
```

### Count head

| Komponen | Nilai |
|---|---|
| Target | `log1p(nnew_count)` |
| Loss | SmoothL1 (default) atau MSE |
| Bobot | `0.1` |
| Input | fitur fused setelah AMFM |
| Output | satu angka `count_pred` |

Total loss:

```
loss = seg_weight * seg_loss
     + cls_weight * cls_loss
     + morph_weight * morph_loss
     + count_weight * count_loss
```

Bobot default tidak diubah. Jangan mengubah `count_weight` setelah melihat test.

### Kenapa `log1p`?

Count NNEW berkisar 1–65. `log1p` menstabilkan skala dan mencegah gambar dengan
50+ lesi mendominasi gradient. Konsekuensinya, resolusi di sekitar 50–65 lebih
kasar; ini salah satu alasan E5b (distribusi 65 bin) bisa relevan.

---

## 5. Data, split, dan label

| Komponen | Nilai |
|---|---|
| Dataset | Acne04-v2, 1.204 citra |
| Split | 60% train / 0% val / 40% test |
| Validation | Tidak ada |
| Augmentasi | Controlled 300/class, cap 7×, seed 42 |
| Near-duplicate | Dilewati; hanya exact-duplicate grouping |
| Label severity | NNEW (Hayashi dari count) |
| Target count | `nnew_count` (median antar fold) |
| Mask | V2 circle/refined sesuai manifest |

### Batasan data

- Level 3 hanya 19 citra; test L3 sekitar 8 citra. Satu citra = 12,5% recall.
- 18 file punya count berbeda antar fold; semua Level 3.
- Baris sintetis mewarisi count sumber; rotasi bisa memotong lesi.
- Near-duplicate tidak diperiksa; kebocoran dari pasangan sangat mirip belum
  dikecualikan.

---

## 6. Cara menjalankan

### A. Step 50 — fresh, satu folder (disarankan)

Ini cara paling aman dari timpa-menimpa. Default-nya langsung eksekusi penuh.

```python
FRESH_STAGE = 'full'   # 'dry_run' | 'cpu' | 'full'
```

| Stage | Yang dijalankan |
|---|---|
| `dry_run` | Cek path + cetak perintah; tidak menulis file |
| `cpu` | Label prep → Step 42 → 43B → 45 → 46 |
| `full` | Semua di atas → Step 47 (100 epoch) → Step 48 |

Pertama kali:

1. `FRESH_STAGE='dry_run'`; periksa path.
2. `FRESH_STAGE='cpu'`; pastikan gate Step 46 PASS.
3. `FRESH_STAGE='full'`; training + evaluasi.

Prasyarat:

- Script sudah di-push ke GitHub main.
- Manifest v2 dari Step 36 (`FULL_MASK_BASE/refined_manifest_v2.csv`) atau
  `REFINED_MANIFEST`; `ANNOT_JSON`, `IMAGE_DIR`, folder `Classification`.
- Laporan Step 44 `augmentation_quality_report.md`.
- GPU untuk Step 47.

Output:

```
e5a_100ep_fresh_<timestamp>/
├── ground_truth/                  (bila label perlu dibuat)
├── refined_manifest_v2_nnew.csv   (bila label perlu dipatch)
├── step42_exact/
├── step43_split/
├── step45_controlled/
├── step46_gate/
├── training_run/
├── step48_infer/
├── step48_report/
├── logs/
└── run_status.json
```

### B. Manual Step 49 → 46 → 47 → 48

Gunakan kalau tidak ingin Step 50.

1. Jalankan Step 49 (`LONG_RUN_ENABLED=True`, 100 epoch).
2. Step 46 dengan `RUN_STEP46_WEIGHTING=True`; gate baru harus PASS.
3. Step 47 dengan `STEP46_APPROVED=True`, `RUN_STEP47_TRAINING=True`.
4. Step 48 dengan folder `_100ep`.

Jangan hanya mengubah Step 47. Step 46 harus ikut 100 epoch.

### C. E5a-50ep

Gunakan runbook `RUN_E5A_COUNT_60_40.md`:

- `STEP47_RUN_ID='recovery_E5a_controlled300_cap7_02'`
- `STEP47_COUNT_HEAD=True`
- `STEP47_PHASE1_EPOCHS=20`, `STEP47_PHASE2_EPOCHS=30`
- `STEP47_MAX_OPTIMIZER_STEPS=None` (ambil dari gate 50ep)

### D. Step 51 — from zero (tanpa Step 1–49)

Kalau Colab benar-benar baru dan manifest belum ada, gunakan Step 51:

```python
FROM_ZERO_STAGE = 'full'   # 'setup' | 'manifest' | 'full'
```

Step 51 mount Drive, menyiapkan repo, mencari dataset, membuat manifest v2,
lalu menjalankan E5a 100 epoch. Panduan:
`docs/28-nov/RUN_E5A_FROM_ZERO.md`.

---

## 6b. Detail setiap step

### Step 42 — exact duplicates

| Item | Isi |
|---|---|
| Input | Manifest asli yang sudah dipatch label NNEW + `nnew_count` |
| Proses | Hash piksel SHA-256, grup duplikat exact, deteksi konflik label |
| Output | `clean_original_manifest.csv`, `exact_duplicate_groups.csv`, `label_mask_conflicts.csv`, `step42_metrics.json` |
| Dicek | Jumlah baris, grup duplikat, konflik label |
| Gagal jika | Manifest/gambar tidak terbaca, folder output sudah terisi |

Contoh hasil lama: 1.204 → 1.159 baris, 36 grup duplikat, 9 grup konflik
label. Angka 60/40 baru bisa berbeda.

Yang perlu dibaca: `step42_metrics.json` dan `label_mask_conflicts.csv`.
Jangan lanjut kalau ada konflik label baru yang belum diputuskan.

### Step 43A — near-duplicate (dilewati)

Tidak dijalankan. Split hanya memakai exact-duplicate groups. Konsekuensinya
tertulis di batasan laporan.

### Step 43B — grouped split 60/40

| Item | Isi |
|---|---|
| Input | `clean_original_manifest.csv`, `exact_duplicate_groups.csv` |
| Proses | Stratified group split, 60% train / 0% val / 40% test, seed 42 |
| Output | `split_manifest.csv`, `split_integrity.json`, `split_counts.csv`, `split_proposal.md` |
| Dicek | Status `PASS`, tidak ada grup lintas split, semua kelas ada di train/test |

Kalau `split_integrity.json` bukan `PASS`, training tidak boleh lanjut.

### Step 45 — controlled augmentation

| Item | Isi |
|---|---|
| Input | `split_manifest.csv` |
| Proses | Target 300/class, cap 7×, seed 42; hanya train yang diaugmentasi |
| Output | `controlled_aug_manifest.csv`, `controlled_aug_integrity.json`, `augmentation_lineage.csv`, `augmentation_config.json` |
| Dicek | Status `PASS`, tidak ada sintetis di test |

Rumus target:

```
target_c = max(n_c, min(300, 7 * n_c))
```

Level 3 tidak akan mencapai 300 kalau citra aslinya sedikit. Itu normal.

### Step 45b — ringkasan data training

| Item | Isi |
|---|---|
| Input | `controlled_aug_manifest.csv` |
| Proses | Hitung baris per split/kelas, sintetis vs original, statistik count |
| Output | `training_data_summary.json`, `training_data_summary.md` |
| Dicek | Jumlah train/test, synthetic share, `updates_per_epoch`, `expected_updates` |

Ini sumber angka resmi untuk “berapa data training”-nya. Jangan menebak dari
tabel lama.

### Step 46 — gate sebelum GPU

| Item | Isi |
|---|---|
| Input | Controlled manifest, split manifest, clean manifest, split integrity, controlled integrity, laporan audit visual |
| Proses | Hitung class weight dari train original, budget, cek artefak |
| Output | `step46_metrics.json`, `pretraining_go_no_go.md`, `experiment_matrix.yaml`, `training_budget.md` |
| Dicek | `ready_for_gpu == true`, `budget.reference_epochs == 100` |

Gate ini wajib PASS. Kalau tidak, jangan training.

### Step 47 — training

| Item | Isi |
|---|---|
| Input | `controlled_aug_manifest.csv` |
| Proses | Phase 1 freeze encoder 40 epoch; phase 2 unfreeze 60 epoch; total 100 |
| Loss | Segmentasi + grading + morfologi + `0.1 × count` |
| Output | `best_model.pt`, `last_checkpoint.pt`, `metrics.json`, `epoch_metrics.csv`, `history_partial.json` |
| Dicek | `count_head=true`, `epochs_completed=100`, `test_metrics=null` |

### Step 48 — inference dan evaluasi test

| Item | Isi |
|---|---|
| Input | `best_model.pt`, split test dari controlled manifest |
| Proses | Inference sekali, lalu hitung metrik |
| Output | `testing_predictions.csv`, `summary.json`, `test_metrics.json`, confusion matrix, `final_research_report.md` |
| Dicek | `pred_count`, `pred_count_grade`, `count_mae`, `count_bias` |

Test hanya dibuka di sini, sekali.

---

## 6c. Data training yang masuk

### Dataset dasar

- 1.204 citra Acne04-v2.
- Distribusi label NNEW: L0 487, L1 576, L2 122, L3 19.

### Split

- Train 60%, test 40%, tanpa validation.
- Exact duplicate dikelompokkan; near-duplicate dilewati.
- Test berisi citra original saja, tanpa sintetis.

Angka pasti train/test per kelas **tidak dihitung manual**. Baca
`<work_root>/training_data_summary.json` dan `.md` setelah Step 45b.

### Augmentasi

Rumus:

```
target_c = max(n_c, min(300, 7 * n_c))
synthetic_c = target_c - n_c
```

Ilustrasi memakai angka train 60/20/20 lama (bukan angka 60/40):

| Kelas | Original | Target | Synthetic |
|---|---:|---:|---:|
| L0 | 274 | 300 | 26 |
| L1 | 333 | 333 | 0 |
| L2 | 76 | 300 | 224 |
| L3 | 14 | 98 | 84 |
| **Total** | **697** | **1.031** | **334** |

Untuk split 60/40 baru, gunakan `training_data_summary.md`; angkanya bisa
berbeda.

### Batch dan update

```
updates_per_epoch = ceil(train_rows / batch_size)
expected_updates  = epochs × updates_per_epoch
```

Dengan batch 4 dan train 1.000: 250 update/epoch, 25.000 update untuk 100 epoch.
Dengan train 1.031: 258 update/epoch, 25.800 update.

### Count target

- `nnew_count` = median count antar fold.
- 18 file punya count berbeda antar fold; semua Level 3.
- Baris sintetis mewarisi count sumber; rotasi bisa memotong lesi.
- Kalau `nnew_count` kosong, trainer fallback ke `n_circles` v2. Jangan biarkan
  ini terjadi untuk E5a.

---

## 6d. Checkpoint: apakah jalan?

### File yang dihasilkan

| File | Isi | Dipakai untuk |
|---|---|---|
| `best_model.pt` | `state_dict` model akhir | Inference Step 48 |
| `last_checkpoint.pt` | Model + optimizer + RNG + history + args | Resume training |
| `metrics.json` | Ringkasan run + history | Verifikasi |
| `epoch_metrics.csv` | Metrik per epoch | Analisis kurva |
| `history_partial.json` | History sementara tiap epoch | Recovery setelah crash |

### Cara checkpoint dipilih

- **Tanpa validation (E5a):** `best_model.pt` = bobot epoch terakhir (100).
  Tidak ada pemilihan berdasarkan test atau validation.
- **Dengan validation:** `best_model.pt` diperbarui saat metrik validation
  membaik.

### Isi `last_checkpoint.pt`

Antara lain:

```
epoch, model_state_dict, phase1_optimizer_state_dict,
phase2_optimizer_state_dict, optimizer_steps_total,
python_rng_state, torch_rng_state, cuda_rng_state,
history, args
```

### Resume

```bash
python scripts/train_proposal_hybrid_resnet50_malds.py   ... --resume --output-dir <training_run>
```

Resume menolak checkpoint jika `variant`, `label_distribution`,
`no_validation`, atau `count_head` berbeda. Ini mencegah resume yang tidak
konsisten.

### Count head di checkpoint

- Jika checkpoint punya key `count_head.*`, inference membangun model dengan
  count head.
- Jika tidak, inference tidak membangun head.
- Step 48 tidak perlu flag tambahan.

### Cara memastikan checkpoint benar

1. `metrics.json`: `count_head=true`, `epochs_completed=100`,
   `test_metrics=null`.
2. `best_model.pt` ada dan ukurannya wajar (ratusan MB untuk ResNet-50).
3. Jalankan `verify_run_artifacts.py`.
4. Jalankan inference; kalau `pred_count` muncul, head terbaca.

Cek cepat `best_model.pt`:

```python
import torch
state = torch.load("<training_run>/best_model.pt", map_location="cpu", weights_only=True)
print("jumlah tensor:", len(state))
print("ada count head:", any(k.startswith("count_head.") for k in state))
```

Cek `last_checkpoint.pt`:

```python
ckpt = torch.load("<training_run>/last_checkpoint.pt", map_location="cpu", weights_only=False)
print("epoch:", ckpt["epoch"])
print("updates:", ckpt["optimizer_steps_total"])
print("count_head:", ckpt["args"]["count_head"])
```

Step 48 inference adalah uji runtime paling kuat: ia benar-benar memuat
`best_model.pt` ke model dan menghasilkan `pred_count`. Kalau inference
berhasil, checkpoint bisa dipakai.

Catatan: verifikasi runtime penuh hanya bisa dilakukan di environment dengan
torch/GPU; di mesin dokumen ini, yang diverifikasi adalah kode dan kontrak
artefak.

---

## 6e. Log epoch: cara membaca

### Console

Format baris:

```
Epoch 001/100 | phase1_freeze | train_loss=... train_acc=... train_kappa=... train_dice=...
```

- `phase1_freeze`: encoder dibekukan.
- `phase2_unfreeze`: seluruh model dilatih.
- `train_loss`: total loss (termasuk count untuk E5a).
- `train_dice`: kualitas segmentasi.

### `epoch_metrics.csv`

Kolom utama:

| Kolom | Arti |
|---|---|
| `epoch` | Nomor epoch |
| `phase` | `phase1_freeze` / `phase2_unfreeze` |
| `train_loss` | Total loss |
| `train_seg_loss` | Komponen segmentasi |
| `train_cls_loss` | Komponen grading |
| `train_morph_loss` | Komponen morfologi |
| `train_count_loss` | Komponen counting (E5a) |
| `train_count_mae` | MAE count dalam skala asli |
| `train_dice`, `train_iou` | Segmentasi |
| `train_acc`, `train_kappa` | Grading |
| `train_macro_f1` | Macro F1 train |
| `train_precision_0..3` | Precision per kelas |
| `train_recall_0..3` | Recall per kelas |
| `train_f1_0..3` | F1 per kelas |
| `train_support_0..3` | Jumlah sampel per kelas |
| `train_optimizer_steps` | Update optimizer epoch itu |

Tidak ada kolom `val_*` karena tanpa validation.

### Cara membaca kurva

- `train_count_mae` turun → counter belajar.
- `train_recall_3` naik → L3 mulai tertangkap.
- `train_loss` turun tapi `count_mae` stagnan → klasifikasi belajar, counting
  tidak.
- `train_count_loss` turun tapi `count_mae` naik → bisa jadi target/log scale
  bermasalah; cek `nnew_count`.

### Log files di Step 50

| File | Isi |
|---|---|
| `logs/47_train.log` | Console training lengkap |
| `logs/46_gate.log` | Gate Step 46 |
| `logs/48_infer.log` | Inference |
| `logs/48_eval.log` | Evaluasi |

---

## 7. Testing: kapan dan bagaimana

### Prinsip

- Test **tidak** dibuka saat training.
- Step 47 memakai `--skip-test-eval`.
- Checkpoint dikunci setelah training selesai.
- Step 48 membuka test **sekali** per run.
- Tidak ada pemilihan checkpoint berdasarkan test.

### Alur Step 48

1. **Inference** pada split test:
   - model dimuat dari `best_model.pt`;
   - `count_head` dideteksi otomatis dari checkpoint;
   - setiap gambar menghasilkan `pred_label`, `pred_count`, dan `pred_count_grade`.

2. **Evaluasi**:
   - confusion matrix;
   - Macro F1, per-class precision/recall/F1;
   - Wilson CI untuk recall;
   - cluster bootstrap bila `group_id` tersedia;
   - blok `counting` (MAE/bias per grade).

### Kolom `testing_predictions.csv`

| Kolom | Arti |
|---|---|
| `true_label_index` | Label NNEW 0–3 |
| `pred_label_index` | Prediksi classifier |
| `confidence` | Probabilitas kelas prediksi |
| `pred_count` | Jumlah lesi prediksi |
| `pred_count_grade` | Grade dari `pred_count` (Hayashi) |
| `true_count` | `nnew_count` |
| `count_error` | `pred_count - true_count` |
| `dice`, `iou` | Kualitas mask |

### Unit test (bukan test set)

```bash
python -m unittest discover -s tests
python -m unittest tests.test_count_head_smoke -v   # butuh torch
```

Unit test memeriksa kode, bukan performa model.

---

## 8. Metrik dan cara membaca

### Metrik utama

| Metrik | Definisi | Peran |
|---|---|---|
| **Macro F1** | rata-rata F1 per kelas | **utama**; tidak didominasi L0/L1 |
| **Recall L2** | TP L2 / semua L2 | fokus kelas menengah |
| **Recall L3** | TP L3 / semua L3 | fokus kelas langka |
| **Balanced accuracy** | rata-rata recall | ringkasan imbalance |
| **Confusion matrix** | arah kesalahan | diagnosis |
| Accuracy | benar / total | sekunder |
| Cohen’s kappa | agreement ordinal | sekunder |
| Ordinal MAE | jarak rata-rata prediksi | severity error |

### Metrik counting

| Metrik | Definisi | Arti |
|---|---|---|
| `count_mae` | mean(abs(pred_count - true_count)) | akurasi absolut |
| `count_bias` | mean(pred_count - true_count) | negatif = undercount |
| `by_true_grade.*` | MAE/bias per grade | melihat L3 khusus |
| `grade_from_count.accuracy` | akurasi grade dari count | apakah jalur count layak |
| `grade_from_count.macro_f1` | Macro F1 jalur count | pembanding classifier |

### Interval kepercayaan

- Recall per kelas: Wilson interval.
- Macro F1/recall: cluster bootstrap bila `group_id` tersedia.
- L3 sangat kecil; CI akan lebar. Itu bukan bug.

### Contoh membaca `test_metrics.json`

```json
{
  "macro_f1": 0.61,
  "recall_ci95_wilson": {"2": [0.55, 0.82], "3": [0.20, 0.70]},
  "confusion_matrix": [[...], ...],
  "counting": {
    "count_mae": 9.4,
    "count_bias": -2.1,
    "by_true_grade": {
      "3": {"n": 8, "count_mae": 18.2, "count_bias": -15.0}
    },
    "grade_from_count": {"accuracy": 0.58, "macro_f1": 0.49}
  }
}
```

Interpretasi contoh:

- `count_bias` L3 = -15 → model **undercount** Level 3.
- `grade_from_count` lebih rendah dari classifier → count belum layak jadi
  jalur utama.
- CI L3 lebar → jangan klaim kemenangan dari satu citra.

---

## 9. Cara menafsirkan hasil

| Pola | Interpretasi | Tindakan |
|---|---|---|
| Macro F1 naik, L3 recall naik, `count_bias` L3 kecil | Count head membantu | Laporkan sebagai bukti pendukung |
| L3 recall stagnan, `count_bias` L3 negatif besar | Counter undercount | E5b (65-bin/LDS) |
| L3 recall stagnan, count akurat | Bottleneck di classifier/representasi | E4 balanced / ordinal loss |
| `grade_from_count` jauh lebih baik | Count layak jadi jalur prediksi | Fusion harus pre-registered |
| L2 turun, L3 naik | Trade-off | Laporkan apa adanya |
| Semua CI melewati nol | Tidak konklusif | Jangan klaim kemenangan |

### Aturan keputusan

- Metrik utama: **Macro F1**.
- Metrik pendukung: recall L2/L3, `count_mae`, `count_bias`.
- Perbedaan 1–2 poin dengan CI lebar bukan bukti.
- Jangan memilih run berdasarkan test.

---

## 10. Perbandingan yang sah

| Perbandingan | Menjawab | Syarat |
|---|---|---|
| E5a-50ep vs E2-50ep | Efek count head pada budget 50ep | Split, seed, augmentasi, budget sama |
| E5a-100ep vs E2-100ep | Efek count head pada 100ep | E2 harus dijalankan 100ep |
| E5a-100ep vs E5a-50ep | Efek budget/epoch | Bukan efek count head |
| E5a vs Prokhorov | Referensi historis | Tidak setara; split/data/protokol beda |

Jangan membandingkan E5a-100ep dengan E2-50ep untuk klaim count head.

---

## 11. Verifikasi artefak

```bash
python scripts/verify_run_artifacts.py \
  --run-dir <work_root>/training_run \
  --expected-epochs 100 \
  --backup-dir <backup>/training_run
```

Yang harus benar:

- `config.count_head == true`
- `epochs_completed == 100`
- `test_metrics == null` sebelum Step 48
- `checkpoint_selection == final_epoch_no_validation`
- `best_model.pt` dan `epoch_metrics.csv` ada
- hash sama dengan backup

---

## 12. Troubleshooting

| Gejala | Penyebab | Solusi |
|---|---|---|
| `count_head: false` | Flag tidak aktif | Jalankan Step 49/50, cek run ID |
| `epochs_completed` bukan 100 | Phase bukan 40+60 / early stop | Cek argumen |
| `test_metrics` tidak null | Test sudah dibuka | Pakai run baru |
| `count_mae` kosong | `nnew_count` tidak ada | Patch manifest |
| `grade_from_count` tidak ada | `pred_count_grade` kosong | Cek checkpoint count head |
| CI L3 sangat lebar | n L3 kecil | Laporkan, jangan klaim berlebihan |

---

## 13. Checklist E5a

- [ ] Label NNEW + `nnew_count` siap.
- [ ] Split 60/40, tanpa val.
- [ ] Near-duplicate dilewati dan dicatat.
- [ ] Controlled augmentation PASS.
- [ ] Gate Step 46 PASS.
- [ ] E2 control tersedia (untuk klaim efek count head).
- [ ] E5a `count_head=true`.
- [ ] Budget/epoch sesuai varian (50ep atau 100ep).
- [ ] `test_metrics=null` sebelum Step 48.
- [ ] Step 48 dijalankan sekali.
- [ ] Laporan memuat Macro F1, recall L2/L3, CI, count MAE/bias.
- [ ] Batasan near-duplicate dan L3 kecil disebut.

---

## 14. Ringkasan satu paragraf

E5a menambahkan regresi jumlah lesi ke model hibrida AMFM untuk menguji apakah
supervisi counting memperbaiki grading, terutama L2/L3. Variannya adalah E5a
50 epoch (fixed-update), E5a 100 epoch (fixed-epoch), dan E5a fresh Step 50
(satu folder). Test dibuka sekali setelah checkpoint dikunci; metrik utamanya
Macro F1, dengan recall L2/L3, confusion matrix, count MAE/bias, dan CI sebagai
pendukung. Klaim hanya sah bila dibandingkan dengan E2 pada budget yang sama,
dan hasil L3 harus dibaca dengan hati-hati karena sampelnya sangat kecil.
