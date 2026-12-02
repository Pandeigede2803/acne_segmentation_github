# cmlds_pipeline: proses baru (CM-LDS)

Folder ini berisi **semua proses baru** (preprocessing, augmentasi, training) untuk metode
*Count-and-Morphology-Aware LDS*. Run lama (`output/fresh_amfm_60_40_*`, `acne_colab_*.ipynb`)
**tidak diubah** dan tidak dipakai di sini kecuali sebagai sumber artefak (lihat "Sumber yang dipakai ulang").

Rujukan desain: `docs/rencana_perbaikan_novelty.md`, `docs/metode_training_usulan.md`,
`docs/ringkasan-jurnal-pembanding-utama.md`.

## Beda dari proses lama

| Aspek | Lama | Baru (folder ini) |
|---|---|---|
| Target count | `n_circles` (akurasi ke label hanya ~30%) | **`nnew_count`** (konsisten 100% dengan label) |
| Label | manifest campuran | **NNEW** resmi (L0 487, L1 576, L2 122, L3 19) |
| Split | 60/40 satu kali | **5 fold resmi NNEW**, duplikat persis satu fold |
| Augmentasi | offline (6 salinan/foto) + online | **hanya online**, citra+mask+lingkaran ikut ditransformasi |
| Loss label | MA-LDS label-centered | **CM-LDS** (count NNEW + morfologi GT) |
| Preprocessing | campuran | letterbox 512, **tanpa enhancement**, mask dari citra asli |

## Struktur

```
cmlds_pipeline/
├── README.md
├── configs/protocol.json     # protokol terkunci (dataset, fold, preprocessing, augmentasi)
├── scripts/                  # skrip baru: build package, training, evaluasi
├── notebooks/                # notebook Colab (hanya training)
├── tests/                    # tes skrip baru
├── data/                     # (gitignored) paket data lokal
│   ├── package/              #   manifest.csv, citra 512, mask, dataset_card.json, zip
│   └── reports/              #   laporan audit (duplikat, fold, mask fallback)
└── runs/                     # (gitignored) hasil training per fold/seed
```

## Alur kerja

1. **Lokal, sekali jalan:** rakit paket data → `data/package/` → zip → unggah ke Drive.
2. **Colab:** salin zip ke disk Colab, unzip, jalankan training (augmentasi online).
3. **Lokal:** evaluasi pooled out-of-fold, ablation, tabel hasil.

## Sumber yang dipakai ulang (read-only)

- `output/fresh_amfm_60_40_no_val_50e_01/bootstrap_v2/` : citra letterbox 512 tanpa enhancement, refined mask, circle mask.
- `../acne04v2/Acne04-v2_annotations.json` : lingkaran `(cx, cy, r)` 1.204 citra.
- `../acne04v2/klasifikasi/NNEW_*.txt` : label dan count resmi, fold resmi.
- `output/.../exact_duplicates/` : grup duplikat persis.

## Aturan

- Count NNEW **hanya** target training. Saat inferensi hanya prediksi `N̂` yang dipakai.
- Test fold dibuka sekali. Tuning hanya di split dalam (inner) dari trainval fold 0.
- Setiap run mencatat: commit kode, hash manifest, seed, fold.
- Jangan mengubah file di luar folder ini tanpa mencatatnya di sini.

## Status

- [x] Folder dan protokol (draft)
- [x] **`scripts/run_preprocessing.py`**: satu perintah lokal (refine foto asli -> paket -> zip) + verifikasi hash terhadap run lama
- [x] Skrip rakit paket data (`scripts/build_package.py`, tes di `tests/`) dan paket `data/cmlds_package.zip` (116 MB)
- [x] Audit data: lihat `data/reports/audit.md` dan bagian "Temuan audit" di bawah
- [x] Skrip training baru `scripts/train_cmlds.py` (skrip lama tidak diubah; hanya mengimpor blok encoder/decoder dan `lds_targets.py`). Smoke test lulus (CPU, 128 px), tes unit di `tests/test_train_cmlds.py`
- [x] Notebook Colab `notebooks/cmlds_colab.ipynb` + skrip evaluasi pooled `scripts/evaluate_pooled.py` + bundel kode `scripts/make_code_bundle.py` (simulasi end-to-end di mesin lokal dengan epoch kecil lulus)
- [ ] Eksperimen kecil A3 vs A4 pada satu fold

## Temuan audit data (2026-12-02)

- **Count Level 3 tersensor.** Di file NNEW, count Level 3 diundi acak seragam 51–65 dan *berbeda tiap file fold* (114 dari 129 citra L3 di 1.457; 18 dari 19 di v2). Count hanya bermakna "≥ 51". Level 0–2 konsisten penuh. Manifest menandai `count_censored=1` untuk Level 3; loss count Level 3 harus hinge (prediksi ≥ 51), bukan regresi ke nilai acak.
- **Fold resmi bocor.** 36 grup duplikat/near-duplicate punya anggota di fold uji resmi berbeda. Paket memaksa satu grup = satu fold (77 citra berpindah fold dari fold resmi).
- **Label konflik pada duplikat.** 8 pasang citra identik piksel (+ beberapa near-duplicate) berlabel beda; 29 citra ditandai `dup_label_conflict=1`. Laporkan metrik dengan dan tanpa citra ini.
- **Prefix nama file ≠ label NNEW** pada 34 citra; label yang dipakai = NNEW.
- **Fold x Level 3:** 4, 4, 2, 2, 7 citra per fold (dari fold resmi); evaluasi Level 3 harus lewat pooled out-of-fold.
- **Fitur morfologi:** pada mask biner `area == density`; `morph_density` diganti `morph_components` (jumlah komponen terhubung).
- **Verifikasi geometri:** lingkaran yang dibuat ulang dengan aturan letterbox lama identik (IoU 1,000) dengan `circle_masks` lama.
- **Fallback mask:** 589 citra punya ≥ 1 anotasi yang jatuh ke mask lingkaran (rata-rata rasio 0,067).

## Preprocessing lokal (satu perintah)

Pembagian kerja: **preprocessing = lokal; training, testing, dan evaluasi = Colab.**

```bash
cd "/Users/macbookprom1/Kuliah s2/dataset-acne/acne_segmentation_github"
../.venv/bin/python cmlds_pipeline/scripts/run_preprocessing.py                       # dry-run (rencana)
../.venv/bin/python cmlds_pipeline/scripts/run_preprocessing.py --execute --overwrite # jalankan (~4-5 menit)
```
Hasil: `data/preprocess_v2/` (letterbox 512 + mask), `data/package/`, `data/cmlds_package.zip` (unggah ke Drive),
`data/reports/preprocessing_run.json` (perintah, durasi, hash zip, perbandingan file dengan run lama).
`--overwrite` hanya menghapus di dalam `cmlds_pipeline/data/`.

## Cara membangun ulang paket (hanya tahap 2)

```bash
# dry-run (laporan saja)
../.venv/bin/python cmlds_pipeline/scripts/build_package.py
# tulis paket + zip (folder package/ harus kosong)
../.venv/bin/python cmlds_pipeline/scripts/build_package.py --execute --zip
```

## Training (`scripts/train_cmlds.py`)

Satu run = satu fold uji + satu seed. Test fold hanya dibuka bila ada `--eval-test`.

| Varian ablation | Perintah (tambahan di atas argumen dasar) |
|---|---|
| A0 klasifikasi saja | `--label-target onehot --fusion none --no-count-to-cls --seg-weight 0 --morph-weight 0 --count-weight 0` |
| A1 seg + cls | `--label-target onehot --fusion none --no-count-to-cls --count-weight 0` |
| A2 + count head, count -> classifier | `--label-target onehot --fusion none` |
| A3 LDS count (Prokhorov) | `--label-target lds_count --fusion none` |
| A4 CM-LDS (usulan) | `--label-target cm_lds --fusion none` |
| A5 + AMFM | `--label-target cm_lds --fusion amfm` |

Contoh dasar:

```bash
python cmlds_pipeline/scripts/train_cmlds.py --package <folder package> --fold 0 --seed 42 \
    --output-dir <runs>/a4_f0_s42 --pretrained --amp --label-target cm_lds --eval-test
```

Catatan desain:
- **Level 3 tersensor:** target kelas memakai count tetap 58; loss count = hinge (prediksi >= 51).
- **Augmentasi online** menggeser citra, mask, dan lingkaran bersamaan; count regresi dikalikan fraksi lingkaran yang masih terlihat (minimal 90%).
- **Tuning** hanya dengan `--val-fraction 0.15 --select val_macro_f1` (split dalam, tanpa `--eval-test`). Run final: `--val-fraction 0` dan checkpoint terakhir.
- **Keluaran** per run: `config.json` (commit, hash manifest), `history.json`, `final_model.pt`, `last_checkpoint.pt` (untuk `--resume`), `metrics.json`, `test_predictions.csv`.
- Density head belum diimplementasikan (prioritas diturunkan; spatial aux dari lingkaran bisa menyusul).

## Colab: berkas yang diunggah dan alurnya

Unggah ke `MyDrive/cmlds/`: `data/cmlds_package.zip` (hash dicek notebook) dan `data/cmlds_code.zip`
(bangun ulang tiap kali kode berubah: `../.venv/bin/python cmlds_pipeline/scripts/make_code_bundle.py`).
Buka `notebooks/cmlds_colab.ipynb`: sel 1 konfigurasi, 2 setup, 3 smoke test, 4 tuning fold 0 (tanpa test),
5 training final (butuh `ALLOW_TRAINING` dan `ALLOW_FINAL_TEST`), 6 evaluasi pooled, 7 kurva.
Run yang sudah punya `metrics.json` dilewati, jadi sel 5 aman diulang setelah runtime terputus.

**Peringatan desain (hasil simulasi):** dengan `--lam 0.5` target A4 hanya berbeda rata-rata 0,023 (L1) dari A3
pada 1.204 citra (maks 0,128). Ablation A4 vs A3 dengan nilai ini kemungkinan tidak menunjukkan beda;
tuning `LAM`/`SIGMA` (sel 4) harus dilakukan sebelum final.

## Log, chart, confusion matrix, galeri salah tebak

- **Log berikon** di `train_cmlds.py`: header run, progres per epoch (fase beku/penuh, bar, ETA, loss per komponen),
  ringkasan test per kelas (✅/⚠️/❌ + hit/support), confusion matrix teks, jumlah salah tebak.
- **`scripts/make_visuals.py`** (dipanggil notebook sel 7–9) menulis PNG ke `runs/<eksperimen>/visuals/`:
  `training_curves_*`, `test_metrics_*`, `count_*`, `confusion_*` (pooled) dan `confusion_by_fold_*`,
  `errors_*_pN` (citra salah tebak, terparah dulu; hijau = mask GT, merah = mask prediksi), `level3_*`
  (SEMUA citra Level 3 benar/salah), `compare_variants.png`, dan `misclassified_*.csv`.
- Training menyimpan `test_pred_masks.npz` (mask prediksi per citra test) agar galeri bisa menampilkan mask merah.

## Temuan: padding letterbox berkorelasi dengan kelas (belum ditangani)

Letterbox 512 mengisi sisi kosong dengan **pantulan citra** (`BORDER_REFLECT_101`, dari skrip preprocessing lama),
sehingga muncul "bayangan cermin" tanpa anotasi (terlihat jelas di `levle3_111`, `levle3_94`).
- 111/1204 citra punya padding > 10%; pada praktiknya itu citra landscape (102 landscape vs 1.101 portrait).
- Padding rata-rata: L0 11,1% · L1 12,2% · L2 14,0% · **L3 21,5%**. Citra dengan padding > 25%: **8/19 (42%) di Level 3**
  vs 23/487 (4,7%) di Level 0.
- Risiko: model dapat memakai orientasi/padding sebagai jalan pintas (shortcut) untuk Level 3, bukan lesi.
  Pantulan juga menggandakan lesi tanpa anotasi.
- Keputusan yang masih terbuka (mengubah preprocessing berarti paket baru, tidak lagi identik dengan run lama):
  (a) isi padding konstan (hitam/rata-rata) dan abaikan area itu pada loss, (b) augmentasi acak yang melepas hubungan
  orientasi-kelas, (c) laporkan hasil terpisah untuk citra landscape vs portrait.

## Paket v2pad: uji efek padding (opsi a)

`../.venv/bin/python cmlds_pipeline/scripts/run_preprocessing.py --stage package --padding constant --execute --overwrite`
membuat `data/package_v2pad/` + `data/cmlds_package_v2pad.zip` (108 MB):
- padding letterbox diisi warna konstan (RGB 124,116,104 = rata-rata ImageNet), BUKAN pantulan; isi area konten
  dibuat ulang dengan resize yang sama (selisih piksel rata-rata 1,75 dari 255, efek kompresi JPEG di tepi);
- manifest menambah kolom `pad_x0, pad_y0, pad_w, pad_h` (kotak konten pada kanvas 512);
- **fold, grup, label, lingkaran identik** dengan paket v1 (diverifikasi). Hash near-duplicate sengaja tetap dari citra
  bootstrap: dari citra berpadding konstan, citra se-orientasi tampak mirip dan menghasilkan near-duplicate palsu
  (49 -> 102 pasangan, 77 -> 138 citra pindah fold), sehingga fold berbeda dari v1.
- Di training: `--use-valid-mask` membuat loss segmentasi, Dice, dan fitur morfologi mengabaikan padding dan sudut rotasi
  (rotasi juga diisi warna konstan). Tanpa opsi ini perilaku training tidak berubah (diverifikasi).
- Notebook: set `PACKAGE_VARIANT = "constant"` (otomatis memakai zip v2pad, `--use-valid-mask`, dan `EXPERIMENT` ber-akhiran `_pad`).

Catatan: padding konstan masih mengungkap rasio aspek foto. Hasil v2pad yang membaik di Level 3 berarti jalan pintas
padding berpengaruh; hasil yang sama berarti pengaruhnya kecil (atau masih ada petunjuk lewat rasio aspek).

## Ketahanan Colab (hasil audit)

Diperbaiki dan diuji (tes di `tests/test_train_cmlds.py`, simulasi notebook penuh dari zip untuk kedua paket):
- **Resume tepat di batas fase 1/2** sebelumnya crash (optimizer fase 1 dimuat ke optimizer fase 2); kini aman.
- **Checkpoint ditulis atomik** (file sementara lalu rename) dan tiap `--checkpoint-every` epoch (notebook: 5), agar runtime
  yang putus saat menulis ke Drive tidak merusak checkpoint dan penulisan ±250 MB tidak dilakukan tiap epoch.
- **Penjaga konfigurasi:** resume ditolak bila hiperparameter berbeda dari checkpoint; notebook menolak run final bila
  konfigurasi berbeda dari `experiment_config.json` di folder eksperimen yang sama (ganti `EXPERIMENT`). Folder tuning kini
  memuat `LAM`/`SIGMA` sehingga tidak saling melewati.
- `test_pred_masks.npz` ikut disalin ke Drive (galeri butuh kontur merah); `last_checkpoint.pt`/`final_model.pt` dihapus
  setelah run selesai pada mode checkpoint-di-Drive (hemat ruang).
- **Belum terbukti (hanya bisa di GPU Colab):** jalur `--amp` fp16 sungguhan (hanya proksi autocast CPU yang diuji),
  dan kecepatan per epoch.
