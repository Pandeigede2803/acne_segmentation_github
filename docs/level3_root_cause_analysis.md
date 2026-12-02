# Analisis Akar Masalah Level 3 (Recall 0/8)

Tanggal: 2 Desember 2026
Status: analisis read-only. Tidak ada label, mask, split, atau hasil training yang diubah.
Cakupan bukti: dataset lokal `datasetacne04/`, manifest run `fresh_amfm_60_40_no_val_50e_01`, hasil test run tersebut.

---

## 1. Ringkasan eksekutif

Model tidak pernah memprediksi Level 3 karena **data Level 3 yang benar-benar dipakai untuk training hanya 11 foto unik**, bukan karena validation, loss, atau arsitektur.

Penyebab utamanya:

1. Folder dataset berisi **1.457 foto**, semuanya punya anotasi VOC XML.
2. Manifest pipeline hanya memuat **1.160 foto**, karena dibangun dari `Acne04-v2_annotations.json` yang hanya mencakup **1.204 gambar**.
3. Akibatnya **297 foto beranotasi tidak pernah masuk pipeline**. Distribusinya tidak merata: **115 di antaranya Level 3**.
4. Level 3 di manifest hanya **19 foto** (11 train + 8 test). Dari 11 foto train, dibuat 66 baris augmentasi (6 variasi per foto), sehingga 77 baris Level 3 sebenarnya berasal dari 11 pemandangan yang sama.
5. Pada run lama, `--class-weighting none`, tanpa validation, dan checkpoint = epoch terakhir. Model tidak punya sinyal cukup untuk membentuk decision region Level 3, sehingga semua kasus berat jatuh ke Level 2.

Kesimpulan: **menambah validation hanya memilih checkpoint; ia tidak bisa memunculkan kelas yang tidak pernah dipelajari.** Perbaikan yang benar adalah memperbaiki data yang masuk, bukan menambah trik model.

---

## 2. Fakta yang diverifikasi

### 2.1 Jumlah foto per kelas

Sumber: `datasetacne04/Classification/JPEGImages` (prefix nama file).

| Kelas (prefix) | Jumlah di folder | Ada di manifest (label apa pun) | Tidak pernah masuk manifest | Punya XML | Unik setelah dedup persis |
|---|---:|---:|---:|---:|---:|
| levle0 | 497 | 456 | 41 | 41 | 41 |
| levle1 | 637 | 556 | 81 | 81 | 81 |
| levle2 | 186 | 126 | 60 | 60 | 60 |
| levle3 | 137 | 22 | **115** | 115 | **114** |
| **Total** | **1.457** | **1.160** | **297** | **297** | **296** |

Catatan:
- "Tidak pernah masuk manifest" = nama file ada di folder tetapi tidak ada di `split_60_40_no_val/split_manifest.csv` (label apa pun).
- Semua 297 file tersebut **memiliki XML anotasi** di `datasetacne04/Detection/VOC2007/Annotations`.
- Satu pasangan duplikat persis ditemukan di antara 115 Level 3 yang hilang; tidak ada duplikat persis dengan 19 Level 3 yang sudah dipakai.

### 2.2 Distribusi label di manifest

`split_60_40_no_val/split_manifest.csv` berisi 1.160 baris:

| label_index | Jumlah |
|---|---:|
| 0 | 473 |
| 1 | 552 |
| 2 | 116 |
| 3 | 19 |
| Total | 1.160 |

### 2.3 Label file vs label manifest

Ada **33 baris** yang prefix nama filenya tidak sama dengan `label_index` di manifest:

| Prefix file | label_index di manifest | Jumlah |
|---|---|---:|
| levle1 | 0 | 17 |
| levle2 | 1 | 13 |
| levle3 | 2 | 3 |

Artinya nama file **tidak boleh** dijadikan ground truth label; gunakan kolom `label_index`. Ketidaksesuaian ini perlu adjudikasi sebelum dataset dibangun ulang, tetapi bukan penyebab utama hilangnya Level 3.

### 2.4 Anotasi Level 3 yang hilang

Untuk 115 file Level 3 yang tidak masuk manifest:

- Semua punya XML dan semua kotak anotasi valid (tidak ada koordinat rusak).
- Jumlah objek per foto: **min 26, median 58, maks 65**.
- Tidak ada foto tanpa anotasi.
- Contoh visual: `output/fresh_amfm_60_40_no_val_50e_01/level3_audit/level3_missing_xml_samples.png`.

Sebagian foto mengandung watermark, tulisan, atau kolase cermin; kualitas tetap perlu ditelaah manual sebelum dipakai.

---

## 3. Di mana data hilang di pipeline

Urutan sumber data:

1. File gambar: `datasetacne04/Classification/JPEGImages` → **1.457 foto**.
2. Anotasi VOC: `datasetacne04/Detection/VOC2007/Annotations` → **1.457 XML**.
3. Anotasi JSON: `Acne04-v2_annotations.json` → **1.204 gambar** saja.
4. `refine_masks_color_v2.py` memanggil `load_json_circle_annotations(args.annotations)`, yaitu **hanya format JSON**.
5. Karena itu hanya 1.204 gambar yang diproses; setelah dedup/karantina menjadi 1.160 baris manifest.
6. Foto yang tidak ada di JSON tidak pernah dibuatkan mask, tidak masuk split, dan tidak pernah dilihat model.

Penting: pembatasan ke 1.204 nama JSON adalah **keputusan protokol resmi v2** (lihat `docs/ACNE04V2_DATASET_VALIDATION.md`), bukan bug pipeline. Namun konsekuensinya tetap: Level 3 resmi v2 hanya 22 gambar, dan 115 gambar Level 3 dari ACNE04 original yang punya XML tidak dipakai. Memakai XML berarti mengubah definisi dataset dari "ACNE04-v2 resmi" menjadi "ACNE04 original + anotasi XML", sehingga harus dilaporkan sebagai protokol baru, bukan sebagai hasil v2 resmi.

Catatan teknis:
- `scripts/refine_masks_color.py` sudah punya `load_voc_xml_annotations()` dan `load_annotations()` yang mendukung direktori XML.
- `scripts/refine_masks_color_v2.py` belum memakai loader tersebut; ia masih hardcode ke JSON.
- Jadi penambahan data tidak memerlukan anotasi baru: cukup mengarahkan pipeline ke XML dan membuat mask untuk 297 foto yang tertinggal.

---

## 4. Mengapa model tidak pernah memilih Level 3

### 4.1 Ukuran sampel efektif, bukan jumlah baris

- Train Level 3 di manifest: **11 foto unik**.
- Setelah augmentasi terkontrol: **77 baris** (11 asli + 66 sintetis), yaitu **6 variasi per foto**.
- Variasi hanya rotasi ±15°, flip horizontal, brightness/contrast ±15%. Background, subjek, dan pola lesi tetap sama.
- Ukuran sampel efektif untuk keragaman Level 3 tetap **11**, sementara Level 0/1/2 punya 284/331/70 foto unik.

### 4.2 Prior kelas dan decision boundary

- Proporsi Level 3 di train asli: 11/696 ≈ **1,6%**.
- Pada run lama, `--class-weighting none`, sehingga tidak ada kompensasi untuk kelas minoritas.
- Untuk kasus yang ambigu antara Level 2 dan Level 3, memprediksi Level 2 memberi expected loss lebih kecil. Decision region Level 3 menyusut hingga nol.
- Count head tidak dipakai untuk menentukan kelas akhir, dan prediksinya juga buruk pada Level 3 (lihat 4.4).

### 4.3 Tidak ada validation pada run lama

- Run lama memakai `--no-validation`; `best_model.pt` = epoch terakhir.
- Tidak ada mekanisme memilih epoch yang kebetulan lebih baik untuk Level 3.
- Tetapi validation **tidak menciptakan sinyal kelas** yang tidak ada di data. Ini alasan validation bukan solusi akar masalah.

### 4.4 Bukti dari hasil test run lama

Confusion matrix test (464 gambar):

| Sebenarnya \ Prediksi | Level 0 | Level 1 | Level 2 | Level 3 |
|---|---:|---:|---:|---:|
| Level 0 | 146 | 43 | 0 | 0 |
| Level 1 | 31 | 172 | 18 | 0 |
| Level 2 | 0 | 18 | 28 | 0 |
| Level 3 | 0 | 1 | 7 | **0** |

- **Tidak ada satu pun gambar yang diprediksi Level 3** (kolom Level 3 seluruhnya 0).
- Recall Level 3 = **0/8**; 7 diprediksi Level 2, 1 diprediksi Level 1.
- Count MAE test terhadap `n_circles`: 14,98 lesi secara keseluruhan; **Level 3 sekitar 102 lesi**.
- Contoh salah klasifikasi Level 3: `levle3_77`, `levle3_133`, `levle3_94`, `levle3_89` (semua → Level 2), `levle3_102` (→ Level 1).

### 4.5 Perbedaan distribusi train vs test Level 3

| Statistik (foto asli) | Train Level 3 | Test Level 3 |
|---|---:|---:|
| Jumlah foto | 11 | 8 |
| `n_circles` min/median/maks | 17 / 69 / 150 | 30 / 96 / 434 |
| Median area refined mask | 5.935 px | 10.548 px |

Test Level 3 sedikit lebih berat dan lebih besar area lesinya. Dengan 8 sampel, ini bukan bukti statistik, tetapi menambah kesulitan generalisasi.

---

## 5. Hal yang bukan penyebab (atau belum terbukti)

1. **Background terlalu dominan** — tidak terbukti sebagai penyebab utama Level 3.
   - Crop berbasis lesi diuji: 8/8 foto test Level 3 dan 9/11 foto train Level 3 tetap memakai frame penuh karena lesinya menyebar. Crop tidak mengubah framing Level 3.
2. **Face-box crop** — tidak reliabel.
   - Haar mendeteksi telinga pada `levle3_101.jpg`; crop `levle1_101.jpg` bukan wajah. Pendekatan ini dibatalkan.
3. **Validation** — hanya memilih checkpoint/early stopping; tidak menambah keragaman Level 3.
4. **Label noise** — belum terbukti sebagai penyebab utama.
   - Audit menemukan `levle3_111` dan `levle3_114` dengan mask relatif jarang, serta `levle3_62` berlabel 3 tetapi hanya 17 lingkaran. Ini perlu telaah manual, tetapi tidak cukup menjelaskan 0/8.
5. **Segmentasi buruk** — belum diuji sebagai penyebab langsung. Dice train ~0,53–0,54; hubungan antara kualitas mask dan recall Level 3 belum dianalisis.

---

## 6. Dampak pada klaim ilmiah

- Test Level 3 hanya **8 gambar**. Recall 0/8 memiliki 95% CI Wilson sekitar **0–32%**.
- Artinya, hasil ini tidak bisa dipakai untuk mengklaim "model tidak mampu mendeteksi jerawat berat" secara umum. Yang bisa diklaim: pada 8 gambar test Level 3 di split ini, model tidak memprediksi satu pun sebagai Level 3.
- Mengubah konfigurasi berulang kali berdasarkan 8 gambar test akan membuat hasil tidak stabil dan bias.
- Karena itu, menambah data Level 3 sekaligus memperbesar test Level 3 lebih bernilai daripada menyetel model pada test yang sekarang.

---

## 7. Opsi perbaikan

### Opsi A — Tambah 297 foto yang hilang ke train, test lama dibekukan

- Semua foto baru masuk `split=train`; 464 test lama tidak berubah.
- Kelebihan: hasil lama masih bisa dibandingkan; cepat.
- Kekurangan: test Level 3 tetap 8 foto, sehingga peningkatan recall sulit dibuktikan secara statistik.
- Level 3 train naik dari 11 menjadi sekitar 125 foto unik (sebelum validation).

### Opsi B — Bangun dataset v3 dari seluruh 1.457 foto dengan split baru

- Pakai XML untuk semua gambar, dedup, adjudikasi 33 konflik prefix/label, lalu split group-aware dan stratified.
- Level 3 test menjadi sekitar 50 foto; recall bisa diukur dengan CI yang lebih berguna.
- Semua hasil run lama menjadi **historical reference** dan model harus dilatih ulang.
- Kelebihan: memperbaiki data training dan kualitas evaluasi sekaligus.
- Kekurangan: komputasi lebih besar (mask 1.457 gambar, training ulang), dan tidak ada patient ID sehingga split tetap level-gambar, bukan level-subjek.

### Opsi C — Dokumentasi saja

- Tidak membangun ulang data.
- Hasil yang ada dilaporkan dengan batasan: Level 3 hanya 11 foto train unik dan 8 foto test.

**Rekomendasi:** Opsi B untuk laporan/tesis; Opsi A untuk uji cepat apakah penambahan data langsung menaikkan recall Level 3.

---

## 8. Checklist sebelum training ulang

Wajib:

1. Buat mask untuk 297 foto yang hilang dari XML; gunakan geometri letterbox 512 yang sama.
2. Verifikasi setiap XML: jumlah objek > 0, koordinat valid, ukuran gambar cocok.
3. Dedup persis di seluruh dataset, lalu periksa duplikat/near-duplicate lintas split.
4. Adjudikasi 33 baris dengan prefix ≠ `label_index`.
5. Tetapkan split sebelum melihat hasil model; test tidak boleh dipakai untuk memilih konfigurasi.
6. Telaah visual sampel mask baru (overlay) sebelum training.
7. Putuskan target count: `nnew_count` tidak tersedia; `n_circles` tidak selalu sejalan dengan label (contoh: label 0 dengan 11 lingkaran).

Disarankan:

- Simpan provenance: hash manifest, jumlah per kelas per split, sumber anotasi (JSON vs XML).
- Laporkan recall Level 3 beserta CI dan n test.
- Jika memakai validation, laporkan juga jumlah Level 3 di validation (akan kecil).

---

## 9. Artefak dan script terkait

| Artefak | Lokasi |
|---|---|
| Audit Level 3 + overlay | `output/fresh_amfm_60_40_no_val_50e_01/level3_audit/audit_level3.md` |
| Contoh 12 foto Level 3 yang hilang | `output/fresh_amfm_60_40_no_val_50e_01/level3_audit/level3_missing_xml_samples.png` |
| Overlay 11 train + 8 test Level 3 | `output/fresh_amfm_60_40_no_val_50e_01/level3_audit/level3_{train,test}_originals.png` |
| Script crop lesi (bukan solusi utama) | `scripts/build_lesion_crop_manifest.py` |
| Notebook eksperimen validation + balanced | `acne_colab_level3_val_100e.ipynb` |
| Loader XML yang sudah ada | `scripts/refine_masks_color.py` (`load_voc_xml_annotations`) |
| Pipeline mask yang masih JSON-only | `scripts/refine_masks_color_v2.py` |

---

## 10. Kesimpulan

Akar masalahnya adalah **data Level 3 yang tidak masuk pipeline**: 115 dari 137 foto Level 3 tidak pernah dipakai, sehingga model hanya belajar dari 11 foto unik. Validation, class weighting, atau crop tidak dapat menggantikan keragaman data yang hilang.

Langkah pertama yang benar adalah **memasukkan foto-foto yang sudah beranotasi ke dataset**, memverifikasi kualitasnya, lalu melatih ulang dengan protokol yang test-nya terkunci dan cukup besar untuk mengukur recall Level 3.
