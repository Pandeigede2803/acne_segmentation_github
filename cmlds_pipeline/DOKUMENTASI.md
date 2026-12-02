# Dokumentasi Singkat: Model CM-LDS

Status per 2 Desember 2026. **Belum ada hasil training pada model ini**; semua yang bersifat klaim adalah hipotesis yang diuji lewat ablation.

## 1. Latar dan tujuan
Run sebelumnya (hybrid ResNet-50 + AMFM + MA-LDS) mencapai akurasi test ±72–75% dengan Level 3 gagal (recall 0/8 pada satu run, 12/22 pada run lain dengan Level 1 runtuh). Audit menunjukkan akar masalahnya ada di **definisi target**, bukan hanya di arsitektur.

Tujuan tetap: **klasifikasi keparahan jerawat (Hayashi, 4 kelas)** pada ACNE04-v2 (1.204 citra). Segmentasi dan penghitungan lesi menjadi tugas pendukung.

## 2. Temuan data yang mendasari desain baru
| Temuan | Dampak |
|---|---|
| Label resmi (NNEW) adalah fungsi **pasti** dari jumlah lesi (≤5, ≤20, ≤50, >50): konsisten 1.204/1.204 | Jumlah lesi adalah target yang tepat |
| `n_circles` (lingkaran v2) hanya ±30% akurat memetakan ke label; median selisih dengan count NNEW 13 | Run lama memakai target count yang salah |
| Count Level 3 di NNEW diundi acak 51–65 dan berbeda tiap file fold | Level 3 hanya diketahui ">50" (**tersensor**) |
| 34 citra: prefix nama file ≠ label NNEW | Label yang dipakai = NNEW (L0 487, L1 576, L2 122, L3 19) |
| 36 grup duplikat/near-duplicate terpisah di fold uji resmi; 8 pasang identik berlabel beda | Duplikat dipaksa satu fold; 29 citra ditandai `dup_label_conflict` |
| Level 3 hanya 19 citra (4, 4, 2, 2, 7 per fold) | Evaluasi harus pooled out-of-fold |

## 3. Yang dikerjakan

### 3.1 Preprocessing (lokal)
`scripts/run_preprocessing.py`: foto asli → letterbox 512 (warna asli, **tanpa enhancement**) → refined mask (Lab + HSV ∩ lingkaran) → paket data. Hasilnya identik byte-per-byte dengan run lama (1.204/1.204 untuk citra, mask, dan circle mask).

Paket (`data/cmlds_package.zip`, 116 MB) berisi citra, mask, dan `manifest.csv` dengan: label NNEW, `nnew_count`, `count_censored`, `fold` (fold uji resmi NNEW, duplikat satu fold), `group_id`, lingkaran dalam koordinat letterbox (`circles_json`), dan fitur morfologi GT (area, jumlah komponen, sebaran).

### 3.2 Model (`scripts/train_cmlds.py`, skrip baru)
- ResNet-50 + Spatial Attention + dilated decoder (blok diimpor dari skrip lama, tidak diubah).
- **Count head:** memprediksi `log(1 + jumlah lesi)`, dan nilainya **masuk ke classifier**.
- **AMFM:** gating antara fitur global dan fitur morfologi dari **mask prediksi** (area, pusat, sebaran).
- Saat inferensi hanya citra yang masuk model; count NNEW hanya target training.

### 3.3 Target label: CM-LDS (kontribusi utama)
Distribusi label dibentuk dari jumlah lesi NNEW (port Prokhorov & Kalinin, ISBI 2024: Gaussian 65 bin, bobot smoothing bergantung posisi count terhadap batas kelas), lalu diproyeksikan ke 4 kelas Hayashi.

| Mode | Isi | Peran |
|---|---|---|
| `onehot` | label one-hot | baseline |
| `lds_count` | LDS berbasis count | A3, pembanding Prokhorov |
| `cm_lds` | A3 + sigma dimodulasi morfologi GT | **A4, usulan**: ketidakpastian label dekat batas kelas mempertimbangkan beban morfologi lesi |

Level 3 (tersensor): target kelas memakai count tetap 58; loss count berupa **hinge** (prediksi ≥ 51), bukan regresi ke nilai acak.

### 3.4 Loss
`seg (BCE + Dice) + cls (KL ke target CM-LDS, berbobot kelas) + count (smooth-L1 / hinge L3) + morfologi (MSE)`; loss ordinal EMD opsional.

### 3.5 Augmentasi dan training
- **Hanya online**: flip, rotasi ±15°, skala 0,9–1,15, geser ±5%, brightness/contrast/saturasi. Citra, mask, dan lingkaran ditransformasi bersama; count regresi dikalikan fraksi lingkaran yang masih terlihat (≥ 90%). Tidak ada augmentasi offline (penyebab Level 3 sebelumnya hanya 11 foto unik berulang).
- SGD momentum 0,9; fase 1 (encoder beku) 30 epoch LR 1e-3, fase 2 70 epoch LR 1e-4; resume per epoch; AMP opsional.

### 3.6 Protokol evaluasi
5 fold uji resmi NNEW; prediksi out-of-fold dikumpulkan (pooled). Tuning hanya di split dalam fold 0 (`--val-fraction`); test fold dibuka sekali (`--eval-test`). Metrik: akurasi, macro-F1, κ, QWK, akurasi ±1, MAE ordinal, recall per kelas, Dice, IoU, Count MAE (L0–L2), laju prediksi Level 3 di bawah 51. Pooled evaluation dengan bootstrap CI dilakukan di Colab.

## 4. Rencana ablation
| Kode | Konfigurasi | Pertanyaan |
|---|---|---|
| A0 | klasifikasi saja | dasar |
| A1 | + segmentasi | nilai multi-task |
| A2 | + count → classifier | nilai count |
| A3 | + LDS count (Prokhorov) | pembanding |
| **A4** | **+ CM-LDS** | **novelty utama (A4 vs A3)** |
| A5 | + AMFM | nilai gating |

Keputusan: A4 > A3 di luar CI → klaim CM-LDS dipertahankan; A4 ≈ A3 → klaim diturunkan menjadi analisis kontribusi dan batas.

## 5. Pembanding (2021 ke atas)
Prokhorov & Kalinin (ISBI 2024), Alzahrani dkk. (*Computers* 2022), Gazeau dkk. (MICCAI 2024), Lin dkk. KIEGLFN (2022), Chen dkk. FF-PLL (*Bioengineering* 2025), XD-LDL (ACM TOCH 2026). Detail dan URL: `docs/ringkasan-jurnal-pembanding-utama.md` (isi beberapa sel matriks perlu diverifikasi dari makalah aslinya).

## 6. Belum dikerjakan / diketahui lemah
- Belum ada training; semua hasil masih nol.
- Density head belum diimplementasikan (prioritas diturunkan).
- Hiperparameter CM-LDS (`sigma`, `lam`, batas sigma) masih tebakan awal; perlu tuning di split dalam fold 0.
- Notebook Colab dan skrip evaluasi pooled belum dibuat.
- Pasangan near-duplicate (ambang dHash ≤ 2) belum ditinjau manual.
- Mask adalah pseudo-mask (weak supervision); 589 citra punya ≥ 1 anotasi yang jatuh ke mask lingkaran.
- Level 3 (19 citra) membuat estimasi recall Level 3 tetap sangat lebar CI-nya walau pooled.

## 6b. Temuan tambahan (dari galeri visual)
Padding letterbox berisi pantulan citra dan berkorelasi dengan kelas (Level 3: rata-rata 21,5% padding, 8/19 citra > 25%;
Level 0: 4,7% > 25%). Ini risiko shortcut yang belum ditangani; lihat README untuk opsi.

## 7. Peta file
| Kebutuhan | Lokasi |
|---|---|
| Protokol terkunci | `configs/protocol.json` |
| Preprocessing satu perintah | `scripts/run_preprocessing.py` |
| Rakit paket / audit | `scripts/build_package.py`, `data/reports/` |
| Training (log berikon) | `scripts/train_cmlds.py` |
| Evaluasi pooled, chart, confusion matrix, galeri salah tebak | `scripts/evaluate_pooled.py`, `scripts/make_visuals.py` |
| Notebook Colab | `notebooks/cmlds_colab.ipynb` |
| Tes unit | `tests/` |
| Hasil preprocessing | `data/reports/preprocessing_run.json` |
| Rencana dan alasan desain | `docs/rencana_perbaikan_novelty.md`, `docs/metode_training_usulan.md` |
