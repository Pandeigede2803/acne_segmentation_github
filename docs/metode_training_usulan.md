# 🧪 Metode Training Usulan: CM-LDS + Shared Density Head

Turunan dari `ringkasan-jurnal-pembanding-utama.md` dan `rencana_perbaikan_novelty.md`.
Goal tetap: **klasifikasi keparahan jerawat (Hayashi, 4 kelas)**. Segmentasi dan counting adalah tugas pendukung.

> Semua klaim di bawah adalah **hipotesis yang diuji lewat ablation**, bukan hasil.

---

## 1. Ide inti (dari celah di ringkasan)

| Dari pembanding | Yang diambil | Yang ditambahkan di sini |
|---|---|---|
| Prokhorov & Kalinin 2024 | Label distribution di-smooth berdasarkan posisi count terhadap batas kelas | Lebar smoothing ikut dimodulasi **morfologi** lesi (CM-LDS) |
| Alzahrani 2022 | Count dari penjumlahan density map | Density head **dalam satu encoder**, tanpa detektor eksternal |
| Gazeau 2024 | Segmentasi lesi sebagai bukti | Segmentasi sebagai supervisi lemah dan sumber morfologi, satu pass |
| KIEGLFN / FF-PLL | Fusi global-lokal | AMFM dipakai sebagai *gating*, bukan klaim utama |

Pembeda yang diuji: **A3 (LDS count) vs A4 (CM-LDS)** dan **A1 vs A2/A5 (density head)**.

---

## 2. Arsitektur

```
Citra 512×512
  └─ ResNet-50 (shared) → Spatial Attention
        ├─ Dilated decoder → [mask lesi, density map]   (2 channel)
        └─ GAP → fitur global g
Dari mask PREDIKSI:  morfologi m = (area, density, spread, cx, cy)
Dari density:        N̂ = Σ density,  c = log(1 + N̂)
AMFM:  α = σ(MLP([g ‖ φ(m) ‖ c]))   →   v = α⊙g + (1−α)⊙φ(m)   (sesuai Pers. 4.1 proposal)
Head klasifikasi: v → logits (4 kelas)
```

Aturan: saat inferensi **tidak boleh** memakai GT mask / GT count.

---

## 3. Target training

### 3.1 Mask
Refined mask (Lab + HSV ∩ lingkaran, fallback lingkaran jika <2%). Laporkan % fallback.

### 3.2 Density map
Untuk tiap lingkaran `(cx, cy, r)`: Gaussian dengan `σ_g = c·r`, dinormalisasi sehingga integral = 1. Peta target = jumlah semua Gaussian; `Σ` = `n_circles`.

### 3.3 CM-LDS (kontribusi utama)
Batas Hayashi pada count: 5 / 20 / 50. Untuk citra dengan count `n`:

1. `d(n, k)` = jarak `n` ke interval kelas `k` (0 jika `n` di dalam interval).
2. Lebar smoothing:
   `σ = clip( σ0 · h(n) · (1 + λ·(m_GT − 0.5)), σ_min, σ_max )`
   - `h(n)` besar saat `n` dekat batas kelas, kecil di tengah interval (ide Prokhorov).
   - `m_GT ∈ [0,1]` = skor morfologi gabungan (area, density, spread) dari **refined GT mask** (z-score → sigmoid). **Target dibuat dari GT mask, bukan mask prediksi.**
   - `λ = 0` ⇒ LDS berbasis count saja (varian A3).
3. `p_k ∝ exp(−d(n,k)² / (2σ²))`, dinormalisasi.
4. **Penanganan label vs count tidak sejalan** (`n_circles` jatuh di kelas lain dari label):
   `target = a·p_count + (1−a)·onehot_smooth(label)`, dengan `a = 1` jika konsisten dan `a < 1` (mis. 0,3–0,5) jika tidak.

Loss klasifikasi: KL(target ‖ softmax(logits)) + EMD/ordinal loss kumulatif (membantu QWK dan kesalahan ±1).

---

## 4. Loss total

```
L = λ_seg·(BCE + Dice)
  + λ_den·L1(density_pred, density_gt)·s          # s = faktor skala peta
  + λ_cnt·L1(log1p(N̂), log1p(n_circles))          # stabil untuk count besar (Level 3)
  + λ_cls·KL(CM-LDS ‖ p)
  + λ_ord·EMD(p, label)
  + λ_morf·MSE(morf_pred, morf_GT)                # konsistensi morfologi (proposal)
```

Jadwal (memakai dua fase proposal, 30 freeze + 90 unfreeze):
- **Epoch 1–10:** `λ_cls` kecil (naik bertahap), supaya mask/density bermakna sebelum dipakai gating.
- Setelah itu `λ_cls` penuh.
- Awal nilai: `λ_seg=1, λ_den=1, λ_cnt=0.5, λ_cls=1, λ_ord=0.5, λ_morf=0.1`; di-tuning di validation.

---

## 5. Imbalance (satu strategi saja)

- Pilih **salah satu**: class-balanced weight (effective number) **atau** sampler. Jangan keduanya (run 25 Okt: Level 1 runtuh).
- Sampler bekerja pada **citra unik**, bukan salinan offline.
- Hentikan duplikasi offline (6 salinan/foto). Ganti augmentasi **online**: flip, rotasi ±15°, skala/crop, brightness/contrast. Augmentasi hanya setelah split, hanya di train.
- Pasca-training: logit adjustment / threshold per kelas **dikalibrasi di validation**.

---

## 5b. Preprocessing & augmentasi (detail)

### Preprocessing (deterministik, sama untuk train/val/test)
| Langkah | Detail | Catatan |
|---|---|---|
| 1. Baca RGB | Koreksi orientasi EXIF | Foto asli besar (mis. 3456×3112) |
| 2. Resize | **Letterbox** ke 512×512 (jaga rasio, padding netral) | Hindari center crop yang bisa memotong lesi tepi; mask dan lingkaran ikut ditransformasi yang sama |
| 3. Normalisasi | Mean/std ImageNet | Untuk encoder pretrained |
| 4. Mask & density | Dibuat dari anotasi **pada resolusi asli**, lalu di-resize bersama citra | Radius lesi diskalakan sesuai |

### Peningkatan kualitas citra (histeq, median, unsharp, dari proposal §4.4.1.2)
- **Dijadikan opsi ablation, bukan default.** Histogram equalization per channel mengubah warna, padahal refined mask bergantung pada kemerahan relatif (Lab a*) dan HSV.
- **Aturan:** refined mask **selalu dihitung dari citra asli (sebelum enhancement)**. Enhancement, jika dipakai, hanya untuk input model.
- Jika dipilih: median ringan + unsharp; hindari histeq per channel (alternatif: CLAHE pada kanal L saja).

### Augmentasi (online, hanya train, setelah split)
| Augmentasi | Parameter | Berlaku ke |
|---|---|---|
| Horizontal flip | p = 0,5 | citra, mask, density |
| Rotasi | ±15° | citra, mask, density |
| Skala/crop acak | 0,8–1,0 area, tetap memuat sebagian besar lesi | citra, mask, density (count dihitung ulang dari density yang tersisa) |
| Brightness/contrast | ±15% | hanya citra |
| Jitter warna ringan | hue kecil | hanya citra; jaga agar kemerahan tidak rusak |

Aturan penting:
- **Transformasi geometrik harus identik** untuk citra, mask, dan density.
- Count target dihitung ulang dari density setelah crop (jangan memakai `n_circles` asli jika lesi terpotong).
- **Tidak ada duplikasi offline.** Validation dan test tanpa augmentasi (kecuali TTA flip saat inferensi).
- Level 3: peluang augmentasi geometrik lebih tinggi, tetapi tetap online agar variasi tidak sekadar salinan.

---

## 6. Hyperparameter dan setup

| Item | Nilai awal | Catatan |
|---|---|---|
| Input | 512 | 320 sebagai varian ablation cepat |
| Optimizer | SGD momentum 0,9 (proposal); AdamW sebagai varian | Catat sebagai deviasi jika diganti |
| LR | 1e-3 (freeze) → 1e-4 (unfreeze) | Cosine/warmup opsional |
| Precision | AMP (T4) | batch 8 |
| Pemilihan checkpoint | **macro-F1 + QWK** di validation | bukan val loss |
| Tambahan | EMA bobot, TTA flip | murah, sering menaikkan stabilitas |

Grid kecil di validation: `σ0 ∈ {0,4; 0,6; 0,8}`, `λ ∈ {0; 0,5; 1}`, `λ_den ∈ {0,5; 1}`, input `{320, 512}`.

---

## 7. Protokol evaluasi

- Dataset resmi **satu versi**, manifest + hash dikunci.
- **5-fold stratified CV**, grup near-duplicate (pHash/embedding) tidak boleh terpisah antar-fold.
- Prediksi out-of-fold dikumpulkan (**pooled**) → seluruh citra Level 3 ikut diuji.
- Multi-seed (≥3), bootstrap 95% CI, uji berpasangan.
- Metrik: Accuracy, macro-F1, κ, QWK, adjacent accuracy (±1), MAE ordinal, recall per kelas, Dice, IoU, Count MAE.

---

## 8. Ablation dan kriteria keputusan

| Kode | Konfigurasi | Pertanyaan |
|---|---|---|
| A0 | Klasifikasi saja | Dasar |
| A1 | + segmentasi (tanpa fusi) | Nilai multi-task |
| A2 | A1 + density head | Nilai counting |
| A3 | A2 + LDS count (`λ = 0`) | Pembanding Prokhorov |
| A4 | A2 + CM-LDS (`λ > 0`) | **Novelty utama** |
| A5 | A4 + AMFM(+ c) | Nilai gating |
| A6 | A5 + refined mask (vs mask lingkaran) | Nilai refined mask |

Keputusan:
- **A4 > A3** di luar CI ⇒ klaim CM-LDS dipertahankan.
- **A4 ≈ A3** ⇒ turunkan klaim menjadi analisis kontribusi; jangan paksa novelty.
- **A2 ≤ A1** ⇒ density head tidak membantu; fokus ke CM-LDS + AMFM.

---

## 9. Langkah 0 sebelum membangun (murah)

1. **Oracle count:** latih classifier sederhana `n_circles → label`.
   - Tinggi ⇒ count layak jadi tulang punggung (lanjut §3).
   - Rendah ⇒ count hanya fitur bantu; naikkan bobot morfologi dan AMFM.
2. Audit anomali split (test 224 dengan 22 Level 3; gap test 71,88% vs CV 47,98%).
3. Cek distribusi `n_circles` per kelas → atur `h(n)` dan `a` berdasarkan data, bukan dugaan.

---

## 10. Batasan yang harus ditulis

- `n_circles` ≠ hitungan Hayashi klinis (separuh wajah; contoh label 3 dengan 17 lingkaran).
- Mask adalah pseudo-mask (weak supervision), bukan ground truth klinis.
- Level 3 sangat sedikit; evaluasi harus lewat CV pooled dengan CI.
- Angka literatur (84,52%, 87,33%) hanya konteks, bukan pembanding langsung.
