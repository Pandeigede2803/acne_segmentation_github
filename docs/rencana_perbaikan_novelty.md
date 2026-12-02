# 🧭 Rencana Perbaikan Metode & Penguatan Novelty

Dokumen kerja untuk menjawab: *hasil belum kuat, novelty perlu dipertahankan, goal tetap klasifikasi keparahan jerawat.*
Semua klaim terhadap jurnal pembanding **harus diverifikasi ulang** dari sumber aslinya sebelum masuk tesis.

---

## 1. 🚨 Masalah yang harus dibereskan dulu

| # | Masalah | Bukti | Tindakan |
|---|---|---|---|
| 1 | Protokol data tidak konsisten | Test 224 citra berisi 22 Level 3, padahal proposal: Level 3 total hanya 22 (test ±4) | Tentukan dataset resmi satu kali (v2 1.204 atau 1.457), kunci manifest, dokumentasikan |
| 2 | Gap test vs CV | Test 71,88% vs CV 47,98% ± 2,67% | Audit kebocoran: salinan augmentasi satu foto di train & test, duplikat antar-split |
| 3 | Level 3 / Level 1 tidak stabil | Run 25 Okt: L3 recall 54,5% tapi L1 recall 24,7% | Masalah *jumlah lesi*, bukan sekadar bobot kelas (lihat §4) |
| 4 | Ablation tidak lengkap | Hanya 3 dari 7 varian, hanya validation, 1 seed | Ulang terkontrol, multi-seed, satu protokol |
| 5 | Angka antar-run tidak sebanding | Split, ukuran input, jumlah data berbeda | Satu tabel protokol; jangan campur |
| 6 | Mask = pseudo-mask | Berasal dari lingkaran + heuristik warna | Posisikan sebagai *weak supervision*, audit fallback |

---

## 2. 🏷️ Usulan judul (perubahan kecil)

**Asli:**
> Kerangka Kerja Hibrida Segmentasi Lesi Presisi dan Klasifikasi Keparahan Jerawat Berbasis Deep Representation Learning

**Usulan:**
> Kerangka Kerja Hibrida **Segmentasi dan Penghitungan Lesi** untuk Klasifikasi Keparahan Jerawat Berbasis **Count-and-Morphology-Aware Label Distribution Smoothing**

Goal tetap: **klasifikasi keparahan jerawat (Hayashi)**. Segmentasi dan penghitungan menjadi tugas pendukung yang memberi bukti ke klasifikasi.

---

## 3. 🎯 Satu goal & rumusan masalah yang dipersempit

**Goal tunggal:** meningkatkan klasifikasi keparahan jerawat dengan memanfaatkan *jumlah* dan *morfologi* lesi yang dipelajari bersama dalam satu jaringan.

**Rumusan masalah (diusulkan):**
1. Bagaimana merancang satu jaringan multi-task (segmentasi, density counting, klasifikasi) yang berbagi encoder?
2. Apakah distribusi label yang memperhitungkan **jumlah + morfologi lesi** (CM-LDS) lebih baik daripada LDS berbasis jumlah saja?
3. Seberapa besar kontribusi tiap komponen (density head, CM-LDS, AMFM, refined mask) dan apa batasnya pada kelas langka (Level 3)?

---

## 4. 🔢 Perubahan metode utama

### 4.1 Tambah cabang penghitungan lesi (density head)
- Target: peta density dari anotasi lingkaran `(cx, cy, r)`; Gaussian per lesi dengan σ ∝ r, integral = 1.
- Prediksi jumlah: `N̂ = Σ density`.
- Loss: `L_density` (L1/MSE pada peta) + `L_count` (L1 pada `N̂` vs `n_circles`).
- Alasan: kelas Hayashi didefinisikan oleh jumlah lesi; proposal sudah menyebut *counting-by-regression* (Bab I, 3.2).

### 4.2 CM-LDS (Count-and-Morphology-Aware LDS)
- Distribusi label dibentuk dari `n_circles` terhadap batas Hayashi (5 / 20 / 50): makin dekat batas, makin besar smoothing (ide LDS berbasis count).
- Lebar smoothing σ dimodulasi fitur morfologi (area, density, spread) dari mask → **kontribusi yang membedakan** dari LDS berbasis count saja.
- Loss klasifikasi: KL divergence terhadap distribusi CM-LDS.

### 4.3 AMFM menerima count
- Input: `[fitur global ‖ vektor morfologi (dari mask PREDIKSI) ‖ log(N̂)]`.
- Aturan: saat inferensi **tidak boleh** memakai GT mask atau GT count.
- Sebut AMFM sebagai *morphology-conditioned feature gating* (hindari klaim "cross-modal attention" / "self-attention SE-Net").

### 4.4 Klasifikasi akhir
- Gabungkan logit kepala klasifikasi dengan probabilitas kelas turunan `N̂` (soft threshold 5/20/50).
- `n_circles` bukan aturan keras: ada kasus label 3 dengan `n_circles` = 17.

### 4.5 Langkah 0 (wajib, murah): cek batas atas count
Latih classifier sederhana (threshold atau logistic regression) dari `n_circles` asli ke label.
- Akurasi tinggi (≈ 80–90%) → count layak jadi tulang punggung.
- Rendah → anotasi tidak sejalan dengan label; ubah strategi (count hanya sebagai fitur bantu).

---

## 5. 🎛️ Yang bisa di-tuning (urut prioritas)

| Prioritas | Parameter | Catatan |
|---|---|---|
| 🔴 1 | Strategi imbalance | Pilih satu: balanced weight **atau** sampler (kombinasi sebelumnya membuat L1 runtuh) |
| 🔴 2 | Bobot loss (seg / density / count / cls / morph) | Grid kecil; hindari satu tugas mendominasi |
| 🟠 3 | Resolusi 320 vs 512 | Lesi kecil; coba 512 atau tiling |
| 🟠 4 | σ density, parameter k (Lab) dan ambang HSV | Laporkan % fallback lingkaran (<2%) |
| 🟡 5 | LR & jadwal (freeze 30 / unfreeze) | Cosine/warmup; checkpoint berbasis macro-F1/QWK, bukan val loss |
| 🟡 6 | Augmentasi online (crop, skala, warna) | Ganti duplikasi offline, terutama Level 3 |
| 🟡 7 | Pasca-training | Logit adjustment / threshold per kelas **di validation** |

Aturan: seluruh tuning memakai validation/CV. **Test dibuka sekali.**

---

## 6. 📏 Protokol evaluasi (dikunci)

- Dataset resmi satu versi; manifest + hash dicatat.
- **5-fold stratified CV** (sesuai proposal §4.4.3.1), prediksi out-of-fold dikumpulkan (*pooled*) sehingga seluruh citra Level 3 ikut dievaluasi.
- Pengelompokan near-duplicate (pHash / embedding) agar foto mirip tidak terpisah antar-fold.
- Augmentasi hanya **setelah** split, hanya pada train.
- Metrik: Accuracy, macro-F1, Cohen's κ, **QWK**, **adjacent accuracy (±1)**, MAE ordinal, recall per kelas, Dice, IoU, **Count MAE**.
- Bootstrap 95% CI untuk semua metrik; Wilson CI untuk recall Level 3.
- Multi-seed (minimal 3) dan uji berpasangan (bootstrap / McNemar).

---

## 7. 🧪 Ablation (dirapikan)

| Kode | Konfigurasi | Menjawab |
|---|---|---|
| A0 | Klasifikasi saja (ResNet-50) | Apakah multi-task membantu? |
| A1 | Seg + Cls (tanpa fusi) | Nilai berbagi encoder |
| A2 | A1 + density head (tanpa count ke klasifikasi) | Nilai counting sebagai tugas bantu |
| A3 | A2 + LDS berbasis count (gaya Prokhorov) | Pembanding LDS standar |
| A4 | A2 + CM-LDS | **Novelty utama** |
| A5 | A4 + AMFM (+ log N̂) | Nilai gating |
| A6 | A5 + refined mask (vs mask lingkaran) | Nilai refined mask |

Perbandingan kunci: **A3 vs A4** (morfologi menambah di atas count) dan **A0 vs A5**.

---

## 8. 📚 Positioning novelty terhadap jurnal pembanding

> ⚠️ Verifikasi tiap baris dari makalah aslinya sebelum ditulis.

**Aturan pustaka:** hanya jurnal **2021 ke atas** sebagai pembanding. Wu dkk. 2019 (ICCV, pembuat ACNE04) tetap dikutip **hanya sebagai sumber dataset**, bukan pembanding novelty.

### 8.1 Pembanding utama (2021+)

| Tahun | Pembanding | Yang dilakukan | Celah penelitian ini | URL |
|---|---|---|---|---|
| 2024 | Prokhorov & Kalinin (ISBI), LDS | Smoothing label bergantung posisi *jumlah lesi* pada skala keparahan | Ditambah morfologi lesi dari mask (CM-LDS) | https://arxiv.org/abs/2403.00268 (kode: `openface-io/acne-lds`) |
| 2022 | Alzahrani dkk. (*Computers*, MDPI 11(3):31) | Density regression dengan prior Faster R-CNN | Counting + grading dalam satu jaringan, tanpa detektor eksternal | https://www.mdpi.com/2073-431x/11/3/31 |
| 2024 | Gazeau dkk. (MICCAI), AcneAI + ACNE04-v2 | Segmentasi lalu skoring (dua tahap) | Satu jaringan, satu pass | https://papers.miccai.org/miccai-2024/paper/2216_paper.pdf |
| 2022 | Lin dkk., KIEGLFN | Kerangka grading terpadu (skin attention, transfer) | Cek full text; pembeda di CM-LDS dan density head | https://scholar.hit.edu.cn/en/publications/kieglfn-a-unified-acne-grading-framework-on-face-images/ |
| 2025 | Chen dkk., FF-PLL (*Bioengineering* 12(4):342) | Pseudo-label multi-standar, segmentasi kulit; akurasi 87,33% di ACNE04 | Bukan count/morfologi-aware | https://www.mdpi.com/2306-5354/12/4/342 |
| 2026 | XD-LDL (ACM TOCH) | LDL lintas-dataset (ACNE04 + AcneSCU), beberapa backbone | Fokus generalisasi, bukan fusi morfologi | https://murex.mahidol.ac.th/en/publications/xd-ldl-improving-generalization-in-acne-severity-classification-v/ |

### 8.2 Preprint 2026 (belum peer-reviewed; **prioritas baca, risiko tumpang tindih tertinggi**)

| Judul | Risiko terhadap novelty | URL |
|---|---|---|
| CG-HAF: global-local lesion-burden fusion, ordinal acne grading | Fusi global + lokal, dekat dengan AMFM | https://arxiv.org/pdf/2609.31326 |
| LENS-GRF: lesion evidence network + gated residual fusion | *Gated fusion*, dekat dengan klaim AMFM | https://arxiv.org/pdf/2610.00294 |
| EfficientNet-B0 + Grad-CAM, image-level grading | Baseline sederhana, bisa jadi pembanding | https://arxiv.org/pdf/2607.26461 |

> Isi preprint di atas **belum dibaca** (hanya cuplikan hasil pencarian). Baca full text dan isi kolom "perbedaan konkret" sebelum menulis klaim.

### 8.3 Pendukung

| Tahun | Judul | URL |
|---|---|---|
| 2025 | Systematic review AI untuk acne grading | https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12194645/ |
| 2023 | Decoupled detection head di ACNE04 / ACNE-DET | https://arxiv.org/pdf/2301.12219v1.pdf |
| 2025 | FF-PLL (versi PMC) | https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12024611/ |
| - | Dataset ACNE04-v2 (Gazeau) | https://github.com/AIpourlapeau/acne04v2 |
| 2019 | ACNE04 asli (Wu, **hanya sumber dataset**) | https://github.com/xpwu95/LDL |

### 8.4 Koreksi sitasi di proposal (hasil pengecekan)

| Ref | Di proposal | Seharusnya (verifikasi ulang) |
|---|---|---|
| [2] Alzahrani | *Comput. Biol. Med.* 146, 105577 | *Computers* (MDPI) 11(3):31, DOI 10.3390/computers11030031 |
| [3] Gazeau | *J. Invest. Dermatol.* 2024 | MICCAI 2024 |
| [4] Prokhorov & Kalinin | *Pattern Recognit. Lett.* 178:45-53 | ISBI 2024, arXiv 2403.00268 |
| [10], [11] | Artikel kappa dari bidang lain | Ganti dengan Cohen (1960) / Landis & Koch (1977) |
| [1], [12] | Wang 2023; Fiaz 2025 | Belum dicek; verifikasi |
| Fiaz (HAM10000) | Dual-task kulit umum | Bukan jerawat; jangan jadi pembanding utama (2021+ jika dipakai) |

### 8.5 Catatan risiko novelty
- Klaim "unified segmentation + classification" **tidak lagi aman** karena ada banyak kerangka fusi (KIEGLFN, CG-HAF, LENS-GRF).
- AMFM sebaiknya diposisikan sebagai *morphology-conditioned gating*, bukan klaim novelty utama.
- Novelty yang tersisa dan perlu dibuktikan ablation: **CM-LDS** (A4 > A3) dan **density head bersama encoder**.
- Pembanding akurasi (protokol berbeda, tidak langsung sebanding): FF-PLL 87,33%, KIEGLFN 84,52% (ACNE04 original).

Klaim novelty yang boleh diajukan (hanya jika ablation mendukung):
1. CM-LDS (A4 > A3).
2. Density head bersama encoder untuk grading tanpa detektor eksternal (A2/A5 > A0/A1).
3. Refined mask sebagai weak supervision (A6 > A5, dengan audit mask).

Jika ablation tidak mendukung, laporkan sebagai temuan negatif + analisis batas (tetap valid, tetapi ubah klaim).

---

## 9. 🛡️ Perbaikan teks proposal

- Ubah "cross-modal attention / berbeda dari SE-Net yang self-attention" → "morphology-conditioned gating" (SE-Net adalah channel attention).
- Perbaiki persentase Level 0 (39,0%, bukan 34,1% di §3.6).
- Cek ulang rumusan Hayashi (hitungan separuh wajah).
- Tambahkan tabel **deviasi protokol** (proposal vs implementasi).
- Verifikasi referensi [3], [4], [12] (volume, halaman, angka); ganti [10], [11] dengan Cohen (1960) / Landis & Koch (1977).
- Perbandingan dengan angka literatur (84,11%, 91,5%) hanya sebagai konteks; pembanding fair = A3 pada data sendiri.

---

## 10. ✅ Checklist urutan kerja

- [ ] Kunci dataset & manifest; selesaikan anomali test 224 dan gap CV (§1)
- [ ] Langkah 0: oracle `n_circles` → label (§4.5)
- [ ] Implementasi density head + count loss
- [ ] Implementasi CM-LDS
- [ ] AMFM + log N̂ (morfologi dari mask prediksi)
- [ ] 5-fold CV pooled + multi-seed
- [ ] Ablation A0–A6
- [ ] Tuning terbatas di validation (§5)
- [ ] Evaluasi test sekali + CI
- [ ] Tabel deviasi protokol + revisi proposal/judul
- [ ] Tabel perbedaan vs jurnal pembanding (setelah verifikasi)

---

## 11. ⚖️ Risiko & rencana cadangan

| Risiko | Cadangan |
|---|---|
| Oracle count rendah | Count hanya fitur bantu; fokus novelty pada MA-LDS + refined mask |
| CM-LDS tidak mengalahkan LDS count | Laporkan sebagai temuan negatif, ubah klaim ke "kontribusi dan batas" |
| Level 3 tetap lemah | Tambah data XML (protokol tambahan), laporkan adjacent accuracy & kurva recall vs jumlah data |
| Waktu/GPU terbatas | Kurangi seed (min. 3), resolusi 320 untuk ablation, 512 untuk model final |
