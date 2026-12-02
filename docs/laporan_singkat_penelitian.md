# Laporan Singkat Penelitian

Judul kerja: Segmentasi Lesi dan Klasifikasi Keparahan Acne Vulgaris dengan Model Hybrid Berbasis ACNE04-v2

Dokumen ini merangkum latar belakang, rumusan masalah, tujuan, kendala, dan hasil training yang sudah dijalankan. Semua angka diambil dari artefak yang tersedia di repositori dan dokumen hasil sebelumnya. Angka dari protokol/split yang berbeda tidak boleh dibandingkan secara langsung.

---

## 1. Latar Belakang

Acne vulgaris (jerawat) merupakan salah satu penyakit kulit yang paling umum dan dapat menimbulkan dampak fisik maupun psikologis, terutama pada remaja dan dewasa muda. Penentuan tingkat keparahan jerawat penting karena menjadi dasar pemilihan terapi, pemantauan respons pengobatan, dan penilaian hasil penelitian. Salah satu sistem penilaian yang banyak dipakai adalah klasifikasi Hayashi yang membagi keparahan menjadi empat tingkat berdasarkan jumlah dan jenis lesi: ringan, sedang, berat, dan sangat berat.

Penilaian keparahan saat ini umumnya dilakukan secara visual oleh dokter atau tenaga kesehatan. Cara ini cepat, tetapi bersifat subjektif dan bergantung pada pengalaman pemeriksa. Menghitung lesi satu per satu juga memakan waktu dan melelahkan, terutama pada kasus berat dengan puluhan hingga ratusan lesi. Akibatnya, penilaian antar-pemeriksa dapat berbeda, sulit direproduksi, dan kurang praktis untuk pemantauan rutin atau penelitian berskala besar. Kondisi ini mendorong kebutuhan akan sistem berbasis komputer yang mampu menilai keparahan jerawat secara otomatis, konsisten, dan dapat dipertanggungjawabkan.

Secara teknis, penilaian otomatis menghadapi dua tugas yang saling berkaitan. Pertama, segmentasi lesi, yaitu menentukan lokasi dan luas setiap lesi pada citra wajah. Kedua, klasifikasi keparahan, yaitu menentukan tingkat keparahan dari keseluruhan citra. Kedua tugas tidak sepenuhnya terpisah: keparahan tidak hanya ditentukan oleh ada atau tidaknya lesi, tetapi juga oleh jumlah, ukuran, dan sebarannya. Model yang hanya melihat citra secara global berisiko mengabaikan detail lesi, sedangkan model yang hanya menganalisis lesi kehilangan konteks wajah secara keseluruhan. Karena itu, pendekatan hybrid yang menggabungkan informasi segmentasi dan informasi global menjadi relevan.

Penelitian ini menggunakan dataset ACNE04-v2 yang berisi citra wajah dengan anotasi lesi berbentuk lingkaran (`cx`, `cy`, `radius`) dan label keparahan empat tingkat yang diwarisi dari nama berkas. Dataset resmi v2 memuat 1.204 citra dengan 32.443 anotasi. Distribusinya sangat tidak seimbang: Level 0 sekitar 470 citra, Level 1 sekitar 579, Level 2 sekitar 133, dan Level 3 hanya sekitar 22. Ketidakseimbangan ini menjadi tantangan utama, terutama karena kelas terberat justru memiliki jumlah data paling sedikit, padahal kelas itulah yang paling penting secara klinis.

Model yang dikembangkan adalah model hybrid dengan encoder ResNet-50, decoder berdilasi, spatial attention, dan modul Adaptive Multi-scale Feature Modulation (AMFM) yang memadukan fitur global wajah dengan fitur morfologi yang diturunkan dari peta segmentasi. Klasifikasi menggunakan label distribution smoothing (MA-LDS) untuk memanfaatkan sifat ordinal tingkat keparahan, serta count head sebagai tugas tambahan untuk memperkirakan jumlah lesi. Evaluasi mencakup Dice dan IoU untuk segmentasi, serta accuracy, macro-F1, Cohen's kappa, ordinal MAE, dan Count MAE untuk klasifikasi dan penghitungan lesi.

Tujuan penelitian ini adalah membangun dan mengevaluasi sistem penilaian keparahan jerawat yang memanfaatkan segmentasi lesi dan klasifikasi keparahan secara terpadu, sekaligus mengukur batas kemampuannya secara jujur. Penelitian ini tidak dimaksudkan untuk menggantikan diagnosis klinis, melainkan sebagai alat bantu skrining dan penelitian. Keterbatasan data, khususnya sedikitnya citra Level 3 dan sifat mask yang diturunkan dari anotasi lingkaran (bukan mask klinis), menjadi bagian penting dari analisis dan pelaporan hasil.

---

## 2. Rumusan Masalah

1. Seberapa baik model hybrid menyegmentasi lesi jerawat pada citra wajah, diukur dengan Dice dan IoU?
2. Seberapa baik model hybrid mengklasifikasikan keparahan jerawat ke dalam empat tingkat Hayashi, diukur dengan accuracy, macro-F1, dan Cohen's kappa?
3. Seberapa baik model menangani kelas terberat (Level 3) yang jumlah datanya paling sedikit?
4. Apakah komponen arsitektur—spatial attention, dilated decoder, AMFM, fusion, dan MA-LDS—memberi kontribusi yang konsisten terhadap segmentasi dan klasifikasi?
5. Seberapa besar pengaruh ketidakseimbangan kelas dan keterbatasan data terhadap hasil, dan apa batas klaim yang boleh diambil dari hasil tersebut?

---

## 3. Tujuan (Goals)

1. Membangun pipeline segmentasi lesi dan klasifikasi keparahan yang reproducible, dari preprocessing, split, augmentasi, training, sampai evaluasi.
2. Mengukur performa segmentasi (Dice, IoU) dan klasifikasi (accuracy, macro-F1, kappa, ordinal MAE).
3. Menambahkan estimasi jumlah lesi (count head) dan mengukur Count MAE.
4. Menguji kontribusi komponen arsitektur melalui ablation study.
5. Mengidentifikasi keterbatasan data dan merumuskan perbaikan, khususnya untuk Level 3.
6. Menyediakan artefak yang dapat diaudit: manifest, provenance, checkpoint, log, confusion matrix, dan daftar kesalahan.

---

## 4. Kendala

### 4.1 Ketidakseimbangan kelas yang ekstrem

| Level | Jumlah di manifest (1.160 baris) |
|---|---:|
| 0 | 473 |
| 1 | 552 |
| 2 | 116 |
| 3 | 19 |

- Level 3 hanya **19 citra** (11 train + 8 test).
- Setelah augmentasi, train Level 3 menjadi 77 baris, tetapi hanya berasal dari **11 foto unik** (6 variasi per foto).
- Augmentasi hanya rotasi ±15°, flip, dan brightness/contrast ±15%; tidak menambah keragaman subjek, background, atau pola lesi.

### 4.2 Batas protokol dataset

- JSON resmi ACNE04-v2 hanya memuat **1.204 nama**; folder sumber berisi **1.457 gambar**.
- 297 gambar beranotasi XML tidak masuk manifest, termasuk **115 Level 3**.
- Ini adalah keputusan protokol resmi v2, bukan sekadar bug. Memakai XML akan mengubah definisi dataset dan harus dilaporkan sebagai protokol baru.

### 4.3 Mask bukan ground truth klinis

- Mask dibentuk dari anotasi lingkaran, lalu disaring dengan heuristik warna/kulit (pseudo-mask).
- Mask bisa lebih sempit atau lebih luas dari lesi sebenarnya; contoh audit: `levle3_111` dan `levle3_114` punya mask yang tampak jauh lebih jarang daripada kelainan pada foto.

### 4.4 Label dan jumlah lesi tidak selalu sejalan

- `nnew_count` tidak tersedia pada manifest yang dipakai.
- Count MAE akhirnya dihitung terhadap `n_circles`, bukan jumlah lesi NNEW.
- Ada kasus label 0 tetapi `n_circles` = 11, dan label 3 tetapi `n_circles` = 17. Count dan label tidak boleh saling menggantikan tanpa adjudikasi.

### 4.5 Evaluasi Level 3 terlalu kecil

- Test Level 3 hanya **8 citra**.
- Recall 0/8 memiliki 95% CI Wilson sekitar **0–32%**, sehingga tidak cukup untuk klaim umum.
- Mengubah konfigurasi berulang kali berdasarkan 8 citra ini berisiko bias.

### 4.6 Tidak ada identitas pasien

- Split dilakukan level gambar, bukan level subjek.
- Risiko kebocoran subjek (foto berbeda dari pasien yang sama masuk train dan test) belum bisa diukur.

### 4.7 Kendala komputasi dan operasional

- Training 100 epoch pada 512 piksel dan 1.008 baris train membutuhkan GPU; sempat berjalan di CPU dan sangat lambat.
- Runtime Colab dapat terputus, sehingga dibutuhkan checkpoint per epoch dan resume.
- Beberapa run memakai protokol berbeda (jumlah gambar, ukuran input, split), sehingga hasilnya tidak selalu sebanding.

---

## 5. Dataset dan Protokol yang Dipakai

- Dataset: ACNE04-v2 (JSON resmi 1.204 citra, 32.443 anotasi).
- Input: 512 × 512, letterbox.
- Split utama: 60/40 tanpa validation pada run terakhir; train 1.008 baris setelah augmentasi, test 464 citra.
- Augmentasi offline: target 300 per kelas, maksimum 7 baris per sumber (6 sintetis per foto).
- Model: ResNet-50 encoder, dilated decoder, spatial attention, AMFM (global + morfologi), MA-LDS, count head.
- Label: `levle0`–`levle3` diwarisi dari nama berkas asli.

Catatan: protokol ablation memakai manifest train/validation yang berbeda; angka ablation adalah validation, bukan test.

---

## 6. Hasil Training yang Sudah Dicoba

### 6.1 Eksperimen awal (berbagai protokol)

Angka berikut berasal dari `docs/hasil_eksperimen_segmentasi_klasifikasi.md`. Protokol dan jumlah data berbeda-beda, jadi tidak semua baris sebanding.

| Eksperimen | Data / konfigurasi | Hasil utama | Catatan |
|---|---|---|---|
| Baseline awal | 100 citra | acc 0,4211; Dice 0,0282; IoU 0,0172 | Segmentasi hampir gagal |
| ACNE04-v2 baseline | 20 epoch | val acc 0,5714; val kappa 0,3596; train acc 0,75 | Klasifikasi belajar, segmentasi lemah |
| + augmentasi train | 200 citra | acc 0,5556; kappa 0,1802; Dice 0; IoU 0 | Augmentasi membantu klasifikasi, segmentasi tetap nol |
| + image size 320 | 200 citra | acc 0,4444; kappa 0,1332; Dice 0 | Resolusi saja belum cukup |
| BCE + Dice loss | — | acc 0,5000; kappa 0,1549; Dice 0,0002 (run lain: Dice 0) | Tidak stabil |
| ResNet-50 + AMFM | — | Segmentasi tidak menunjukkan perbaikan berarti | Perlu evaluasi terkontrol |

### 6.2 Run hybrid 120 epoch (class weighting balanced)

Sumber: `output/training_runs/2026-10-04_proposal_class_weighting_balanced/metrics.json`.

| Item | Nilai |
|---|---|
| Input / batch | 320 / 16 |
| Epoch | 30 freeze + 90 unfreeze = 120 |
| Class weighting | balanced |
| Validasi terbaik (epoch 119, val loss minimum) | val acc 0,5972; val Dice 0,4554 |
| Test accuracy | **0,6071** |
| Test kappa | **0,4346** |
| Test Dice | **0,4430** |
| Test IoU | **0,3016** |

### 6.3 Ablation study (validation, best val loss)

Sumber: `docs/HASIL_ABLATION_VALIDASI.md` dan `docs/ABALATION_COMPLETE.MD`. Semua angka **validation**, bukan test.

| Varian | Epoch terbaik | Train acc | Val acc | Val kappa | Val Dice | Val IoU | Val loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 96 | 80,14% | 60,19% | 0,4458 | 0,5096 | 0,3590 | 1,4145 |
| no_attention | 111 | 77,29% | 53,24% | 0,3532 | 0,5154 | 0,3623 | 0,9897 |
| no_dilation | 115 | 78,66% | 52,78% | 0,3449 | **0,5204** | **0,3664** | 1,0684 |
| no_amfm | 107 | 86,73% | 60,19% | 0,4231 | 0,5153 | 0,3614 | 1,0812 |
| lds | 117 | 74,04% | 50,00% | 0,3173 | 0,5025 | 0,3513 | 1,3134 |
| no_fusion | 112 | 83,97% | **63,89%** | **0,4831** | 0,5077 | 0,3565 | 0,9779 |
| proposed | 115 | 78,66% | 49,54% | 0,2978 | 0,5090 | 0,3571 | 1,0946 |

Temuan:
- Klasifikasi terbaik: `no_fusion` (val acc 63,89%, kappa 0,4831).
- Segmentasi terbaik: `no_dilation` (Dice 0,5204, IoU 0,3664).
- Model lengkap `proposed` belum menunjukkan keunggulan klasifikasi pada run ini.
- Semua train accuracy lebih tinggi dari validation; ada indikasi gap generalisasi.
- Satu run per varian belum cukup untuk klaim signifikansi.

### 6.4 Run utama 100 epoch (fresh 60/40, tanpa validation)

Konfigurasi: 512 piksel, batch 8, 30 freeze + 70 unfreeze, class weighting none, count head aktif, tanpa validation, checkpoint epoch terakhir. Train 1.008 baris; test 464 citra.

Hasil test (dihitung dari confusion matrix yang dilaporkan):

| Metrik | Nilai |
|---|---|
| Accuracy | **74,57%** (346/464) |
| Macro-F1 | **0,5299** |
| Cohen's kappa | **0,5712** |
| Count MAE (`n_circles`) | **14,98 lesi** |
| Dice test | belum tersedia di artefak lokal |
| IoU test | belum tersedia di artefak lokal |

Confusion matrix test:

| Sebenarnya \ Prediksi | Level 0 | Level 1 | Level 2 | Level 3 |
|---|---:|---:|---:|---:|
| Level 0 | 146 | 43 | 0 | 0 |
| Level 1 | 31 | 172 | 18 | 0 |
| Level 2 | 0 | 18 | 28 | 0 |
| Level 3 | 0 | 1 | 7 | **0** |

Recall per level:

| Level | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 | 0,8249 | 0,7725 | 0,7978 | 189 |
| 1 | 0,7350 | 0,7783 | 0,7560 | 221 |
| 2 | 0,5283 | 0,6087 | 0,5657 | 46 |
| 3 | **0,0000** | **0,0000** | **0,0000** | 8 |

Catatan penting:
- Tidak ada satu pun citra test yang diprediksi sebagai Level 3.
- Tujuh citra Level 3 diprediksi Level 2; satu diprediksi Level 1.
- Count MAE Level 3 sekitar **102 lesi**, jauh di atas Level 0–2 (yang berkisar sekitar 7–28 lesi).
- Selama training epoch 71–77, train loss berada di sekitar 0,82–0,86; train accuracy 0,79–0,83; train Dice 0,533–0,539.

---

## 7. Analisis

1. **Klasifikasi kelas mayoritas berjalan, kelas terberat tidak.** Accuracy 74,57% terlihat baik, tetapi sebagian besar disumbang Level 0 dan 1. Level 2 hanya 28/46 benar, Level 3 nol.
2. **Penyebab utama Level 3 adalah data, bukan sekadar model.** Hanya 11 foto unik Level 3 di train. 77 baris Level 3 adalah 11 pemandangan yang diulang enam kali.
3. **Count head belum bisa dijadikan penentu kelas.** Count MAE Level 3 sekitar 102 lesi, jadi prediksi jumlah lesi juga tidak akurat pada kelas berat.
4. **Validation bukan solusi akar masalah.** Validation hanya memilih checkpoint; ia tidak menambah keragaman Level 3. Validation tetap berguna, tetapi bukan perbaikan utama.
5. **Crop/background bukan penyebab utama.** Crop lesi membuat 8/8 citra test Level 3 tetap memakai frame penuh; crop tidak mengubah framing kelas berat.
6. **Hasil ablation belum mendukung klaim keunggulan AMFM/fusion.** Pada run ini, `no_fusion` justru memiliki validation accuracy tertinggi. Perlu verifikasi kesetaraan protokol dan pengulangan seed sebelum menyimpulkan.
7. **Angka test tidak boleh dibandingkan lintas protokol.** Run 100 citra, 200 citra, ablation validation, dan run 464 test memakai split/manifest berbeda.

---

## 8. Kesimpulan Sementara dan Rencana

Kesimpulan sementara:

- Pipeline hybrid berhasil dijalankan dan classification pada kelas mayoritas cukup baik (accuracy test 74,57%).
- Segmentasi masih lemah (Dice sekitar 0,44–0,53 tergantung run), dan kontribusinya belum terbukti meningkatkan klasifikasi.
- Level 3 gagal total (recall 0/8) karena data Level 3 yang benar-benar dipakai hanya 11 foto unik.
- Klaim "model mampu menilai keparahan jerawat" belum boleh dibuat untuk kelas berat.

Rencana perbaikan, berurutan:

1. **Perbaiki data Level 3.** Tambahkan citra Level 3 yang sudah beranotasi XML tetapi belum masuk manifest, atau bangun dataset v3 dengan split baru yang cukup besar untuk mengukur recall Level 3.
2. **Adjudikasi label dan mask.** Selesaikan 33 baris dengan prefix ≠ label, telaah mask yang meragukan, dan putuskan target count yang konsisten.
3. **Latih ulang dengan protokol terkunci.** Gunakan validation untuk memilih checkpoint, test hanya sekali, dan laporkan CI.
4. **Ulangi ablation dengan protokol setara dan beberapa seed** sebelum mengklaim kontribusi komponen.
5. **Laporkan batasan secara eksplisit:** jumlah Level 3, sifat pseudo-mask, split level-gambar, dan ukuran test.

---

## 9. Rujukan Artefak

| Kebutuhan | Lokasi |
|---|---|
| Analisis akar masalah Level 3 | `docs/level3_root_cause_analysis.md` |
| Latar belakang (versi berdiri sendiri) | `docs/latar_belakang.md` |
| Audit visual Level 3 | `output/fresh_amfm_60_40_no_val_50e_01/level3_audit/` |
| Hasil eksperimen awal | `docs/hasil_eksperimen_segmentasi_klasifikasi.md` |
| Hasil ablation | `docs/HASIL_ABLATION_VALIDASI.md` |
| Metrics run 120 epoch | `output/training_runs/2026-10-04_proposal_class_weighting_balanced/metrics.json` |
| Notebook eksperimen validation + balanced | `acne_colab_level3_val_100e.ipynb` |
| Script crop lesi (bukan solusi utama) | `scripts/build_lesion_crop_manifest.py` |
