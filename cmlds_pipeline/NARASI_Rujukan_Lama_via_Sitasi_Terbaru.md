# Narasi Rujukan Lama lewat Sitasi Terbaru

Prinsip: sumber lama **disebut di narasi** (nama dan tahun), tetapi yang masuk Daftar Pustaka dan diberi nomor adalah paper ≥ 2021 yang memuat atau memakainya. Bentuk kalimat: "X (tahun) ..., sebagaimana dirujuk dalam [n]".

Catatan etika dan risiko: ini sitasi sekunder. Pastikan kalimat yang Anda tulis memang ada di paper pengutip (lihat kolom bukti). Untuk sumber yang benar-benar Anda baca dan pakai (Wu 2019, Hayashi 2008), konfirmasikan ke pembimbing bahwa cara ini diterima, karena sebagian penguji tetap menganggap sumber primer wajib di Daftar Pustaka.

## 1. Bukti dari isi paper (sudah dibuka dan dicari kata kuncinya)

| Paper pengutip | Yang ditemukan di isi paper |
|---|---|
| [12] Prokhorov & Kalinin 2024 | Menyebut skala Hayashi dengan batas 1–5, 6–20, 21–50, > 50 lesi; menyebut Wu dkk. memperkenalkan kerangka grading + counting dan dataset ACNE04; mengutip Geng (2016) *Label distribution learning*; "label distribution" muncul 26 kali. |
| [13] Shahriar dkk. 2026 | Memakai ACNE04 dan kriteria Hayashi; menyebut Wu dkk.; memakai *quadratic weighted kappa* dan *bootstrap*. |
| [21] Zeng dkk. 2026 | Menyebut Wu dkk. memformulasikan grading + counting sebagai LDL pada ACNE04; memakai Cohen's *quadratic-weighted κ*; memakai *bootstrap*; menyebut Efron; menyatakan penilaian manual (IGA, GEA, Hayashi) rentan terhadap variasi antar-penilai. |
| [18] Ting dkk. 2024 | Menulis rumus Wilson score interval dengan rujukan "Wilson 1927" dan menyebutnya lebih baik dari aproksimasi normal untuk sampel kecil. |
| [19] Bowyer dkk. 2025 | Menyebut "approximate Wilson score interval (Wilson, 1927)" dan menunjukkan pada N kecil hanya Bayesian dan Wilson yang mencapai *coverage* nominal. |

Belum dibuktikan (harus dicek sendiri sebelum dipakai): bahwa [20] Naveed memuat rujukan Yu & Koltun; bahwa Huang dkk. 2023 menyebut He dkk. 2016; bahwa [17] El Jurdi menyebut Efron.

## 2. Teks siap pakai per rujukan lama

### Wu dkk. (2019) dan ACNE04 [ganti [15]]
> Dataset ACNE04 diperkenalkan oleh Wu dkk. (2019) bersama kerangka yang menangani grading dan counting secara bersamaan melalui *label distribution learning*, sebagaimana dirujuk oleh Prokhorov dan Kalinin [12] dan Zeng dkk. [21].

### Hayashi (2008) [ganti [8]]
> Tingkat keparahan jerawat dikelompokkan menurut kriteria Hayashi dkk. (2008) berdasarkan jumlah lesi, yaitu 1–5, 6–20, 21–50, dan lebih dari 50 lesi [12], [13].

Catatan: Bab III menulis ambang Hayashi sebagai "≤ 5, ≤ 20, ≤ 50, dan > 50". Samakan penulisan di semua bab.

### Geng (2016), label distribution learning [ganti [7]]
> *Label distribution learning* (LDL), yang diperkenalkan oleh Geng (2016), mengganti label tunggal dengan distribusi derajat kecocokan terhadap tiap kelas. Pendekatan ini dipakai pada grading jerawat oleh Wu dkk. (2019) dan dikembangkan menjadi *label distribution smoothing* oleh Prokhorov dan Kalinin [12].

### Cohen (1968), QWK [ganti [3]]
> *Quadratic weighted kappa* (QWK, Cohen, 1968) memberi penalti lebih besar pada kesalahan yang berselisih lebih banyak tingkat, sehingga sesuai untuk label ordinal; metrik ini dipakai pada grading jerawat oleh Zeng dkk. [21] dan Shahriar dkk. [13].

### Efron (1993), bootstrap [ganti [4]]
> Interval kepercayaan dihitung dengan *bootstrap* persentil (Efron dan Tibshirani, 1993) dengan 2.000 resampel, sebagaimana juga dipakai pada pelaporan interval evaluasi model oleh El Jurdi dkk. [17] dan Zeng dkk. [21].

### Wilson (1927) [ganti [14]]
> Karena Level 3 hanya 19 citra, *recall* kelas ini dilaporkan dengan interval Wilson (Wilson, 1927). Interval ini lebih sesuai untuk proporsi pada sampel kecil dibanding aproksimasi normal dan masih dipakai pada evaluasi model terkini [18], [19].

### Yu & Koltun (2016), dilated convolution [ganti [16]]
> Dua blok dekoder pertama memakai *dilated convolution* (Yu dan Koltun, 2016), yang memperbesar *receptive field* tanpa menambah jumlah parameter, sebagaimana dipakai pada segmentasi lesi kulit oleh Naveed dkk. [20].

Catatan: cek dulu bahwa [20] memang mengutip Yu & Koltun atau memakai *dilated convolution* seperti yang Anda tulis.

### He (2016), ResNet-50 [ganti [9]]
> Backbone yang dipakai adalah ResNet-50 (He dkk., 2016), arsitektur residual yang masih banyak dipakai untuk grading citra medis [Huang dkk., 2023].

Catatan: Huang dkk. 2023 (*Diagnostics* 13(10), 1664) ada di `REFERENSI_BAB_II.md` tetapi belum masuk Daftar Pustaka; tambahkan bila dipakai. Sambil itu, pembenaran "backbone sengaja dibuat tetap" ada di `AUDIT_Metode_dan_Justifikasi_Backbone.md`.

### Bonus: variasi antar-penilai (untuk bagian 1 narasi presentasi dan Bab I)
> Penilaian manual dengan skala seperti IGA, GEA, atau Hayashi rentan terhadap variasi antar-penilai [21].

## 3. Perubahan Daftar Pustaka

Hapus: [3], [4], [7], [8], [9], [14], [15], [16].

Tambah (bila dipakai): Huang dkk. 2023.

Sisa rujukan (13 + Huang = 14), semuanya ≥ 2021: [1], [2], [5], [6], [10], [11], [12], [13], [17], [18], [19], [20], [21], Huang.

Penomoran ulang tidak saya lakukan sekarang. Lakukan sekali di akhir setelah semua sitasi di naskah diganti, supaya tidak ada nomor yang melompat.

## 4. Pekerjaan yang masih harus dilakukan di naskah

1. Cari semua sebutan "Wu dkk.", "Hayashi", "Geng", "Efron", "Wilson", "Cohen", "He dkk.", "Yu dan Koltun" di Bab I sampai V dan ganti ke bentuk di atas.
2. Tabel 2.1 (Wu dkk. 2019 sebagai baris SOTA) tetap boleh ada, tetapi tahunnya 2019. Tambahkan catatan bahwa itu publikasi asal dataset, dikutip lewat [12].
3. Cek kalimat tiap bagian dengan bukti di bagian 1. Jangan tulis yang tidak ada di paper pengutip.
