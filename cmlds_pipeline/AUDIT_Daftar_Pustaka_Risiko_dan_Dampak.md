# Audit Daftar Pustaka: Risiko dan Dampak

Sumber: ekspor Google Docs `Laporan_Tesis_ACNE04_terbaru`, diperiksa 20 Des 2026.
Metode: tiap entri dicek ke Crossref (DOI atau judul), halaman arXiv, atau file PDF aslinya. Sitasi di isi naskah dihitung per subbab.

## 1. Ringkasan

- Daftar berisi **19 entri**. **13 terverifikasi**, **3 nyata tetapi judul/venue di dokumen salah**, **3 tidak ditemukan sama sekali** (dianggap fiktif sampai dibuktikan sebaliknya).
- **Entri bermasalah: [3], [7], [8], [15], [16].** Semuanya dipakai di bagian inti (QWK, LDL, kriteria Hayashi, perbandingan akurasi, dilated convolution).
- **Tujuh dari 14 rujukan yang aman adalah preprint arXiv** (50%). Ini risiko tersendiri bila institusi hanya menerima jurnal atau prosiding.
- Asal perubahan entri tidak bisa dipastikan dari transkrip sesi ini. Judul-judul itu pertama kali muncul saat dokumen Drive dibaca, bukan dari keluaran saya. Cek riwayat versi Google Docs.

## 2. Hasil verifikasi 19 entri

Keterangan: **OK** = judul, penulis, tahun, dan venue cocok. **Distorsi** = ada sumber nyata, tetapi judul/venue di dokumen salah. **Fiktif** = tidak ditemukan.

| No. | Rujukan | Jenis | Status | Cara verifikasi |
|---|---|---|---|---|
| 1 | Alzahrani 2022, *Computers* 11(3), 31 | Jurnal | OK | Crossref DOI |
| 2 | Chen 2025, *Bioengineering* 12(4), 342 | Jurnal | OK | Crossref DOI |
| 3 | "Huang 2023, Quadratic weighted kappa optimization…, IEEE TMI" | – | **Fiktif / distorsi** | Tidak ada di Crossref. Huang 2023 yang nyata: *Identifying the key components in ResNet-50 for DR grading…*, *Diagnostics* 13(10), 1664 |
| 4 | El Jurdi 2023, arXiv:2307.10926 | Preprint | OK | arXiv |
| 5 | Gao 2025, *Sci Rep* 15 | Jurnal | OK | Crossref DOI (artikel 1119) |
| 6 | Gazeau 2024, MICCAI paper 2216 | Prosiding | OK | PDF dibuka, judul cocok |
| 7 | "Kou 2023, LDL for facial age estimation: A survey, TPAMI" | – | **Distorsi** | Nyata: Kou, Jia, Wang, Geng 2023, *Inaccurate label distribution learning*, arXiv:2302.13000 |
| 8 | "Hayashi 2021, Updated clinical guidelines…, J Dermatol 48(3)" | – | **Fiktif** | Tidak ada. Nyata: Hayashi dkk. 2008, *J Dermatol* 35(5), 255–260 |
| 9 | Wightman 2021, *ResNet strikes back* | Preprint / workshop | OK | arXiv |
| 10 | Lin 2022, KIEGLFN, *CMPB* 221, 106911 | Jurnal | OK | Crossref DOI |
| 11 | Lin 2023, DED, *ESWA* 228, 120312 | Jurnal | OK | Crossref (DOI 10.1016/j.eswa.2023.120312) |
| 12 | Prokhorov & Kalinin 2024, ISBI | Prosiding | OK | Crossref (DOI 10.1109/isbi56570.2024.10635668) dan arXiv:2403.00268 |
| 13 | Shahriar 2026, arXiv:2610.00294 | Preprint | OK | arXiv |
| 14 | Bowyer 2025, arXiv:2503.01747 | Preprint | OK | arXiv; status terbit belum terkonfirmasi |
| 15 | "Prokhorov & Kalinin 2024, Benchmark dataset…, IEEE TMI 43(2)" | – | **Fiktif** | Tidak ada. Paper mereka yang nyata hanya [12] |
| 16 | "Punn & Agarwal 2022, Dilated convolutions…, Med Image Anal 78" | – | **Distorsi** | Nyata: Punn & Agarwal 2022, *Modality specific U-Net variants for biomedical image segmentation: A survey*, *Artif Intell Rev* 55, 5845–5889 (bukan tentang dilated convolution) |
| 17 | Naveed 2024, AD-Net, arXiv:2409.05420 | Preprint | OK | arXiv |
| 18 | Ting 2024, AstroMLab 1, arXiv:2407.11194 | Preprint | OK | arXiv |
| 19 | Zeng 2026, arXiv:2607.26461 | Preprint | OK | arXiv |

Batas verifikasi: "tidak ditemukan di Crossref" bukan bukti mutlak bahwa suatu paper tidak ada. Untuk [3], [7], [15], [16] saya mencari dengan judul dan penulis, dan hasilnya tidak ada yang cocok. Untuk [8], Crossref mengembalikan Hayashi 2008 dengan halaman 255–260, yang berarti entri 2021 itu kemungkinan gabungan keliru dari paper 2008.

## 3. Dampak entri bermasalah pada isi naskah

| Ref | Dipakai di | Klaim yang bergantung | Dampak | Perbaikan |
|---|---|---|---|---|
| [3] | 1.3 (dataset ACNE04-v2), 2.2.6, 3.2.6 (QWK) | Definisi QWK dan asal ACNE04-v2 | **Tinggi**: QWK adalah metrik utama. Selain itu [3] dipakai untuk dua hal berbeda (dataset dan QWK). | Ganti dengan Huang 2023 yang nyata (*Diagnostics*) atau [19] Zeng. Untuk dataset ACNE04-v2, rujukannya [6] Gazeau (cek isinya). |
| [7] | 2.2.4 | Definisi LDL dan kecocokan untuk label ambigu | **Tinggi**: A3–A5 bergantung pada LDL. | Ganti ke Kou 2023 yang nyata (hanya untuk label tidak akurat) dan/atau [12]. |
| [8] | 1.1, 2.2.1 | Kriteria Hayashi (ambang 5/20/50 lesi) | **Tinggi**: seluruh definisi kelas ada di sini. | Narasikan "Hayashi dkk. (2008)", kutip lewat [12] atau [13]. |
| [15] | 1.1, 2.1, 2.2.4, 4.5 | Dataset ACNE04, Prokhorov, baris SOTA, perbandingan akurasi 83,70% | **Tinggi**: tabel SOTA dan perbandingan literatur di 4.5 memakai sumber yang tidak ada. | Hapus; semua klaim dialihkan ke [12]. |
| [16] | 2.2.2, 3.2.2 | *Dilated convolution* memperbesar receptive field | **Sedang**: klaim teknik standar. | Ganti ke [17] Naveed (cek isi) atau Yu & Koltun lewat [17]. |

## 4. Kesalahan klaim lain yang ditemukan

1. **"Wu dkk. [6, 12, 15]" (1.1):** [15] bukan sumber dataset. Sumber dataset yang nyata adalah [12] (menyebut Wu dkk. memperkenalkan ACNE04) dan, bila perlu, Wu 2019 sendiri.
2. **83,70%:** angka ini tercantum di Tabel pada [12] sebagai kolom "Wu et al." (hasil Wu dkk. yang dilaporkan ulang oleh Prokhorov & Kalinin), bersama 83,90 untuk LD smoothing dan 84,11 ± 1,94 untuk metode gabungan. Jangan atribusikan 83,70% ke paper "Prokhorov [15]". Tulis "83,70% (Wu dkk., dilaporkan dalam [12])".
3. **Kalimat di 4.4 yang memuat [1]** (kalimat tentang CLT melampaui [0, 1]): kemungkinan salah ketik dari [14]. Cek langsung di dokumen.
4. **ACNE04-v2 "dirilis oleh Gazeau dkk. [6]":** isi paper [6] belum saya cek terhadap klaim ini.

## 5. Risiko preprint

Preprint arXiv di daftar: [4], [9], [13], [14], [17], [18], [19]. Bila Kou 2023 dipakai, jumlahnya delapan.

Jurnal dan prosiding terverifikasi: [1], [2], [5], [6], [10], [11], [12] (tujuh entri).

Dengan daftar bersih 14 entri, kira-kira setengahnya preprint. Risikonya bergantung pada aturan institusi (apakah preprint diterima sebagai rujukan). Itu keputusan prodi, bukan sesuatu yang dapat saya tentukan. Bila ditolak, pengganti terdekat adalah mencari versi terbit dari [4] dan [9], dan mengurangi ketergantungan pada [13], [14], [17], [18], [19].

## 6. Yang belum terverifikasi isinya

Ini adalah daftar klaim di naskah yang belum saya cocokkan dengan isi paper:
- [6] memang merilis ACNE04-v2.
- [17] mengutip atau memakai *dilated convolution* seperti kalimat di 3.2.2.
- Huang 2023 (Diagnostics) memuat penggunaan QWK.
- Kou 2023 (*Inaccurate LDL*) mendukung kalimat "LDL cocok untuk label yang bersifat ambigu".
- [9] mendukung kalimat "hingga kini masih menjadi arsitektur acuan standar".
- [14] terbit di venue terpilih; saat ini hanya terkonfirmasi sebagai arXiv.

## 7. Rencana perbaikan (urutan)

1. Hapus [8] dan [15]; ganti klaimnya dengan [12] dan [13] (Hayashi 2008 dinarasikan).
2. Ganti [3] dengan Huang 2023 yang nyata atau [19].
3. Ganti [7] dengan Kou 2023 yang nyata dan/atau [12]; cek kalimatnya.
4. Ganti [16] dengan [17] atau Punn & Agarwal 2022 yang nyata hanya untuk klaim yang cocok (survei U-Net).
5. Perbaiki atribusi 83,70% dan "Wu dkk. [6, 12, 15]".
6. Cek [1] di 4.4.
7. Buka isi paper untuk klaim di bagian 6.
8. Tanyakan ke prodi soal preprint.
9. Penomoran ulang daftar sekali di akhir.
10. Verifikasi ulang seluruh daftar dengan skrip yang sama sebelum dikumpulkan.

## 8. Catatan

Entri yang saya tambahkan sendiri dalam sesi ini adalah [17]–[21] versi lama (El Jurdi, Ting, Bowyer, Naveed, Zeng) dan semuanya terverifikasi. Pada pengecekan pertama hari ini saya hanya memeriksa kelengkapan sitasi, bukan keaslian entri. Itu kelemahan pengecekan saya, dan audit ini menggantikannya.
