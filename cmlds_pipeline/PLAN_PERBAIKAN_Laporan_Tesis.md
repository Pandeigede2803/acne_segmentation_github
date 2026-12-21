# Plan Perbaikan Laporan Tesis ACNE04

Dibuat 20 Des 2026. Berdasarkan: pengecekan Google Docs `Laporan_Tesis_ACNE04_terbaru`, `AUDIT_Daftar_Pustaka_Risiko_dan_Dampak.md`, `VALIDASI_DAFTAR_PUSTAKA_TESIS_ACNE04.md`, dan `REKOMENDASI_JURNAL_PENGGANTI_TESIS_ACNE04_2022_2026.md`.

Tanda: **[V]** = sudah saya verifikasi ke sumber (Crossref/arXiv/isi paper). **[?]** = belum terverifikasi, cek sebelum dipakai.

---

## 0. Keputusan yang harus diambil dulu (sebelum mengedit naskah)

| # | Keputusan | Pilihan | Mengapa penting |
|---|---|---|---|
| K1 | Batas tahun | (a) ≥ 2021 (aturan Anda semula) atau (b) ≥ 2022 (usulan REKOMENDASI) | Wightman (Okt 2021) dan semua rujukan lama jatuh di sini. |
| K2 | Apakah sumber primer lama boleh jadi pengecualian (Hayashi 2008, Wu 2019, Geng 2016, Cohen 1968, Yu & Koltun 2016) | Ya / Tidak | Ya = masuk daftar pustaka langsung. Tidak = disebut di narasi lewat sitasi sekunder terbaru. |
| K3 | Apakah *preprint* dan prosiding diterima | Ya / Tidak | Terdampak: Shahriar [13] dan Zeng [19] (preprint); Gazeau (MICCAI), Prokhorov (ISBI), Bowyer (ICML) adalah prosiding. |

Keputusan ini harus ditanyakan ke pembimbing atau prodi secara tertulis. Plan di bawah dirancang agar tetap jalan untuk kedua jawaban K2. Penjelasan per bagian ditandai **[K2=Tidak]** atau **[K2=Ya]** bila berbeda.

---

## 1. Daftar pustaka usulan (semua entri nyata)

Urutan alfabet. Nomor final ditetapkan di akhir (langkah 9), setelah semua sitasi di naskah diganti.

| Usulan | Rujukan | Status |
|---|---|---|
| A | Alzahrani, Al-Bander & Al-Nuaimy (2022). *Attention Mechanism Guided Deep Regression Model for Acne Severity Grading*. *Computers* 11(3), 31. doi:10.3390/computers11030031 | **[V]** termasuk isi: menyebut Hayashi 2008 (4 kelas, separuh wajah), ACNE04 1.457 citra dan 18.983 bounding box, dilated UNet + attention |
| B | Bowyer, Aitchison & Ivanova (2025). *Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints*. ICML 2025, PMLR 267, 81143–81184 | **[V]** halaman PMLR |
| C | Chen dkk. (2025). *Feature Feedback-Based Pseudo-Label Learning for Multi-Standards in Clinical Acne Grading*. *Bioengineering* 12(4), 342. doi:10.3390/bioengineering12040342 | **[V]** |
| D | El Jurdi, Varoquaux & Colliot (2025). *Confidence intervals for performance estimates in brain MRI segmentation*. *Medical Image Analysis* 103, 103565. doi:10.1016/j.media.2025.103565 | **[V]** ganti versi arXiv |
| E | Gao dkk. (2025). *Evaluation of an acne lesion detection and severity grading model for Chinese population…*. *Sci Rep* 15, 1119. doi:10.1038/s41598-024-84670-z | **[V]** |
| F | Gazeau dkk. (2024). *AcneAI…*. MICCAI 2024, LNCS 15005, 68–78. doi:10.1007/978-3-031-72086-4_7 | **[V]**; **[?]** klaim "merilis ACNE04-v2" |
| G | Huang, Lin, Cheng, Lyu, Tam & Tang (2023). *Identifying the Key Components in ResNet-50 for Diabetic Retinopathy Grading from Fundus Images…*. *Diagnostics* 13(10), 1664. doi:10.3390/diagnostics13101664 | **[V]** §2.3 memakai quadratically weighted kappa dengan rumus dan memakai ResNet-50 |
| H | Lin dkk. (2022). *KIEGLFN…*. *CMPB* 221, 106911. doi:10.1016/j.cmpb.2022.106911 | **[V]** |
| I | Lin, Jiang, Chen, Ma, Guan, Liu, You & Yang (2023). *DED…*. *ESWA* 228, 120312. doi:10.1016/j.eswa.2023.120312 | **[V]** |
| J | Liu, Zhang, Zhang, Li, Wang & Jiang (2024). *SS-ALDL: Consistency-based semi-supervised label distribution learning for acne severity classification*. *Applied Soft Computing* 167, 112254. doi:10.1016/j.asoc.2024.112254 | **[V]** identitas dan penulis; **[?]** isi (abstrak tidak bisa diambil) |
| K | Naveed, Naqvi, Khan, Iqbal, Wani & Khan (2024). *AD-Net…*. *Neural Computing and Applications* 36(35), 22277–22299. doi:10.1007/s00521-024-10362-4 | **[V]** |
| L | Prokhorov & Kalinin (2024). *Improving Acne Image Grading with Label Distribution Smoothing*. ISBI 2024. doi:10.1109/ISBI56570.2024.10635668 | **[V]** isi (Tabel 1: 83,70 ± 1,53; 84,11 ± 1,94) |
| M | Qu, Shao, Ma, Yao & Yi (2026). *A coarse-to-fine framework for facial acne grading and lesion counting*. *Biomed Signal Process Control* 112, 108644. doi:10.1016/j.bspc.2025.108644 | **[V]** identitas; **[?]** isi (jangan masukkan angka ke tabel SOTA sebelum PDF dibaca) |
| N | Shahriar, Mridha & Islam (2026). *LENS-GRF…*. arXiv:2610.00294 | **[V]** arXiv; preprint, risiko K3 |
| O | Ting dkk. (2025). *AstroMLab 1: Who wins astronomy jeopardy!?*. *Astron Comput* 51, 100893. doi:10.1016/j.ascom.2024.100893 | **[V]** |
| P | Zeng, Kalaycioglu, Hong & Xie (2026). *Interpretable image-level acne severity grading via EfficientNet-B0…*. arXiv:2607.26461 | **[V]** arXiv; preprint, risiko K3 |

Opsional:
- Kou dkk. (2025). *Instance-Dependent Inaccurate Label Distribution Learning*. *IEEE TNNLS* 36(1), 1425–1437. doi:10.1109/TNNLS.2023.3329870 **[V]** (pengganti entri "Kou 2023 survey" yang salah).
- **[K2=Ya]** Hayashi, Akamatsu & Kawashima (2008), *J Dermatol* 35(5), 255–260. Wu dkk. (2019), ICCV, doi:10.1109/ICCV.2019.01074 **[V]**. Geng (2016), *IEEE TKDE* 28(7), 1734–1748, doi:10.1109/TKDE.2016.2545658 **[V]**. Cohen (1968), *Psychol Bull* 70(4), 213–220, doi:10.1037/h0026256 **[V]**.
- **[K1=a]** Wightman, Touvron & Jégou (2021), arXiv:2110.00476 **[V]**.

**Peringatan DOI Hayashi:** DOI `10.1111/j.1346-8138.2008.00462.x` (di dua dokumen validasi) di Crossref merujuk "Announcements", *J Dermatol* 35(4). Paper Hayashi yang benar terdaftar dengan DOI `10.1111/j.1346-8138.2007.00403.x-i1`.

Dihapus: entri lama [3] Huang "QWK optimization…", [7] Kou "…facial age…survey", [8] Hayashi 2021, [15] Prokhorov "Benchmark…TMI", [16] Punn "Dilated convolutions…". Semuanya tidak terverifikasi.

Semua nama penulis bertanda "dkk." di daftar sekarang harus dilengkapi lewat DOI atau Zotero.

---

## 2. Perbaikan per subbab

| Subbab | Masalah | Tindakan | Sumber (usulan A–P) |
|---|---|---|---|
| 1.1 | "ACNE04 diintroduksi oleh Wu dkk. [6, 12, 15]"; [15] fiktif | **[K2=Tidak]** tulis "Wu dkk. (2019), sebagaimana dirujuk dalam [12] dan [A]". **[K2=Ya]** kutip Wu langsung. | A, L |
| 1.1, 2.2.1 | Hayashi 2021 [8] | Narasikan "Hayashi dkk. (2008)"; kutip A (menyebut 4 kelas dan separuh wajah) dan L. **[K2=Ya]** tambahkan Hayashi 2008 dengan DOI di atas. | A, L |
| 1.1 | Atribusi lain | Cek bahwa Gazeau, Prokhorov, Lin, Chen, Gao, Shahriar disebut sesuai isi masing-masing. | C, E, F, H, I, L, N |
| 1.3 | "ACNE04-v2 [3]" | Ganti ke F. Cek paper F memang memuat ACNE04-v2. | F |
| 1.6 | Klaim novelty | Batasi: kombinasi LDL + grading + counting dan smoothing adaptif skala sudah ada (J, L, A). Novelty yang bisa dipertahankan: modulasi smoothing oleh morfologi mask (CM-LDS), audit data dan fold bebas duplikat, evaluasi pooled dengan CI. Tulis sebagai kontribusi yang diuji, bukan terbukti. | A, J, L |
| 2.1 Tabel 2.1 | Baris Prokhorov [15]; "83,70%" | Ganti [15] ke L; tulis "83,70% (model Wu dkk. yang dilatih ulang, dilaporkan dalam L)". Tambahkan baris J dan M **hanya setelah** PDF dibaca. | L, J, M |
| 2.2.2 | ResNet-50 [9] ("masih menjadi acuan standar") | Ganti ke G (penggunaan ResNet-50 pada grading ordinal medis). **[K1=a]** Wightman boleh tetap untuk training recipe, bukan untuk klaim "acuan standar". | G |
| 2.2.2, 3.2.2 | Dilated convolution [16] | Ganti ke K (abstrak mendukung dilated + spatial attention) dan A (dilated UNet + attention pada acne). **[K2=Ya]** tambahkan Yu & Koltun 2016. | K, A |
| 2.2.4 | LDL [7], [15] | Tulis konsep LDL dengan J dan L. **[K2=Ya]** Geng 2016 untuk definisi. Kou 2025 hanya untuk label yang tidak akurat. | J, L, Kou |
| 2.2.6, 3.2.6 | QWK [3] | Ganti ke G (§2.3), ditambah P (memakai QWK pada ACNE04). **[K2=Ya]** Cohen 1968. | G, P |
| 2.2.7 | Bootstrap [4] | Ganti ke D (versi MedIA 2025). Efron & Tibshirani disebut nama-tahun. | D |
| 3.2.4 | A6 "setelah hasil A5" vs "setelah hasil A2"; "pasca-hok"; "lima fold uji resmi NNEW" | Satukan ke "setelah hasil A5 diketahui"; ejaan; tulis "fold turunan NNEW yang dikoreksi (grup duplikat satu fold)". | – |
| 3.2.6 | Pasangan A6 − A2 dan A6 − A5 belum disebut; Wilson | Tambahkan satu kalimat pasangan A6; Wilson dengan B dan O. **[K2=Ya]** Wilson 1927. | B, O |
| 2.1 Tabel 2.1 | Baris Lin 2023: protokol "5-fold resmi" tidak didukung | Ubah kolom protokol menjadi "belum dipastikan" (systematic review 2025 menulis hold-out pada ACNE04). Baca bagian eksperimen paper Lin 2023 sebelum menulis protokol. Jangan memakai review itu sebagai rujukan angka (review menulis 84,11% untuk Wu 2019, padahal itu angka Prokhorov). | I |
| 2.1 Tabel 2.1 | Baris Gao 2025 | Tulis "subset ACNE04 (733 citra), 147 citra uji, standar AGS, akurasi 91,2%; tidak langsung sebanding dengan Hayashi". 147 citra uji terverifikasi di halaman Nature; angka 586 (pengembangan) tidak tertulis eksplisit, cek Tabel 1 paper. | E |
| 2.1 Tabel 2.1, Bab II | Baris Shahriar 2026 dan klaim "satu-satunya yang melaporkan macro-F1, QWK, uji berpasangan" | Hapus klaim "satu-satunya": Zeng 2026 juga melaporkan macro-F1 dan QWK. Tulis: 80,82% pada hold-out (1.049 latih / 116 validasi / 292 uji), macro-F1 0,7877, QWK 0,8807, audit duplikat SHA-256 (15 pasangan identik lintas partisi, 5 berlabel bertentangan). Hasil oracle 95,89% jangan masuk kolom otomatis. Uji McNemar dengan koreksi Holm berlaku pada subset eksternal, bukan akurasi internal ACNE04. | N, P |
| 2.1 Tabel 2.1 | Baris Zeng 2026 | Korpus 2.983 citra (dideduplikasi, termasuk subset 1024), split 2.088 / 447 / 448, akurasi 93,5%, macro-F1 0,944, QWK 0,956. Tidak sebanding dengan 1.457 citra kanonik; label sebagai preprint. | P |
| 2.1 Tabel 2.1 | Baris Chen 2025 | 87,33% pada 292 citra uji (1.165 latih); AFSS = segmentasi kulit wajah (adaptasi LinkNet). Hindari kata "kasar". | C |
| 4.5 | Kalimat "penelitian berbasis lima fold pada ACNE04… 86,06% (Lin dkk., 2023)" | Pisahkan: Lin 2022 (84,52%, 5-fold CV menurut review) dan Lin 2023 (86,06%, protokol belum dipastikan). | H, I |
| 4.3.3 | Paragraf A6 terlalu kuat ("terbukti signifikan", "mengonfirmasi", "interaksi negatif") | Ganti dengan teks bahasa dugaan dari `AUDIT…`/pengecekan sebelumnya (satu seed, pasca-hoc, tanpa koreksi perbandingan ganda, non-faktorial). | – |
| 4.4 | Teks belum memuat A6; sitasi [1] yang janggal; Wilson | Tambahkan: A6 6/19, Wilson [0,154–0,540], 57,9% L3 diprediksi < 51; ganti [1] ke [14]/B; sitasi B dan O di kalimat Wilson. | B, O |
| 4.5 | "Prokhorov [15]"; 83,70% | Ganti [15] ke L; benahi atribusi 83,70%. | L |
| 4.7 Tabel capaian | Tujuan 3: "menurunkan akurasi terhadap A2, A3, dan A4" | Hapus "dan A4" (A5 − A4 = −2,2 [−4,3; +0,1], memuat nol). | – |
| Bab V butir 1–2 | "keenam varian"; "A2 hingga A5"; "satu-satunya selisih signifikan" | Tujuh varian; A2–A6; "satu-satunya peningkatan signifikan di antara varian rancangan awal (A0–A4)". | – |
| Abstrak | A6 belum disebut | Opsional: satu kalimat kontrol pasca-hoc. | – |

---

## 3. Gambar dan penomoran

1. Ganti gambar *confusion matrix* A0–A5 dengan `Gambar_4_Confusion_A0_A6.png` (akhir 4.4); ubah caption dan Daftar Gambar. Gambar 4.1 dan 4.2 sudah memuat A6.
2. Penomoran: hapus semua nomor ketikan dan pakai Insert Caption (otomatis). Masalah yang ditemukan: "Gambar 4. 3" muncul dua kali; Tabel 3.3 dua kali; "Tabel 4.7" vs daftar "4.6"; teks sisa "khfhfj" di Daftar Tabel; nomor hilang di banyak caption.
3. Hapus tanda `*` literal di tabel (kata "\*One-hot\*", "\*\*Fold\*\*", dst.) bila memang terketik sebagai karakter.

---

## 4. Klaim yang harus dicek ke isi paper sebelum ditulis

- F (Gazeau) memang merilis ACNE04-v2.
- J (SS-ALDL): bahwa ia menangani grading **dan** counting pada ACNE04 (judul hanya menyebut severity classification).
- M (Qu): isi metode dan angka pada ACNE04.
- B/O dipakai hanya untuk klaim statistik, bukan klaim medis.
- Tabel Hayashi 0–5 versus ACNE04 1–5: belum terverifikasi; Alzahrani hanya mengonfirmasi bahwa Hayashi memakai separuh wajah dan 4 kelas.
- Lin 2023 (ESWA): protokol evaluasi pada ACNE04 dari bagian eksperimen paper (5-fold atau hold-out). Paper di balik paywall; akses lewat perpustakaan kampus.
- Lin 2022 (CMPB): identitas fold dan seed (review hanya menyebut 5-fold CV).
- Shahriar: angka performa eksternal "35%" tidak ditemukan di teks PDF; jangan dikutip sebelum dicek.
- Gao: pembagian 586 / 147 pada Tabel 1.
- Zeng 2026: pembagian 70/15/15 dan prosedur deduplikasi lintas resolusi.
- Quartile SJR: jangan ditulis di tesis sebelum dicek sendiri di SCImago (beberapa kategori di dokumen validasi tampak janggal).

---

## 5. Urutan kerja

1. Tanya prodi/pembimbing: K1, K2, K3 (tertulis).
2. Perbaiki daftar pustaka: hapus 5 entri bermasalah, tambah G, J, M, perbarui D, K, O, B, lengkapi nama penulis lewat DOI.
3. Ganti sitasi per subbab sesuai tabel bagian 2 (satu bab per sesi, jangan sekaligus).
4. Perbaiki paragraf A6, Bab V, Tabel 4.7, kalimat Wilson, 4.4.
5. Ganti gambar confusion, perbaiki penomoran dengan caption otomatis.
6. Baca isi paper untuk klaim di bagian 4.
7. Penomoran ulang daftar pustaka (sekali, di akhir).
8. Verifikasi akhir: jalankan skrip yang mengecek tiap DOI/arXiv di daftar, dan cek tidak ada sitasi yatim (di teks tanpa entri) atau entri yatim (di daftar tanpa sitasi).
9. Latihan presentasi (`STRUKTUR_Narasi_Presentasi.md`) setelah naskah stabil.

## 6. Definisi selesai

- Setiap entri daftar punya DOI atau arXiv ID yang resolve ke judul yang sama.
- Tidak ada klaim di naskah yang tidak ada di paper yang disitasi.
- Paragraf A6 memakai bahasa dugaan dan konsisten dengan 4.6 dan Bab V.
- Penomoran gambar/tabel otomatis, tidak ada nomor ganda.
- Jawaban prodi untuk K1–K3 tersimpan.
