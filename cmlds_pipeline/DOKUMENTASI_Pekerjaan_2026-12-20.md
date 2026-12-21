# Dokumentasi Pekerjaan: Sabtu, 20 Desember 2026

Proyek: Tesis "Kerangka Kerja Hibrida Segmentasi Lesi Presisi dan Klasifikasi Keparahan Jerawat berbasis Deep Representation Learning" (ACNE04-v2, varian A0–A6).
Jadwal ujian tesis: 28 Desember 2026.
Dokumen kerja saat ini: Google Doc `Laporan_Tesis_ACNE04_terbaru` (id `1ehh_dyFvo5CFhWLH_CLSrvYOvJW6vpkymLlxnc9gwNk`).

---

## 1. Ringkasan

Fokus hari ini: memastikan **daftar pustaka dan sitasi** di laporan benar, setelah ditemukan entri fiktif pada versi sebelumnya. Hasil akhir: daftar pustaka Google Doc berisi **16 entri yang terverifikasi**. Masih ada **4 sitasi di isi naskah yang salah alamat** dan beberapa perbaikan teks, semuanya tercatat di bagian 6.

## 2. Yang dikerjakan (urut)

1. **Memeriksa dua file validasi revisi** buatan pengguna:
   - `REKOMENDASI_JURNAL_PENGGANTI_TESIS_ACNE04_2022_2026_REVISI.md`
   - `AUDIT_VALIDASI_ISI_PAPER_TESIS_ACNE04_REVISI.md`

   Koreksi di dalamnya (DOI Hayashi, penulis SS-ALDL, Alzahrani = regresi density map, duplikasi isi dihapus) cocok dengan temuan saya.
2. **Memverifikasi angka kunci langsung dari teks paper** (bukan dari ringkasan):

   | Paper | Hasil |
   |---|---|
   | Shahriar 2026 | Cocok: 80,82%; macro-F1 0,7877; QWK 0,8807; 1.049 latih / 292 uji; audit SHA-256, 15 pasangan duplikat (10 latih–uji, 3 latih–validasi, 2 validasi–uji), 5 berlabel bertentangan; McNemar + Holm |
   | Zeng 2026 | Cocok: 2.983 citra; 2.088 / … / 448; 93,5%; macro-F1 0,944; QWK 0,956; sudah dideduplikasi; menyebut variasi antar-penilai |
   | Chen 2025 | Cocok: 87,33%; AFSS = adaptasi LinkNet untuk kulit wajah; 1.165 latih / 292 uji |
   | Gao 2025 | Cocok: 91,2%; subset 733 citra; 147 citra uji; standar AGS. Angka 586 (pengembangan) tidak tertulis eksplisit |
3. **Koreksi klaim "satu-satunya"**: klaim bahwa hanya Shahriar yang melaporkan macro-F1 dan QWK keliru, karena Zeng juga melaporkannya. Diperbaiki di `STRUKTUR_Narasi_Presentasi.md`.
4. **Menambah 6 baris perbaikan dan 5 butir pengecekan** ke `PLAN_PERBAIKAN_Laporan_Tesis.md` (Lin 2023, Gao, Shahriar, Zeng, Chen, kalimat 4.5).
5. **Membuat salinan `.docx` terkoreksi** (`laporantesis/Laporan_Tesis_ACNE04_terbaru_REVISI.docx`). Hasilnya dinilai pengguna berantakan, sehingga **tidak dipakai**. Pengguna memilih mengganti manual berdasarkan file panduan.
6. **Menemukan `wordcraft-cli`** (terpasang di `/opt/homebrew/bin`). Dipakai untuk validasi dan render halaman `.docx`. Sebelumnya saya keliru menyatakan tidak bisa merender Word.
7. **Memeriksa penomoran gambar/tabel** di dokumen (hanya baca): lihat bagian 6.
8. **Menulis `PERBAIKAN_MANUAL_Laporan_Tesis.md`**: panduan teks lama → teks baru untuk diketik sendiri.
9. **Menelusuri protokol evaluasi Lin 2023 (DED)**: lihat bagian 4. Diputuskan **dikeluarkan dari tesis**.
10. **Memeriksa Google Doc terbaru**: daftar pustaka 16 entri dan seluruh sitasi di isi.
11. **Membaca PDF Punn & Agarwal (arXiv 2107.04537)** untuk memastikan survei itu membahas dilated convolution. Terbukti.

## 3. Daftar pustaka final (16 entri, sudah ada di Google Doc)

| No. | Sumber | Status |
|---|---|---|
| [1] | Alzahrani dkk. (2022), *Computers* | terverifikasi |
| [2] | Chen dkk. (2025), *Bioengineering* | terverifikasi |
| [3] | Huang dkk. (2023), *Diagnostics* 13(10), 1664 | pengganti entri fiktif; QWK di bagian 2.3 terbaca |
| [4] | El Jurdi dkk. (2025), *Medical Image Analysis* 103, 103565 | versi jurnal |
| [5] | Gao dkk. (2025), *Scientific Reports* | terverifikasi |
| [6] | Gazeau dkk. (2024), MICCAI | terverifikasi |
| [7] | Kou dkk. (2025), *IEEE TNNLS* 36(1), 1425–1437 | pengganti entri fiktif; dukungan klaim tidak langsung |
| [8] | Wightman dkk. (2021), arXiv | terverifikasi |
| [9] | Lin dkk. (2022), *CMPB* (KIEGLFN) | terverifikasi; protokol 5-fold hanya dari review |
| [10] | Prokhorov & Kalinin (2024), ISBI | DOI ditambah |
| [11] | Shahriar dkk. (2026), arXiv | preprint |
| [12] | Bowyer dkk. (2025), ICML (PMLR 267) | versi terbit |
| [13] | Punn & Agarwal (2022), *Artificial Intelligence Review* 55(7) | pengganti entri keliru |
| [14] | Naveed dkk. (2024), *Neural Computing and Applications* 36 | versi jurnal |
| [15] | Ting dkk. (2025), *Astronomy and Computing* 51, 100893 | versi jurnal |
| [16] | Zeng dkk. (2026), arXiv | preprint |

**Dikeluarkan dari daftar:**
- Hayashi 2021 (tidak ada).
- Prokhorov "Benchmark dataset … TMI" (tidak ada di Crossref).
- Lin 2023 (DED): protokol tidak bisa dipastikan.

Hayashi (2008) dan Wu (2019) **tidak dimasukkan ke daftar**, sesuai arahan pengguna soal aturan 5 tahun. Keduanya dinarasikan lewat sumber yang lebih baru ([1] dan [10]).

## 4. Temuan: protokol Lin 2023 (DED)

- Systematic review 2025 (Tabel 2) menulis: Lin 2022 = 5-fold CV (84,52%); Lin 2023 = hold-out test (86,06%).
- Kode penulis: membaca berkas fold resmi `NNEW_*_0–4`, tetapi versi yang dirilis hanya menjalankan fold `"1"`, dan skor disimpan dari epoch terbaik pada data uji (bukan checkpoint terakhir).
- Teks asli closed access. Semua penelusuran tambahan (termasuk hasil NotebookLM pengguna) hanya mengulang abstrak, tanpa protokol.
- **Keputusan pengguna:** keluarkan Lin 2023. Dampak ke tesis: tidak ada klaim yang bergantung padanya.
- **Kesalahan lama yang ikut terungkap:** di Bab II, "Lin dkk. (2022) … mencapai 86,06%" keliru. Angka itu milik DED; KIEGLFN = 84,52%. (Di Google Doc terbaru sudah menjadi 84,52%.)

## 5. Catatan kesalahan dan koreksi dalam sesi

- Saya menyatakan tidak bisa merender Word, padahal `wordcraft-cli` tersedia. Dikoreksi.
- Klaim saya di draf presentasi ("hanya Shahriar yang melaporkan macro-F1 dan QWK") salah. Diperbaiki.
- Dua file validasi pengguna mengandung DOI Hayashi yang salah; versi REVISI sudah memperbaikinya.
- Pengambilan teks DED lewat proxy pihak ketiga ditolak sistem keamanan; tidak diulang.

## 6. Yang masih harus dikerjakan pengguna (di Google Doc)

**Sitasi di isi yang salah (hasil pemeriksaan terakhir):**
1. Bab III, bagian Dataset: "ACNE04-v2 **[3]**" → **[6]**.
2. Kalimat Wilson (Bab III dan IV): "[12, 16]" → **[12, 15]**. Sekarang [15] Ting tidak pernah dikutip.
3. Bab II 2.2.1: "Hayashi dkk. sebagaimana dirujuk dalam [1]" → tambahkan **(2008)**.
4. Tabel 2.1 dan paragraf "Kelompok terakhir": Chen "segmentasi kulit **kasar**" → **kulit wajah**.

**Penomoran gambar dan tabel:**
5. Gambar 4.2 muncul dua kali; Gambar 4.3 dua kali; Tabel 3.4 dua kali; Gambar 3.1 dan 3.2 urutannya terbalik.
6. Ganti confusion matrix dengan `Gambar_4_Confusion_A0_A6.png` (3 × 3, A0–A6).

**Penyempurnaan opsional:**
7. Kou [7]: dukungan klaim tidak langsung (paper tentang LDL dengan label tidak akurat).
8. Punn [13]: boleh ditulis "(Punn & Agarwal, 2022 [13], yang merujuk Yu & Koltun, 2016)".
9. Lin 2022 "5-fold CV": beri keterangan "menurut systematic review 2025".

**Lain-lain:**
10. Hapus baris placeholder `[Tambahkan lampiran lain …]` di Lampiran.
11. Perbarui Daftar Isi, Daftar Gambar, dan Daftar Tabel setelah semua perubahan.

**Keputusan ke pembimbing:** batas usia referensi (≥2021 atau ≥2022); boleh tidaknya sumber klasik (Hayashi 2008, Wu 2019, Geng 2016, Cohen 1968, Yu & Koltun 2016) sebagai pengecualian; boleh tidaknya preprint dan prosiding (Shahriar, Zeng, Prokhorov ISBI, Gazeau MICCAI, Bowyer).

**Pembelajaran untuk presentasi:** sections 4–8 di `STRUKTUR_Narasi_Presentasi.md` menunggu draf pengguna untuk dikoreksi.

## 7. Daftar file (folder `cmlds_pipeline/`)

| File | Status | Keterangan |
|---|---|---|
| `PERBAIKAN_MANUAL_Laporan_Tesis.md` | dibuat, diperbarui | Panduan ganti teks manual (A–E); memuat penghapusan Lin 2023 dan koreksi 86,06% → 84,52% |
| `PLAN_PERBAIKAN_Laporan_Tesis.md` | diperbarui | Ditambah baris Lin 2023, Gao, Shahriar, Zeng, Chen, dan butir pengecekan. Pernyataan "5-fold resmi" untuk Lin 2023 di sini sudah usang |
| `STRUKTUR_Narasi_Presentasi.md` | diperbarui | Klaim "satu-satunya" Shahriar diganti kalimat faktual |
| `CATATAN_PERUBAHAN_Laporan_REVISI.md` | dibuat | **Usang**: mengacu pada `.docx` REVISI yang dibuang dan masih memuat Lin 2023. Gunakan `PERBAIKAN_MANUAL_...` sebagai gantinya |
| `laporantesis/Laporan_Tesis_ACNE04_terbaru_REVISI.docx` | dibuat | **Tidak dipakai** (hasil dinilai berantakan); aman dihapus |
| `DOKUMENTASI_Pekerjaan_2026-12-20.md` | dibuat | Dokumen ini |

File lain yang belum diperbarui dan masih memuat informasi lama: `AUDIT_Daftar_Pustaka_Risiko_dan_Dampak.md` (ringkasan 13/3/3 vs tabel 14/3/2; jumlah preprint), `NARASI_Rujukan_Lama_via_Sitasi_Terbaru.md`.
