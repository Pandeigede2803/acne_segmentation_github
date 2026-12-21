# Cek Sitasi, Penomoran, dan Cakupan A6 di Laporan Tesis

Sumber: ekspor Google Docs `Laporan_Tesis_ACNE04_terbaru` (20 Des 2026). Hanya teks yang diperiksa.

## 1. Cakupan A6: di bagian mana A6 sudah ada dan belum

| Bagian | A6 sudah ada? | Catatan |
|---|---|---|
| Abstrak / Abstract | Tidak | Opsional. Bila ditambah, cukup satu kalimat kontrol pasca-hoc. |
| Bab I (rumusan, tujuan, novelty) | Tidak | Tidak wajib. Bila A6 disebut, tandai sebagai analisis diagnostik. |
| 3.2.4 Varian Ablasi (Tabel 3.5, pasangan, paragraf A6) | Ya | Ada dua kalimat yang tidak konsisten: "setelah hasil A5 diketahui" dan "setelah hasil A2 diketahui". Samakan. "pasca-hok" → pasca-hoc. |
| 3.2.6 Protokol Evaluasi | Tidak | Daftar pasangan perbandingan di sini belum memuat A6 − A2 dan A6 − A5. Tambahkan satu kalimat. |
| 4.2 Tabel 4.2, 4.3, 4.4 | Ya | Angka cocok dengan hasil hitung. |
| 4.3.3 Fusi AMFM (A5 dan A6) | Ya | Dua paragraf A6 terlalu kuat ("terbukti signifikan", "mengonfirmasi", "interaksi negatif", "optimal tanpa bias"). Ganti ke bahasa dugaan. |
| 4.4 Level 3 | Sebagian | Ada kolom A6 di tabel per fold, tetapi teks belum menyebut Wilson A6 [0,154–0,540], recall 6/19, dan 57,9% citra L3 diprediksi < 51 lesi. |
| 4.6 Keterbatasan | Ya | Sudah menyebut A6 sebagai pasca-hoc dan non-faktorial. |
| 4.7 Capaian | Ya | Baris tujuan 3: hapus "dan A4" (A5 − A4 interval memuat nol). |
| Bab V Kesimpulan dan Saran | Ya | Butir 1: "keenam varian" → tujuh; "A2 hingga A5" → A2 hingga A6. Butir 2: "satu-satunya selisih signifikan" sudah tidak benar. |
| Lampiran | Tidak | Opsional. |

## 2. Penomoran gambar dan tabel

Di Daftar Gambar/Tabel nomor sudah urut, tetapi di isi naskah banyak yang tidak sama atau tampil tanpa angka.

### Gambar (Bab IV)
| Di Daftar Gambar | Di isi naskah |
|---|---|
| 4. 1 Akurasi pooled | "Gambar 4." (angka tidak tampil) |
| 4. 2 Selisih akurasi tiap langkah komponen | "Gambar 4. 2 Selisih akurasi berpasangan..." (judul beda) |
| 4. 3 Selisih A4 − A3 | "Gambar 4." (angka tidak tampil) |
| 4. 4 Recall per kelas A4 dan A5 | "Gambar 4." (angka tidak tampil) |
| 4. 5 Confusion matrix A0–A5 | "Gambar 4." (angka tidak tampil) |
| (tidak ada) | "Gambar 4. 3 Matriks konfusi gabungan A3 dan A4" (tidak ada di daftar) |

Akibatnya "Gambar 4. 3" muncul dua kali dengan isi berbeda. Cara paling aman: hapus semua nomor ketikan dan pakai fitur Insert Caption di Word agar nomor otomatis, lalu update *field* (F9).

### Tabel
- **Tabel 3.3 muncul dua kali** di isi: "Sebaran citra per fold dan kelas" dan "Hiperparameter pelatihan".
- Isi: Varian ablasi = Tabel 3.5, Hiperparameter = 3.3 (seharusnya 3.4), Metrik = 3.7, Perangkat = 3.8. Daftar Tabel masih menulis Varian ablasi sebagai 3.3 (dengan teks sisa "khfhfj") dan Hiperparameter sebagai 3.4, serta tidak memuat Tabel 3.5–3.8.
- Teks di 4.7 menyebut "Tabel 4.7", sedangkan Daftar Tabel menulis "Tabel 4. 6 Capaian penelitian terhadap tujuan".
- Banyak caption tabel Bab IV tampil "Tabel 4." tanpa angka.
- Subbab 4.5 langsung dilanjutkan 4.7 (tidak ada 4.6 di naskah).

## 3. Sitasi

Sitasi angka yang ditemukan di isi: [2], [3], [4], [5], [6], [8], [10], [11], [12], [13], [15], [16], [17], [20], [21].

| Referensi | Di isi? | Tindak lanjut |
|---|---|---|
| [4] Efron + [17] El Jurdi | Ya: kalimat bootstrap persentil | Beres. |
| [16] Yu & Koltun + [20] Naveed | Ya: kalimat dilated convolution | Beres. |
| [3] Cohen + [21] Zeng | Ada | Cek bahwa [21] disebut dalam kalimat QWK. |
| [14] Wilson + [18], [19] | **Tidak ditemukan.** Kata "Wilson" ada 4 kali, tidak satu pun dengan [14], [18], atau [19]. | Tambahkan di kalimat interval Wilson 4.4 dan di 3.2.6 / 2.2.6. |
| [1] Alzahrani, [7] Geng, [9] He | Tidak ada sitasi angka | Cek apakah memang disitasi dengan nama-tahun. Referensi yang ada di daftar tetapi tidak dirujuk di isi sebaiknya dihapus atau dirujuk. |

Ejaan di Daftar Pustaka: "[18] Ghosal, t." → Ghosal, T.; "Jeopardy\!?" → Jeopardy!?; [20] kurang titik di akhir.

## 4. Urutan perbaikan yang disarankan

1. Perbaiki penomoran dengan caption otomatis (satu kali, di akhir setelah semua gambar dan tabel final).
2. Sisipkan [14], [18], [19] di kalimat Wilson.
3. Perbaiki paragraf A6 di 4.3.3 (bahasa dugaan).
4. Perbaiki Bab V butir 1 dan 2, serta Tabel capaian baris 3.
5. Tambah kalimat A6 di 3.2.6 dan 4.4.
6. Ganti gambar confusion matrix dengan `Gambar_4_Confusion_A0_A6.png`.
