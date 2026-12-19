# A6 (One-hot + AMFM): Hasil dan Saran Narasi Bab Tesis

Dokumen kerja. Bukan bagian naskah tesis. Isinya ringkasan hasil A6, pembacaan jujurnya, dan draf narasi yang bisa disalin ke bab terkait.

## 1. Apa itu A6

| Varian | `--label-target` | `--fusion` | Pertanyaan yang dijawab |
|---|---|---|---|
| A2 | onehot | none | pembanding tanpa fusi |
| A5 | cm_lds | amfm | CM-LDS + AMFM |
| **A6** | **onehot** | **amfm** | **efek AMFM saja, tanpa CM-LDS** |

A6 = A2 ditambah AMFM. Tujuannya memisahkan penyebab turunnya A5: AMFM sendiri, atau kombinasinya dengan CM-LDS.

Sumber: `experiment_config.json` dan `metrics.json` tiap fold di Drive `exp01-a6/A6/f{0-4}_s42`. Protokol sama dengan A0–A5: lima fold uji resmi NNEW, seed 42, 100 epoch (30 + 70), manifest `d76c41c5…`, checkpoint terakhir, tanpa validasi.

## 2. Hasil

### 2.1 Pooled (1.204 citra)

Dijumlahkan dari lima *confusion matrix* per fold. CI bootstrap belum dihitung.

| Akurasi | Macro-F1 | QWK | Akurasi ±1 | Recall L3 |
|---|---|---|---|---|
| 0,794 | 0,688 | 0,780 | 0,995 | 6/19 |

| Sebenarnya \ Prediksi | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| L0 | 422 | 63 | 2 | 0 |
| L1 | 105 | 430 | 41 | 0 |
| L2 | 1 | 19 | 98 | 4 |
| L3 | 0 | 3 | 10 | 6 |

### 2.2 Perbandingan dengan A0–A5 (pooled, dari Tabel 4.2)

| Varian | Akurasi | Macro-F1 | QWK | Recall L3 |
|---|---|---|---|---|
| A0 | 0,767 | 0,658 | 0,758 | 5/19 |
| A1 | 0,786 | 0,681 | 0,771 | 6/19 |
| A2 | 0,794 | 0,673 | 0,779 | 5/19 |
| A3 | 0,790 | 0,672 | 0,765 | 6/19 |
| A4 | 0,782 | 0,666 | 0,758 | 5/19 |
| A5 | 0,760 | 0,653 | 0,745 | 6/19 |
| **A6** | **0,794** | **0,688** | **0,780** | **6/19** |

### 2.3 Akurasi per fold (%)

| Fold | n uji | A0 | A1 | A2 | A3 | A4 | A5 | **A6** |
|---|---|---|---|---|---|---|---|---|
| 0 | 258 | 80,6 | 79,5 | 77,5 | 76,4 | 79,1 | 74,0 | **76,7** |
| 1 | 257 | 76,7 | 82,5 | 82,9 | 81,3 | 83,3 | 81,7 | **84,0** |
| 2 | 233 | 74,7 | 75,1 | 81,1 | 83,3 | 79,0 | 73,4 | **81,5** |
| 3 | 226 | 73,0 | 75,2 | 75,7 | 77,0 | 74,3 | 73,9 | **76,1** |
| 4 | 230 | 77,8 | 80,0 | 79,6 | 77,0 | 74,3 | 76,5 | **78,3** |
| Rata-rata | | 76,6 | 78,5 | 79,3 | 79,0 | 78,0 | 75,9 | **79,3** |

### 2.4 Metrik lain A6 per fold

| Fold | Macro-F1 | QWK | Dice | Count MAE (L0–L2) | Recall L3 |
|---|---|---|---|---|---|
| 0 | 0,703 | 0,774 | 0,458 | 3,43 | 2/4 |
| 1 | 0,799 | 0,844 | 0,473 | 2,85 | 2/4 |
| 2 | 0,677 | 0,804 | 0,455 | 3,13 | 1/2 |
| 3 | 0,556 | 0,736 | 0,447 | 2,79 | 0/2 |
| 4 | 0,622 | 0,731 | 0,432 | 2,57 | 1/7 |

Rata-rata Count MAE per fold sekitar 2,95 (A2 pooled 2,86; A5 pooled 3,25). Itu perbandingan lintas basis hitung, bukan selisih yang bisa diuji.

## 3. Apakah ini peningkatan?

**Tidak.** A6 setara A2, bukan di atasnya.

- Akurasi sama (0,794 vs 0,794), QWK selisih 0,001.
- Macro-F1 A6 (0,688) numerik tertinggi, tetapi selisih dengan A1 hanya 0,007, jauh di dalam CI varian lain (kira-kira ±0,06).
- A6 melampaui A5 sebesar 3,4 poin akurasi dan 0,035 QWK. Itu bukan klaim peningkatan, melainkan petunjuk tentang penyebab turunnya A5.

### Apa yang boleh dan tidak boleh disimpulkan

| Boleh | Tidak boleh |
|---|---|
| AMFM pada label *one-hot* tidak mengubah akurasi secara berarti (A6 ≈ A2) | "A6 lebih baik dari A2" |
| Turunnya A5 tidak dapat dijelaskan oleh AMFM saja | "A6 lebih baik dari A5" sebagai fakta pasti, sebelum CI berpasangan dihitung |
| Pola condong ke kelas ringan paling kuat di A5 (153 citra L1→L0), sedangkan A6 105 dan A4 110 | "CM-LDS menyebabkan penurunan", karena desainnya bukan faktorial |
| A6 dijalankan pasca-hoc setelah hasil A5 diketahui | Menyembunyikan urutan pengerjaan |

## 4. Perlu dimasukkan ke tesis?

Ya, secara ringkas, sebagai **analisis tambahan diagnostik**.

- Menjawab keberatan yang wajar muncul pada 4.3.3: apakah penurunan A5 datang dari AMFM atau dari interaksinya dengan CM-LDS.
- Sudah dikerjakan dengan protokol identik.
- Jangan dijadikan varian utama atau klaim kontribusi.

Penempatan yang disarankan: satu paragraf di 4.3.3, satu baris bertanda "pasca-hoc" di Tabel 4.2 dan 4.5, dua baris di daftar keterbatasan, dan perubahan kecil di bagian lain (Bagian 5).

## 5. Saran narasi

Draf di bawah sengaja berhati-hati dan memakai pola kalimat Bab IV yang ada. Angka berasal dari bagian 2. **Ganti kalimat bertanda [CI] setelah CI berpasangan dihitung.**

### 5.1 Tambahan di 4.3.3 (setelah paragraf *recall* Level 1)

> Untuk memisahkan penyebab penurunan A5, dijalankan satu varian tambahan, A6, yaitu fusi AMFM pada label *one-hot* tanpa CM-LDS. A6 dijalankan setelah hasil A5 diketahui, sehingga diperlakukan sebagai analisis diagnostik, bukan varian yang dirancang sejak awal. Protokolnya sama dengan A0 sampai A5: lima fold, satu *seed* (42), 100 epoch, tanpa validasi.
>
> Akurasi pooled A6 adalah 0,794, sama dengan A2 (0,794), dengan QWK 0,780 dibandingkan 0,779. Macro-F1 A6 (0,688) sedikit lebih tinggi daripada A2 (0,673), tetapi selisih 0,015 berada jauh di dalam lebar interval kepercayaan varian-varian lain. Dengan demikian, fusi AMFM pada label *one-hot* tidak menunjukkan perubahan yang berarti. Terhadap A5, A6 lebih tinggi 3,4 poin akurasi (0,794 dibandingkan 0,760) dan 0,035 QWK [CI: isi setelah dihitung].
>
> Pola condong ke kelas ringan juga berbeda. Jumlah citra Level 1 yang diprediksi sebagai Level 0 adalah 105 pada A6, mendekati A4 (110), dan jauh lebih sedikit daripada A5 (153). Temuan ini sejalan dengan dugaan bahwa penurunan A5 berkaitan dengan kombinasi fusi AMFM dan CM-LDS, bukan fusi AMFM sendiri. Dugaan ini belum teruji, karena rancangan percobaan bukan faktorial dan hanya satu *seed* dijalankan.

### 5.2 Baris untuk Tabel 4.2

Tambahkan di bawah A5, dengan catatan kaki:

```
| A6* | 0,794 [isi CI] | 0,688 [isi CI] | 0,780 [isi CI] | 0,995 | 6/19 |
```

> \* A6 (*one-hot* + AMFM) dijalankan pasca-hoc sebagai analisis diagnostik setelah hasil A5 diketahui.

Isi CI dengan `evaluate_pooled.py` (butuh `test_predictions.csv` kelima fold).

### 5.3 Baris untuk Tabel 4.5

```
| Fold | n uji | ... | A5 | A6* |
| 0 | 258 | ... | 74,0 | 76,7 |
| 1 | 257 | ... | 81,7 | 84,0 |
| 2 | 233 | ... | 73,4 | 81,5 |
| 3 | 226 | ... | 73,9 | 76,1 |
| 4 | 230 | ... | 76,5 | 78,3 |
| Rata-rata | | ... | 75,9 | 79,3 |
```

### 5.4 Revisi kalimat yang sudah ada di 4.3.3

Kalimat saat ini: "Fusi tampak membuat model condong ke kelas yang lebih ringan. Karena A5 adalah varian terakhir dan tidak ada koreksi perbandingan ganda, hasil negatif ini aman dibaca."

Dua klaim itu perlu diubah:

- "A5 adalah varian terakhir" tidak lagi benar. Ganti menjadi: "Karena A5 dan A6 dijalankan pasca-hoc dan tidak ada koreksi perbandingan ganda, hasil negatif ini aman dibaca."
- "Fusi tampak membuat model condong..." terlalu umum. Ganti menjadi: "Kombinasi fusi dan CM-LDS (A5) tampak membuat model condong ke kelas yang lebih ringan; pola ini lebih lemah pada A6 (lihat paragraf berikut)."

### 5.5 Daftar keterbatasan (baris 6 di Bab IV)

Ganti baris 6 yang ada menjadi:

> | 6 | A5 dan A6 dijalankan pasca-hoc setelah A0–A4 selesai | Risiko bias analisis retrospektif; dikurangi dengan kriteria sukses A5 yang ditetapkan sebelum hasil dilihat. A6 tidak punya kriteria yang ditetapkan sebelumnya dan dibaca sebagai diagnostik |

Tambahkan baris baru:

> | 7 | Interaksi AMFM × CM-LDS dibaca dari tiga varian (A4, A5, A6) | Rancangan bukan faktorial dan satu *seed*; kesimpulan tentang interaksi adalah dugaan |

### 5.6 Kalimat untuk Bab V (kesimpulan)

> Fusi AMFM tidak memberi peningkatan pada label *one-hot* (A6 ≈ A2). Penurunan pada A5 tampak terkait dengan kombinasi fusi dan CM-LDS, sebuah dugaan yang perlu diuji dengan beberapa *seed* sebelum dijadikan klaim.

## 6. Yang belum dikerjakan

1. **CI bootstrap berpasangan** A6:A2 dan A6:A5, per grup duplikat. Butuh `test_predictions.csv` A2, A5, dan A6 dari Drive, dan `evaluate_pooled.py`.
2. **Satu seed saja.** Selisih 3,4 poin A6 vs A5 bisa berasal dari variasi pelatihan.
3. **Matriks konfusi** A6 per fold sudah ada di `metrics.json`; gambar belum dibuat.
4. **Waktu latih berbeda.** Fold 0–2 sekitar 4.600–5.000 detik, fold 3–4 sekitar 2.400 detik, kemungkinan beda GPU di Colab. Hasil tidak terpengaruh, tetapi sebaiknya dicatat bila perlu untuk reproduksibilitas.
5. **Dugaan interaksi.** Untuk memisahkan efek CM-LDS dan AMFM secara tegas butuh seed tambahan atau rancangan faktorial. Itu di luar cakupan tesis ini kecuali waktu cukup.
