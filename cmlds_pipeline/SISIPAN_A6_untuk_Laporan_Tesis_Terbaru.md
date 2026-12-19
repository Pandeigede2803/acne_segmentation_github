# Sisipan A6 untuk `Laporan_Tesis_ACNE04_terbaru.docx`

Panduan ketik manual. Setiap butir berisi **lokasi di dokumen**, **aksi** (ganti, sisip setelah, atau tambah baris), dan **teks siap ketik**. Urutan mengikuti urutan di dokumen, dari depan ke belakang.

Teks diacu dari `Laporan_Tesis_ACNE04_terbaru.docx` (diekstrak 18 Des 2026). Lokasi saya tulis dengan judul subbab dan kalimat pembuka paragraf, bukan nomor halaman, karena halaman bergeser setelah Anda mengetik.

## Baca dulu

**1. CI sudah dihitung dan sudah terisi di bawah.** Saya mengunduh 35 `test_predictions.csv` (A0–A6, lima fold) dari Drive dan menjalankan `evaluate_pooled.py` dengan paket data lokal (`data/package`), `--bootstrap 2000 --seed 0`. Hasil lengkap ada di `hasil_a6_ci/` (`pooled_report.md`, `pooled_summary.csv`, `pooled_results.json`).

**Pengecekan reproduksi:** semua angka A0–A5 hasil hitung ulang **identik** dengan Tabel 4.2, 4.3 (A2 dan A5), dan 4.4 di naskah Anda. Jadi angka A6 di bawah dihitung dengan prosedur yang sama persis dan aman dipakai.

**2. Angka A6** (pooled, 1.204 citra): akurasi 0,794; macro-F1 0,688; QWK 0,780; akurasi ±1 0,995; *recall* L3 6/19; *recall* per kelas L0 0,867, L1 0,747, L2 0,803. Dicek: (422 + 430 + 98 + 6) / 1.204 = 0,794.

**3. A6 pasca-hoc.** A6 dijalankan setelah hasil A5 diketahui. Naskah harus menyebutnya apa adanya. Itu sebabnya semua baris A6 bertanda bintang (A6*).

**4. Kesimpulan A6 tidak boleh melebihi ini.**
- A6 setara A2: selisih akurasi +0,000 [−0,019, +0,020]. Tidak boleh ditulis "A6 lebih baik dari A2".
- A6 lebih tinggi dari A5: +0,034 [+0,015, +0,054], intervalnya **tidak memuat nol**. Ini lebih kuat dari perkiraan di draf saya sebelumnya (yang mengira interval akan memuat nol). A6 dan A5 memakai arsitektur sama (AMFM aktif) dan hanya berbeda pada target label (one-hot vs CM-LDS), jadi ini perbandingan terkontrol.
- Tetap tidak boleh: "CM-LDS menyebabkan penurunan" sebagai klaim umum. Tanpa AMFM, CM-LDS tidak menurunkan akurasi (A4 − A3 = −0,8 poin, interval memuat nol). Satu *seed*, tanpa koreksi perbandingan ganda, dan A6 pasca-hoc. Tulis sebagai pola yang terukur pada satu seed, bukan sebab-akibat.

---

## Bagian A. Bab III

### A1. Subbab 3.2.4 Varian Ablasi: kalimat pembuka

**Lokasi:** paragraf pertama setelah judul 3.2.4, yang dimulai "Ada enam varian, tiap varian menambah satu komponen pada varian sebelumnya ( Tabel 3.5 )...".

**Aksi:** ganti dua kalimat pertama.

**Ketik:**
> Ada enam varian utama (A0 sampai A5), dan tiap varian menambah satu komponen pada varian sebelumnya (Tabel 3. 5), sehingga pengaruh tiap komponen dapat dilihat satu per satu. Satu varian tambahan, A6, dijalankan setelah hasil A5 diketahui dan dijelaskan di akhir subbab ini. Semua varian memakai data, *fold*, *seed*, dan hiperparameter yang sama; yang berbeda hanya komponen yang diaktifkan.

*(Kalimat "Semua varian memakai..." di naskah Anda tidak diakhiri titik. Tambahkan titik.)*

### A2. Tabel 3. 5: baris A6

**Lokasi:** Tabel 3. 5 Varian ablasi, di bawah baris A5.

**Aksi:** tambah satu baris. Tabel Anda berkolom: Kode, Komponen, Target label, Count masuk classifier.

**Ketik:**

| Kode | Komponen | Target label | Count masuk classifier |
|---|---|---|---|
| A6* | A2 + fusi AMFM (pasca-hoc) | One-hot | Ya |

Di bawah tabel tambahkan catatan: "\* A6 dijalankan setelah hasil A5 diketahui, sebagai analisis diagnostik."

### A3. Daftar "Pasangan yang dibandingkan"

**Lokasi:** setelah butir "A5 dengan A4: pengaruh AMFM."

**Aksi:** tambah dua butir.

**Ketik:**
> - A6 dengan A2: pengaruh AMFM pada label *one-hot*.
> - A5 dengan A6: pengaruh CM-LDS pada fusi AMFM.

### A4. Paragraf A6 (ada typo di naskah)

**Lokasi:** paragraf terakhir sebelum 3.2.5, yang dimulai "Varian A6 (semua komponen aktif, label one-hot) dapat ditambahkan...". Di naskah tertulis "membandingkan A6 dengan A6" (salah ketik).

**Aksi:** ganti seluruh paragraf.

**Ketik:**
> Varian A6 (semua komponen aktif, label *one-hot*) dijalankan setelah hasil A5 diketahui, untuk memisahkan pengaruh AMFM dari pengaruh CM-LDS. A6 dibandingkan dengan A2 (pengaruh AMFM pada label *one-hot*) dan A5 dibandingkan dengan A6 (pengaruh CM-LDS pada fusi AMFM). Karena dijalankan pasca-hoc, A6 dibaca sebagai analisis diagnostik, bukan varian dalam rancangan awal. Protokolnya sama dengan A0 sampai A5: lima *fold* uji resmi NNEW, satu *seed* (42), 100 epoch, dan *checkpoint* epoch terakhir tanpa validasi.

---

## Bagian B. Bab IV

### B1. Paragraf pembuka Bab IV

**Lokasi:** paragraf pertama Bab IV, "Bab ini menguraikan hasil pengujian eksperimental... evaluasi gabungan out-of-fold dari keenam varian model (4.2)...".

**Aksi:** ganti "dari keenam varian model" dengan:

> dari enam varian utama beserta satu varian diagnostik (A6)

### B2. Subbab 4.2, paragraf pembuka

**Lokasi:** "Hasil evaluasi menyeluruh secara out-of-fold (pooled)... rentang 76,0% hingga 79,4%... Varian A2 mencatatkan tingkat akurasi tertinggi sebesar 79,4%, diikuti oleh A3 (79,0%), A1 (78,6%), A4 (78,2%), A0 (76,7%), dan A5 (76,0%)."

**Aksi:** rentang tetap benar (A6 = 79,4%). Ganti kalimat terakhir.

**Ketik:**
> Varian A2 dan A6* mencatatkan akurasi tertinggi, masing-masing 79,4%, diikuti oleh A3 (79,0%), A1 (78,6%), A4 (78,2%), A0 (76,7%), dan A5 (76,0%). A6* dijalankan pasca-hoc (3.2.4).

### B3. Tabel 4. 2: baris A6

**Lokasi:** Tabel 4. 2, di bawah baris A5.

**Aksi:** tambah baris (CI dari `evaluate_pooled.py`, format sama dengan baris lain).

| Varian | Akurasi | Macro-F1 | QWK | Akurasi ±1 | Recall L3 |
|---|---|---|---|---|---|
| A6* | 0,794 [0,771–0,817] | 0,688 [0,620–0,745] | 0,780 [0,750–0,809] | 0,995 | 6/19 |

Catatan di bawah tabel: "\* A6 dijalankan pasca-hoc sebagai analisis diagnostik setelah hasil A5 diketahui."

**Gambar 4. 1** (akurasi pooled): buat ulang dengan A6 (opsi `--plots` di `evaluate_pooled.py`), lalu ganti gambar lama. Keterangan tidak perlu diubah.

### B4. Tabel 4. 3: baris A6

**Lokasi:** Tabel 4. 3, di bawah baris A5. Kolomnya: Varian, Recall L0, Recall L1, Recall L2, Dice / IoU, MAE count (L0–2).

**Aksi:** tambah baris. Semua angka dihitung pooled dari `test_predictions.csv`, cara yang sama dengan baris A2 dan A5 (sebagai cek, Dice/IoU A5 0,454/0,308 dan MAE A2 2,86, A5 3,25 cocok dengan tabel Anda).

| Varian | Recall L0 | Recall L1 | Recall L2 | Dice / IoU | MAE count (L0–2) |
|---|---|---|---|---|---|
| A6* | 0,867 | 0,747 | 0,803 | 0,454 / 0,307 | 2,96 |

### B5. Tabel 4. 4: dua baris baru

**Lokasi:** Tabel 4. 4 (selisih berpasangan), di bawah baris "A5 − A4 (AMFM)". Kolomnya: Pasangan, Akurasi, Macro-F1, QWK (CI 95%).

**Aksi:** tambah dua baris, isi dari hasil `--compare A6:A2 A5:A6`.

| Pasangan | Akurasi | Macro-F1 | QWK (CI 95%) |
|---|---|---|---|
| A6 − A2 (AMFM, *one-hot*)* | +0,000 [−0,019, +0,020] | +0,015 [−0,019, +0,057] | +0,001 [−0,020, +0,021] |
| A6 − A5 (label *one-hot* dibanding CM-LDS pada fusi AMFM)* | +0,034 [+0,015, +0,054] | +0,034 [−0,010, +0,080] | +0,035 [+0,013, +0,056] |

**Arah selisih.** Angka di atas berbentuk "A6 − pembanding", searah dengan baris lain di tabel Anda (mis. A5 − A4). Kalau Anda lebih suka A5 − A6, balik semua tanda: akurasi −0,034 [−0,054, −0,015], macro-F1 −0,034 [−0,080, +0,010], QWK −0,035 [−0,056, −0,013].

**Gambar 4. 2** (selisih berpasangan): buat ulang dengan dua pasangan baru, atau biarkan dan sebut di teks bahwa gambar belum memuat A6.

### B6. Tabel 4. 5: kolom A6

**Lokasi:** Tabel 4. 5 Akurasi uji per fold, setelah kolom A5. Naskah Anda memakai format 0,806.

**Aksi:** tambah kolom A6*.

| Fold | A6* |
|---|---|
| 0 | 0,767 |
| 1 | 0,840 |
| 2 | 0,815 |
| 3 | 0,761 |
| 4 | 0,783 |

### B7. Subbab 4.3.3: judul dan paragraf baru

**Lokasi 1 (judul):** "4.3.3 Fusi AMFM (A5)".
**Aksi:** ganti menjadi "4.3.3 Fusi AMFM (A5 dan A6)". Ubah juga entri di Daftar Isi.

**Lokasi 2 (kalimat lama):** paragraf kedua 4.3.3, kalimat "Fusi ini tampaknya membuat model lebih condong ke kelas yang lebih ringan."
**Aksi:** ganti kalimat itu dengan:
> Kombinasi fusi dan CM-LDS (A5) tampaknya membuat model lebih condong ke kelas yang lebih ringan. Pola ini lebih lemah pada A6 (paragraf berikut).

Di paragraf yang sama ada typo "hasil negatif seperti A%". Ganti menjadi "A5".

**Lokasi 3 (sisipan):** setelah paragraf kedua 4.3.3, sebelum "Gambar 4. 3 Recall per kelas A4 dan A5".
**Aksi:** sisipkan tiga paragraf (CI sudah terisi).

> Untuk memisahkan penyebab penurunan A5, dijalankan satu varian tambahan, A6, yaitu fusi AMFM pada label *one-hot* tanpa CM-LDS. A6 dijalankan setelah hasil A5 diketahui, sehingga diperlakukan sebagai analisis diagnostik, bukan varian yang dirancang sejak awal. Protokolnya sama dengan A0 sampai A5: lima *fold*, satu *seed* (42), 100 epoch, tanpa validasi.

> Akurasi gabungan A6 adalah 0,794, sama dengan A2 (0,794), dengan QWK 0,780 dibandingkan 0,779. Macro-F1 A6 (0,688) sedikit lebih tinggi daripada A2 (0,673), tetapi selisih 0,015 berada jauh di dalam lebar interval kepercayaan varian lain. Selisih akurasi A6 terhadap A2 adalah +0,0 poin dengan interval [−1,9; +2,0], sehingga fusi AMFM pada label *one-hot* tidak menunjukkan perubahan yang berarti. Terhadap A5, A6 lebih tinggi 3,4 poin akurasi [+1,5; +5,4] dan 0,035 QWK [+0,013; +0,056], dan kedua interval itu tidak memuat nol. Selisih macro-F1 (+0,034) intervalnya masih memuat nol [−0,010; +0,080].

> Pola condong ke kelas ringan juga berbeda. Jumlah citra Level 1 yang diprediksi sebagai Level 0 adalah 105 pada A6, mendekati A4 (110) dan jauh lebih sedikit daripada A5 (153). Temuan ini sejalan dengan dugaan bahwa penurunan A5 berkaitan dengan kombinasi fusi AMFM dan CM-LDS, bukan fusi AMFM sendiri. Tanpa AMFM, CM-LDS tidak menurunkan akurasi (A4 terhadap A3: −0,8 poin, [−2,6; +0,8]). Interaksi ini belum teruji secara formal, karena rancangan percobaan bukan faktorial, hanya satu *seed* yang dijalankan, dan tidak ada koreksi perbandingan ganda.

**Catatan:** interval A6 − A5 tidak memuat nol, jadi kalimat di atas sudah mengikuti hasil. Pertahankan frasa "dugaan" dan "belum teruji secara formal". A5 punya kriteria sukses yang ditetapkan sebelum hasil dilihat, tetapi A6 tidak, dan selisih ini dihitung setelah A5 dan A6 diketahui. Bacalah sebagai petunjuk, bukan bukti.

### B8. Subbab 4.4 (Level 3): tabel *recall* per fold

**Lokasi:** tabel tanpa judul yang berkolom Fold, A3, A4 (isinya 1/4, 1/4 dan seterusnya, Total 6/19 dan 5/19). Paragraf di atasnya dimulai "Recall level 3 tertahan di 5 sampai 6 dari 19 citra pada semua varian".

**Aksi:** tambah kolom A6*. Kalimat "5 sampai 6 dari 19 citra pada semua varian" tetap benar (A6 = 6/19).

| Fold | A6* |
|---|---|
| 0 | 2/4 |
| 1 | 2/4 |
| 2 | 1/2 |
| 3 | 0/2 |
| 4 | 1/7 |
| Total | 6/19 |

### B9. Caption Gambar 4. 5 (hanya bila Anda membuat ulang gambarnya)

**Lokasi:** "Gambar 4. 4 Confusion matrix pooled varian A0 sampai A5..." di akhir 4.4 (di Daftar Gambar tertulis Gambar 4. 5).

**Aksi:** hanya bila Anda mengganti gambar dengan versi yang memuat A6. Caption menjadi "...varian A0 sampai A6...". Ubah juga entri di Daftar Gambar (muncul dua kali di naskah). Kalau gambar tidak diubah, jangan ubah caption.

*Matriks konfusi A6 yang saya hitung dari lima fold:*

| Asli \ Prediksi | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| L0 | 422 | 63 | 2 | 0 |
| L1 | 105 | 430 | 41 | 0 |
| L2 | 1 | 19 | 98 | 4 |
| L3 | 0 | 3 | 10 | 6 |

### B10. Subbab 4.5: paragraf batasan

**Lokasi:** paragraf terakhir sebelum 4.7, yang dimulai "Hasil di atas perlu dibaca dengan beberapa batasan, Pelatihan memakai satu seed (42)...".

**Aksi:** sisipkan dua kalimat setelah "CM-LDS hanya diuji pada λ = 0,5."

**Ketik:**
> A5 dan A6 dijalankan pasca-hoc setelah A0 sampai A4 selesai, sehingga ada risiko bias analisis retrospektif; risiko ini dikurangi pada A5 dengan kriteria keberhasilan yang ditetapkan sebelum hasil dilihat, sedangkan A6 tidak punya kriteria semacam itu dan dibaca sebagai diagnostik. Dugaan tentang interaksi AMFM dan CM-LDS dibaca dari tiga varian (A4, A5, A6) dengan rancangan yang bukan faktorial dan satu *seed*, sehingga hanya berupa dugaan.

### B11. Subbab 4.7, Tabel capaian: baris 3

**Lokasi:** tabel "Tabel 4. 4 Capaian penelitian terhadap tujuan" (di Daftar Tabel tertulis Tabel 4. 6), baris "3. Pelunakan label (count, CM-LDS) dan fusi AMFM".

**Aksi:** ganti sel "Capaian" dengan:

> Tercapai sebagai hasil negatif: tidak ada peningkatan terukur untuk LDS-count dan CM-LDS, dan AMFM yang digabung dengan CM-LDS menurunkan akurasi terhadap A2, A3, dan A4. Pada label *one-hot* (A6), AMFM setara A2.

---

## Bagian C. Bab V

### C1. Butir kesimpulan ketiga

**Lokasi:** butir yang dimulai "Penerapan teknik pelunakan label (label smoothing) dan fusi fitur AMFM tidak memberikan peningkatan kinerja yang signifikan...", di akhir butir, setelah kalimat "...hipotesis dasar pelunakan berbasis morfologi."

**Aksi:** tambah dua kalimat.

**Ketik:**
> Varian diagnostik A6 menunjukkan bahwa fusi AMFM pada label *one-hot* tidak memberi peningkatan (A6 setara A2). Penurunan pada A5 tampak terkait dengan kombinasi fusi AMFM dan CM-LDS, sebuah dugaan yang perlu diuji dengan beberapa *seed* sebelum dijadikan klaim.

### C2. Saran 5.2

**Lokasi:** daftar saran, setelah butir "Pengujian dengan Pengacakan Berulang (Multiple Seeds)".

**Aksi:** tambah satu butir.

**Ketik:**
> **Pengujian Interaksi AMFM dan CM-LDS.** Rancangan ablasi pada penelitian ini bukan faktorial, sehingga interaksi antara fusi AMFM dan CM-LDS hanya dapat diduga dari tiga varian (A4, A5, dan A6). Disarankan menguji kombinasi keduanya pada beberapa *seed* atau dengan rancangan faktorial penuh untuk memisahkan efek masing-masing.

### C3. Kalimat yang tidak perlu diubah

- Butir 1 ("varian A2 hingga A5"): tetap benar, A6 bukan varian utama.
- Kalimat "Akurasi gabungan dari keenam varian model berada pada rentang 76,0% hingga 79,4%": tetap benar, A6 = 79,4%.

---

## Bagian D. Bagian lain

### D1. Lampiran 1

**Lokasi:** "Lampiran 1. Daftar berkas hasil per run ... pada folder eksperimen exp01, exp01-lam0.5, expa1, expa2-lam0.5, dan expa5 di Google Drive."

**Aksi:** tambah `exp01-a6` ke daftar.

### D2. Bab I, Novelty butir 2

**Lokasi:** Subbab 1.6 Novelty, butir "Ablasi bertingkat enam varian pada protokol bersih...".

**Aksi:** ganti "enam varian" dengan "enam varian utama dan satu varian diagnostik".

### D3. Abstrak (opsional)

Abstrak menyebut "pengujian ablasi bertingkat (A0–A5)". Karena A6 hanya diagnostik, **boleh dibiarkan**. Kalau mau menyebutnya, tambah satu kalimat di Abstrak dan padanannya di Abstract:

> Varian diagnostik A6 menunjukkan bahwa fusi AMFM pada label *one-hot* tidak mengubah akurasi.

> A diagnostic variant (A6) shows that AMFM fusion on one-hot labels does not change accuracy.

---

## Temuan lain di naskah (bukan A6, tapi sebaiknya diperbaiki)

Saya temukan saat membaca. Tidak saya ubah.

| Lokasi | Masalah |
|---|---|
| 3.2.4 | "membandingkan A6 dengan A6" (sudah tercakup di A4 di atas) |
| 4.3.3 | "eksploari" (eksplorasi), "A%" (A5) |
| 4.3.1 | "Namum" (Namun) |
| 4.4 | "diprekdisi" (diprediksi), "a4" (A4), "68.4%" (68,4%), "A3 , hampir", "bersebalahan" |
| 4.5 | "enchancement" (enhancement) |
| Penomoran | Ada dua "Gambar 4. 2", tiga "Gambar 4. 3", dan dua "Tabel 4. 4" di isi dokumen, sementara Daftar Gambar/Tabel mencantumkan nomor lain. Tabel *recall* Level 3 per fold di 4.4 tidak punya judul. Subbab 4.5 langsung dilanjutkan 4.7 (tidak ada 4.6). Periksa sebelum cetak. |
| Daftar Pustaka | Entri [18]: "Ghosal, t." (huruf kecil) harus "T." |

---

## Daftar periksa

- [x] CI A6 sudah dihitung, dan angka A0–A5 cocok dengan Tabel 4.2 dan 4.4 yang ada (hasil: `hasil_a6_ci/`)
- [ ] A1 sampai A4 (Bab III)
- [ ] B1 sampai B8 (Bab IV)
- [ ] B9 hanya bila gambar dibuat ulang
- [ ] B10, B11
- [ ] C1, C2 (Bab V)
- [ ] D1, D2
- [ ] Daftar Isi, Daftar Tabel, Daftar Gambar diperbarui (perbarui *field*, F9 di Word)
