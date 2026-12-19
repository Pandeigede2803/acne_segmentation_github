# BAB IV HASIL PENELITIAN DAN PEMBAHASAN

Bab ini memaparkan hasil eksperimen pada ACNE04-v2 mengikuti protokol yang sudah dijelaskan di Bab III. Urutannya sebagai berikut: hasil penyetelan awal pada fold 0 (4.1), hasil gabungan *out-of-fold* untuk keenam varian (4.2), pembahasan sumbangan tiap komponen (4.3), analisis Level 3 dan pola kesalahan (4.4), perbandingan dengan penelitian terdahulu (4.5), dan capaian terhadap tujuan penelitian (4.6). Semua angka dihitung dari prediksi uji kelima fold yang digabung (1.204 citra, *seed* 42). Interval kepercayaan 95% diperoleh dari *bootstrap* per grup duplikat sebanyak 2.000 kali.

## 4.1 Hasil Penyetelan Awal

Sebelum menjalankan kelima fold, penulis melakukan penyetelan awal pada fold 0. Data latih fold ini dibagi lagi menjadi 807 citra latih dan 139 citra validasi, sedangkan 258 citra uji dibiarkan tidak tersentuh. Tujuannya sederhana, yaitu melihat apakah nilai λ pada CM-LDS perlu diubah. Hasilnya ada pada Tabel 4. 1.

**Tabel 4. 1 Hasil penyetelan awal pada fold 0 (validasi dalam, 139 citra)**

| Setelan | Akurasi | Macro-F1 | QWK |
|---|---|---|---|
| A3 (LDS-count) | 0,791 | 0,827 | 0,781 |
| A4, λ = 0,5 | 0,763 | 0,802 | 0,758 |
| A4, λ = 1,5 | 0,748 | 0,794 | 0,742 |
| A0 (*one-hot*) | 0,770 | 0,724 | 0,743 |

Selisih antar-setelan sangat tipis. Dengan validasi sekecil 139 citra, selisih sebesar itu masih wajar terjadi karena fluktuasi biasa. Menaikkan λ dari 0,5 ke 1,5 juga tidak membuat hasil membaik (akurasi turun dari 0,763 ke 0,748), jadi λ = 1,5 tidak dilanjutkan ke evaluasi lima fold dan λ = 0,5 dipertahankan sebagai setelan akhir. Hasil penyetelan ini tidak dipakai untuk memilih model pada ablasi di 4.2, dan fold uji tidak dibuka sama sekali selama penyetelan.

## 4.2 Hasil Gabungan Seluruh Varian

Tabel 4. 2 dan Gambar 4. 1 menyajikan hasil gabungan 1.204 citra untuk varian A0 sampai A5. Akurasi semua varian berada di rentang 76,0% sampai 79,4%, dan interval kepercayaannya saling bertumpang tindih. A2 (segmentasi dan penghitungan dengan label *one-hot*) tertinggi dengan 79,4%, lalu disusul A3 (79,0%), A1 (78,6%), A4 (78,2%), A0 (76,7%), dan A5 (76,0%).

**Tabel 4. 2 Hasil gabungan (1.204 citra, seed 42, CI 95% *bootstrap* per grup duplikat)**

| Varian | Akurasi | Macro-F1 | QWK | Akurasi ±1 | Recall Level 3 |
|---|---|---|---|---|---|
| A0 | 0,767 [0,742–0,791] | 0,658 [0,589–0,716] | 0,758 [0,726–0,786] | 0,997 | 5/19 |
| A1 | 0,786 [0,761–0,809] | 0,681 [0,615–0,740] | 0,771 [0,739–0,799] | 0,995 | 6/19 |
| A2 | 0,794 [0,769–0,817] | 0,673 [0,606–0,732] | 0,779 [0,749–0,806] | 0,997 | 5/19 |
| A3 | 0,790 [0,766–0,813] | 0,672 [0,605–0,727] | 0,765 [0,733–0,793] | 0,996 | 6/19 |
| A4 | 0,782 [0,756–0,804] | 0,666 [0,596–0,725] | 0,758 [0,726–0,786] | 0,995 | 5/19 |
| A5 | 0,760 [0,735–0,784] | 0,653 [0,588–0,710] | 0,745 [0,713–0,775] | 0,993 | 6/19 |

![Gambar 4. 1](Gambar_4_1_Akurasi_Pooled.png)

**Gambar 4. 1 Akurasi gabungan seluruh varian dengan CI 95%**

Akurasi ±1 berada di angka 0,993 sampai 0,997 pada semua varian. Artinya, hampir semua citra yang salah diprediksi hanya meleset satu tingkat keparahan. Perbedaan antar-varian pada Gambar 4. 1 terlihat kecil, jadi pada 4.3 perbedaan itu diuji secara berpasangan.

Tabel 4. 3 merinci *recall* per kelas, kualitas segmentasi, dan galat penghitungan. Dice, IoU, dan MAE penghitungan tidak berlaku untuk A0 karena varian ini tidak punya cabang segmentasi maupun penghitungan. MAE juga tidak berlaku untuk A1 karena cabang penghitungannya tidak dilatih.

**Tabel 4. 3 Recall per kelas, segmentasi, dan penghitungan**

| Varian | Recall L0 | Recall L1 | Recall L2 | Dice / IoU | MAE count (L0–L2) |
|---|---|---|---|---|---|
| A0 | 0,869 | 0,696 | 0,770 | tidak berlaku | tidak berlaku |
| A1 | 0,856 | 0,743 | 0,779 | 0,450 / 0,305 | tidak berlaku |
| A2 | 0,834 | 0,783 | 0,770 | 0,453 / 0,307 | 2,86 |
| A3 | 0,846 | 0,792 | 0,631 | 0,453 / 0,307 | 3,10 |
| A4 | 0,858 | 0,752 | 0,697 | 0,453 / 0,306 | 3,16 |
| A5 | 0,899 | 0,665 | 0,721 | 0,454 / 0,308 | 3,25 |

Dice berada di sekitar 0,45 pada semua varian yang punya cabang segmentasi, dan nilainya hampir tidak bergerak antar-varian. Perlu diingat bahwa Dice ini diukur terhadap mask turunan lingkaran anotasi (3.2.1). Jadi angka tersebut hanya menunjukkan seberapa cocok keluaran model dengan sinyal bantu itu, bukan seberapa akurat segmentasinya secara klinis. Untuk penghitungan, MAE terendah dicapai A2 (2,86 lesi) dan sedikit naik pada A3, A4, dan A5.

## 4.3 Pembahasan Ablasi

Selisih antar-varian dihitung berpasangan dari sampel *bootstrap* yang sama (Tabel 4. 4 dan Gambar 4. 2). Sebuah selisih dianggap bermakna kalau intervalnya tidak memuat nol.

**Tabel 4. 4 Selisih berpasangan akurasi, macro-F1, dan QWK (CI 95%)**

| Pasangan | Akurasi | Macro-F1 | QWK |
|---|---|---|---|
| A1 − A0 (segmentasi) | +0,019 [+0,000, +0,039] | +0,024 [−0,005, +0,064] | +0,013 [−0,007, +0,032] |
| A2 − A1 (penghitungan → klasifikasi) | +0,008 [−0,013, +0,030] | −0,008 [−0,052, +0,031] | +0,008 [−0,015, +0,030] |
| A2 − A0 (gabungan) | +0,027 [+0,005, +0,049] | +0,016 [−0,012, +0,046] | +0,021 [−0,003, +0,044] |
| A3 − A2 (LDS-count) | −0,004 [−0,023, +0,015] | −0,002 [−0,037, +0,040] | −0,014 [−0,036, +0,007] |
| A4 − A3 (CM-LDS) | −0,008 [−0,026, +0,008] | −0,006 [−0,046, +0,029] | −0,008 [−0,027, +0,010] |
| A5 − A4 (AMFM) | −0,022 [−0,043, +0,001] | −0,012 [−0,048, +0,032] | −0,012 [−0,037, +0,011] |

![Gambar 4. 2](Gambar_4_2_Selisih_Berpasangan.png)

**Gambar 4. 2 Selisih akurasi berpasangan pada data gabungan (titik merah = interval tidak memuat nol)**

### 4.3.1 Segmentasi dan Penghitungan Lesi (A0, A1, A2)

Menambahkan cabang segmentasi (A1 terhadap A0) menaikkan akurasi sebesar 1,9 poin dengan interval [+0,0; +3,9]. Menambahkan cabang penghitungan lalu menyalurkan keluarannya ke pengklasifikasi (A2 terhadap A1) menambah 0,8 poin lagi, dengan interval [−1,3; +3,0]. Kalau keduanya digabung (A2 terhadap A0), akurasi naik 2,7 poin [+0,5; +4,9]. Pada rangkaian langkah di Tabel 4. 4, hanya selisih inilah yang intervalnya tidak memuat nol. Macro-F1 (+1,6 poin) dan QWK (+2,1 poin) memang bergerak ke arah yang sama, tetapi intervalnya masih memuat nol.

Ada tiga catatan penting dari temuan ini.

1. **Sumbangan tiap komponen belum bisa dipisahkan secara statistik.** Sekitar 70% kenaikan dari A0 ke A2 sebenarnya sudah muncul di A1. Namun, batas bawah selisih A1 terhadap A0 tepat 0,0, dan selisih A2 terhadap A1 memuat nol. Karena itu, kesimpulan bahwa segmentasi menyumbang sebagian besar kenaikan hanya bisa dibaca sebagai petunjuk arah.
2. **Kenaikannya tidak merata di semua fold (Tabel 4. 5).** A2 lebih baik daripada A0 pada empat fold, tetapi turun 3,1 poin pada fold 0. Lonjakan A2 terhadap A1 juga sebagian besar datang dari fold 2 (+6,0 poin). Variasi antar-fold pada satu varian yang sama bisa mencapai sekitar 6 poin, lebih besar daripada selisih gabungan sebesar 2,7 poin.
3. **Penjelasan mekanismenya masih dugaan.** Dice hanya sekitar 0,45 dan mask berasal dari lingkaran anotasi. Dengan kondisi itu, kenaikan akurasi lebih masuk akal dipahami sebagai efek regularisasi dari tugas bantu, bukan bukti bahwa model benar-benar menemukan lesi dengan tepat. Dugaan ini tidak diuji langsung dalam penelitian ini.

**Tabel 4. 5 Akurasi uji per fold (%)**

| Fold | n uji | A0 | A1 | A2 | A3 | A4 | A5 |
|---|---|---|---|---|---|---|---|
| 0 | 258 | 80,6 | 79,5 | 77,5 | 76,4 | 79,1 | 74,0 |
| 1 | 257 | 76,7 | 82,5 | 82,9 | 81,3 | 83,3 | 81,7 |
| 2 | 233 | 74,7 | 75,1 | 81,1 | 83,3 | 79,0 | 73,4 |
| 3 | 226 | 73,0 | 75,2 | 75,7 | 77,0 | 74,3 | 73,9 |
| 4 | 230 | 77,8 | 80,0 | 79,6 | 77,0 | 74,3 | 76,5 |
| Rata-rata | | 76,6 | 78,5 | 79,3 | 79,0 | 78,0 | 75,9 |

Rata-rata per fold tidak persis sama dengan akurasi gabungan karena ukuran tiap fold berbeda. Pada hampir semua varian, fold 1 dan 2 cenderung lebih mudah daripada fold 3 dan 4. Karena hanya satu *seed* yang dijalankan, variasi acak akibat proses pelatihan tidak bisa diukur. Dengan begitu, selisih 2 sampai 3 poin belum bisa dipastikan stabil.

### 4.3.2 Pelunakan Label (A3, A4)

Mengganti label *one-hot* dengan distribusi berbasis jumlah lesi (A3 terhadap A2) tidak meningkatkan kinerja. Akurasinya justru turun 0,4 poin, dengan interval [−2,3; +1,5]. CM-LDS (A4 terhadap A3) juga tidak lebih baik: semua selisihnya memuat nol, dan *recall* Level 3 turun dari 6/19 menjadi 5/19. Jika dilihat per fold, A4 unggul di dua fold dan kalah di tiga fold, dengan arah selisih yang berbalik-balik. Pola seperti ini cocok dengan dua model yang secara statistik setara. Setelah 29 citra `dup_label_conflict` dikeluarkan (n = 1.175), akurasi A3 menjadi 0,794 dan A4 0,784, sehingga kesimpulannya tidak berubah.

Ada dua hal yang membatasi tafsir ini. Pertama, pada λ = 0,5 target CM-LDS hanya bergeser rata-rata 0,023 dari target LDS-count (selisih maksimum 0,128), dan kelas dengan probabilitas tertinggi tidak berubah pada satu citra pun (0,0%). Dengan kata lain, gagasan modulasi morfologi baru diuji pada setelan yang sangat konservatif. Kedua, penyetelan awal dengan λ = 1,5 (Tabel 4. 1) tidak menunjukkan perbaikan. Mencoba λ yang lebih besar pada lima fold setelah melihat hasil uji akan sama saja dengan memilih hiperparameter dari data uji, jadi hal itu tidak dilakukan. Kesimpulan yang bisa ditarik pun terbatas: pelunakan berbasis morfologi belum terbukti memberi nilai tambah pada konfigurasi ini, tetapi itu tidak berarti gagasannya keliru.

Ada pula pola pada A4 terhadap A3: *recall* Level 2 naik (0,631 menjadi 0,697), *recall* Level 1 turun (0,792 menjadi 0,752), dan kesalahan L1 ke L2 bertambah dari 24 menjadi 33 citra. Pola ini hanya petunjuk, karena interval per kelasnya saling bertumpang tindih.

### 4.3.3 Fusi AMFM (A5)

A5 dijalankan sebagai eksplorasi tambahan setelah A0 sampai A4 selesai. Kriteria keberhasilannya sudah ditetapkan sebelum hasil dilihat: fusi dianggap efektif hanya jika akurasi dan QWK naik, dan interval akurasinya berada di atas nol. Kriteria ini tidak terpenuhi. A5 lebih rendah daripada A4 (−2,2 poin, [−4,3; +0,1]), A3 (−3,0 poin, [−5,1; −0,8]), dan A2 (−3,4 poin, [−5,8; −1,0]). Terhadap A2, QWK A5 juga turun 0,034 dengan interval [−0,059; −0,007].

*Recall* Level 0 memang naik (0,858 pada A4 menjadi 0,899), tetapi *recall* Level 1 turun (0,752 menjadi 0,665). Sebanyak 153 citra Level 1 diprediksi sebagai Level 0, dibandingkan 110 citra pada A4. Fusi ini tampaknya membuat model lebih condong ke kelas yang lebih ringan. Penelitian ini tidak memakai koreksi perbandingan ganda. Untuk hasil negatif seperti A5, hal itu tidak jadi masalah, sebab koreksi hanya akan membuat ambang kemaknaan makin ketat dan kesimpulannya tetap sama. Sebaliknya, hasil positif pada kondisi yang sama perlu dibaca dengan ekstra hati-hati.

## 4.4 Level 3 dan Analisis Kesalahan

**Level 3.** *Recall* Level 3 berhenti pada 5 sampai 6 dari 19 citra pada semua varian (Tabel 4. 2). Interval Wilson [14] untuk 5/19 adalah 0,118 sampai 0,488, sehingga perbedaan antar-varian tidak bisa dibedakan dari kebetulan. Pada A3 dan A4, masing-masing 68,4% dan 73,7% citra Level 3 diprediksi punya kurang dari 51 lesi. Artinya, *counting head* cenderung menaksir terlalu rendah pada kasus yang paling parah. Selisih A3 dan A4 pada Level 3 hanya satu citra, yaitu di fold 2 (Tabel 4. 6).

**Tabel 4. 6 Recall Level 3 per fold (benar/total)**

| Fold | A3 | A4 |
|---|---|---|
| 0 | 1/4 | 1/4 |
| 1 | 2/4 | 2/4 |
| 2 | 2/2 | 1/2 |
| 3 | 0/2 | 0/2 |
| 4 | 1/7 | 1/7 |
| Total | 6/19 | 5/19 |

Jumlah citra Level 3 per fold sangat tidak seimbang (4, 4, 2, 2, dan 7), sehingga metrik per fold untuk kelas ini mudah sekali berubah. Inilah alasan evaluasi memakai gabungan *out-of-fold*. Meski begitu, gabungan hanya menghasilkan 19 sampel, dan jumlah itu tetap terlalu kecil untuk menarik kesimpulan yang kuat tentang Level 3.

**Pola kesalahan.** Gambar 4. 3 menampilkan matriks konfusi A3 dan A4. Pada A3, hampir semua kesalahan jatuh ke kelas yang bersebelahan. Kesalahan terbanyak ada di batas Level 0 dan Level 1: 75 citra L0 diprediksi L1, dan 96 citra L1 diprediksi L0. A4 menunjukkan pola serupa (68 dan 110 citra), begitu juga A0 (63 dan 126 citra). Batas ini adalah ambang ≤ 5 lesi, tempat selisih satu atau dua lesi saja sudah cukup memindahkan citra ke kelas lain. Jadi wajar kalau kesalahan menumpuk di sini, dan hal ini sejalan dengan tingginya akurasi ±1.

![Gambar 4. 3](Gambar_4_3_Confusion_A3_A4.png)

**Gambar 4. 3 Matriks konfusi gabungan A3 dan A4 (baris = label asli; jumlah dan persentase per baris)**

Pada Level 3, citra yang salah diklasifikasi sebagian besar jatuh ke Level 2 (8 citra pada A3 dan 9 pada A4), sedangkan 5 citra pada kedua varian jatuh ke Level 1. Kesalahan dari Level 3 ke Level 1 melompati satu tingkat, dan inilah yang membuat akurasi ±1 tidak mencapai 1,000.

## 4.5 Perbandingan dengan Penelitian Terdahulu

Akurasi penelitian ini (76,0% sampai 79,4%) lebih rendah daripada angka yang dilaporkan penelitian berbasis lima fold pada ACNE04, yaitu 83,70% (Wu dkk., 2019), 84,11% (Prokhorov & Kalinin, 2024), serta 84,52% dan 86,06% (Lin dkk., 2022; 2023) (lihat Tabel 2. 1). Angka-angka itu tidak bisa dibandingkan begitu saja, karena protokolnya berbeda dalam beberapa hal:

1. **Data.** Penelitian ini memakai 1.204 citra ACNE04-v2 yang sudah dibersihkan, bukan 1.457 citra ACNE04 asli.
2. **Duplikat.** Citra duplikat dan hampir kembar di sini ditempatkan dalam satu fold. Pada pembagian resmi, salinan citra bisa terpisah ke data latih dan data uji, sehingga angkanya berpeluang terlalu optimis.
3. **Praproses.** Tidak ada peningkatan kualitas citra (*enhancement*).
4. **Pemilihan model.** Evaluasi memakai epoch terakhir, tanpa mencari *checkpoint* terbaik pada data uji.
5. **Pelaporan.** Akurasi dihitung dari gabungan prediksi lima fold, bukan dari rata-rata per fold.

Selisih sekitar 5 sampai 7 poin ini belum bisa dikaitkan dengan satu penyebab saja. Protokol yang lebih ketat hanyalah salah satu kemungkinan. Beberapa publikasi lain di Tabel 2. 1 memakai *hold-out* atau subset dengan ukuran berbeda, sehingga makin sulit dibandingkan. Karena itu, penelitian ini tidak mengklaim lebih unggul dalam hal akurasi. Kontribusinya ada pada tiga hal: protokol evaluasi yang transparan, estimasi ketidakpastian, dan pengukuran sumbangan tiap komponen secara terpisah.

Hasil di atas perlu dibaca dengan beberapa batasan. Pelatihan memakai satu *seed* (42) dan tanpa koreksi perbandingan ganda, sehingga selisih A2 − A0 (+2,7 poin) belum terbukti stabil. Target segmentasi diturunkan dari lingkaran dan warna (Dice ≈ 0,45), sehingga efek segmentasi dibaca sebagai tugas bantu dan bukan klaim kualitas mask. Level 3 hanya terdiri dari 19 citra dengan jumlah lesi yang tersensor, sehingga kesimpulan untuk kelas paling parah sangat lemah. Penelitian ini juga memakai satu dataset tanpa validasi eksternal maupun klinis, dan CM-LDS hanya diuji pada λ = 0,5.

## 4.6 Capaian Penelitian Tesis

Tabel 4. 7 membandingkan capaian penelitian dengan empat tujuan yang dirumuskan di Bab I.

**Tabel 4. 7 Capaian penelitian terhadap tujuan**

| Tujuan | Capaian |
|---|---|
| 1. Membangun kerangka kerja hibrida multi-task | Tercapai: satu jaringan ResNet-50 dengan atensi spasial dan *decoder* *dilated* menghasilkan mask, jumlah lesi, dan kelas Hayashi (A2 sampai A5). Kualitas mask terbatas karena target turunan lingkaran (Dice ≈ 0,45) |
| 2. Mengukur kontribusi segmentasi dan penghitungan | Tercapai: gabungan keduanya menaikkan akurasi 2,7 poin [+0,5; +4,9]; pemisahan per komponen hanya berupa arah |
| 3. Menguji pelunakan label (LDS-count, CM-LDS) dan fusi AMFM | Tercapai sebagai hasil negatif: tidak ada peningkatan terukur dari LDS-count dan CM-LDS, dan AMFM menurunkan akurasi terhadap A2, A3, dan A4 |
| 4. Audit data, protokol bebas kebocoran, dan evaluasi ketat | Tercapai: paket data 1.204 citra, grup duplikat dalam satu fold, penanda sensor Level 3 dan label bertentangan, serta skrip evaluasi gabungan dengan *bootstrap* berpasangan |

Luaran publikasi: [daftar publikasi ilmiah yang dihasilkan dari penelitian ini].

---

## Catatan untuk penulis (hapus sebelum dimasukkan ke tesis)

**Sumber angka.** Tabel 4. 2 sampai 4. 5 diambil dari `Laporan_Training_A0_A5.docx` (yang bersumber dari `pooled_results.json`) dan draf `Laporan_Tesis_ACNE04_baru.docx`. Matriks konfusi A3 dan A4, *recall* Level 3 per fold, dan angka 68,4%/73,7% diambil dari `LAPORAN_TRAINING_A3_A4.md`. Saya tidak punya akses ke `pooled_results.json` di Drive Anda, jadi tidak ada angka yang saya hitung ulang.

**Revisi bahasa (versi ini).** Hanya redaksi yang diubah (kalimat dipendekkan, istilah "pooled" diganti "gabungan", sebagian kalimat pasif dibuat lebih natural). Semua angka, tabel, dan kesimpulan sama dengan versi sebelumnya. Satu kalimat tambahan di 4.7 ("empat tujuan yang dirumuskan di Bab I") mengasumsikan Bab I memuat empat tujuan; cek kesesuaiannya.

**Yang belum bisa saya verifikasi:**

1. **Tabel 4. 1 (penyetelan fold 0)** disalin dari draf Anda. Cek ke log tuning (807 latih, 139 validasi). Bagian "A1, A2, A5 juga dituning dengan λ = 0,5" dari draf sengaja tidak saya muat.
2. **Draf lama menyebut "A2: 74% Level 3 diprediksi < 51" dan "A2: L0→L1 80 dan L1→L0 83 citra".** Saya tidak menemukan angka ini di sumber lain (yang terverifikasi hanya A3 68,4% dan A4 73,7%, dan A0 63/126). Karena itu 4.4 memakai angka A3, A4, dan A0. Ganti bila Anda mau memakai angka A2, setelah dicek ke `pooled_results.json`.
3. **Matriks konfusi A0, A1, A2, dan A5** tidak ada dalam bentuk angka di sumber yang saya baca, jadi Gambar 4. 3 hanya memuat A3 dan A4. Bila Anda ingin keenam matriks, ambil gambarnya dari `Laporan_Training_A0_A5.docx` (draf lama menyebutnya Gambar 4.5).
4. **Angka literatur di 4.5** (83,70; 84,11; 84,52; 86,06) berasal dari ringkasan di dokumen Anda dan belum dicocokkan ke makalah aslinya (sama seperti catatan di Bab II).
5. **"Hanya selisih ini yang intervalnya tidak memuat nol"** berlaku pada rangkaian langkah Tabel 4. 4. Di luar tabel itu, A3 − A0 = +0,023 [+0,001, +0,046] juga tidak memuat nol (dari draf lama), jadi jangan menulis "satu-satunya" tanpa batasan tersebut.
6. Angka **29 citra `dup_label_conflict`** dan **11,1% / 21,5% padding** berasal dari laporan Anda. Cek kembali bila hitungan duplikat di 3.1 direvisi.
7. **Padding pantulan (`reflect`)** sudah terkonfirmasi di laporan (paket v1); pernyataan ini juga ditulis di Bab III.

**Gambar yang dibuat:** Gambar 4. 1 (akurasi), 4. 2 (selisih berpasangan), dan 4. 3 (matriks konfusi A3 dan A4) dibuat dari angka di tabel dan belum saya buka untuk dicek tampilannya.
