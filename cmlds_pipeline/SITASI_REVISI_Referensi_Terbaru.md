# Revisi Sitasi: Pendamping Referensi Lama (batas 5 tahun)

Dokumen ini memuat usulan sisipan sitasi untuk Bab III dan IV. Nomor mengikuti `daftar_pustaka.md`. Kalimat "Sebelum" dikutip persis dari berkas bab, kalimat "Sesudah" adalah usulan.

**Peringatan.** Referensi \[17\]–\[21\] baru diverifikasi metadatanya (judul, penulis, tahun). Isi paper belum dibaca. Cek tiap klaim di bawah terhadap teks paper sebelum bab diubah. Kolom "Cek" menyebut apa yang perlu dicari.

Pola yang dipakai: referensi lama tetap jadi sumber metode, dan referensi 2021 ke atas ditaruh di sebelahnya sebagai bukti bahwa metode itu masih dipakai.

---

## 1. Dilated convolution — Bab III 3.2 (Decoder)

Lama: \[16\] Yu \& Koltun 2016. Pendamping: \[20\] Naveed dkk. 2024 (AD-Net).

**Sebelum**

> Dua blok pertama memakai konvolusi melebar (*dilated*, laju 2) dan dua blok berikutnya laju 1.

**Sesudah**

> Dua blok pertama memakai konvolusi melebar (*dilated*, laju 2) \[16\] dan dua blok berikutnya laju 1. *Dilated convolution* memperbesar *receptive field* tanpa menambah jumlah parameter, dan masih dipakai pada *skin lesion segmentation* \[20\].

**Cek:** AD-Net memakai blok *dilated convolution* dengan variasi *dilation rate* (dari hasil pencarian). Pastikan klaim "tanpa menambah parameter" tertulis di \[16\] atau \[20\].

---

## 2. Bootstrap — Bab III 3.3 (Ketidakpastian)

Lama: \[4\] Efron \& Tibshirani 1993. Pendamping: \[17\] El Jurdi dkk. 2023.

**Sebelum**

> Interval kepercayaan 95% dihitung dengan *bootstrap* persentil, 2.000 kali pengambilan ulang.

**Sesudah**

> Interval kepercayaan 95% dihitung dengan *bootstrap* persentil \[4\], 2.000 kali pengambilan ulang. Pelaporan *confidence interval* seperti ini juga dipakai pada *medical image segmentation* \[17\].

**Cek:** \[17\] membahas CI untuk segmentasi MRI otak dan menyebut bootstrap sebagai rujukan umum (dikutip dari hasil pencarian). Cari bagian mana yang membahas bootstrap sebelum menulis kalimat itu. Kalau \[17\] ternyata hanya membandingkan metode CI tanpa merekomendasikan *bootstrap*, ubah jadi "CI juga dilaporkan pada *medical image segmentation* \[17\]".

Bab IV yang menyebut *bootstrap* (Tabel 4.2 dan selisih berpasangan) cukup merujuk ke Bab III, tidak perlu mengulang sitasi.

---

## 3. Wilson interval — Bab III 3.3 dan Bab IV (Level 3)

Lama: \[14\] Wilson 1927. Pendamping: \[18\] Ting dkk. 2024, \[19\] Bowyer dkk. 2025.

**Sebelum (Bab III)**

> Untuk *recall* Level 3 (19 citra) dipakai interval Wilson, karena *bootstrap* kurang andal pada sampel sekecil itu.

**Sesudah (Bab III)**

> Untuk *recall* Level 3 (19 citra) dipakai interval Wilson \[14\], karena *bootstrap* kurang andal pada sampel sekecil itu. *Wilson interval* memiliki *coverage* yang lebih baik daripada pendekatan normal pada sampel kecil, dan masih dipakai pada evaluasi model terkini \[18\], \[19\].

**Sebelum (Bab IV, bagian Level 3)**

> Interval Wilson untuk 5/19 adalah 0,118 sampai 0,488, ...

**Sesudah (Bab IV)**

> Interval Wilson \[14\] untuk 5/19 adalah 0,118 sampai 0,488, ...

**Cek:**

- \[19\] menyatakan Wilson punya *coverage* lebih baik daripada pendekatan CLT pada sampel kecil (dari hasil pencarian). Cari kutipan itu di teksnya.
- \[18\] hanya contoh pemakaian pada benchmark (sekitar 4.425 pertanyaan). Cukup untuk klaim "masih dipakai", bukan klaim keunggulan metode.
- Bab III menulis bahwa *bootstrap* kurang andal pada sampel sekecil itu. \[19\] bisa menjadi dasar, tapi pastikan paper itu membahas *bootstrap*, bukan hanya CLT.

---

## 4. Quadratic weighted kappa — Bab III 3.3 (Metrik klasifikasi)

Lama: \[3\] Cohen 1968. Pendamping: \[21\] Zeng dkk. 2026.

**Sebelum (tabel metrik)**

> \| Klasifikasi \| akurasi, *macro*-F1, κ Cohen, *quadratic weighted kappa* (QWK), akurasi ±1 kelas, MAE ordinal, *recall* per kelas \|

**Sesudah** Tabel tidak diubah. Tambahkan satu kalimat di bawah tabel:

> QWK \[3\] memberi bobot kuadrat pada selisih kelas, sehingga kesalahan antar-kelas yang berjauhan dihitung lebih berat. QWK juga dipakai untuk menilai *acne severity grading* pada ACNE04 \[21\].

**Cek:** \[21\] menurut hasil pencarian memakai QWK dan menyebut varian kuadrat paling memberi penghargaan paling besar pada prediksi kelas yang bersebelahan. Pastikan paper itu memang memakai ACNE04 dan QWK sebelum menulis kalimat di atas.

---

## 5. Pendamping untuk Wu 2019, Geng 2016, Hayashi 2008, He 2016

Tidak ada sisipan baru.

- **\[15\] Wu 2019:** sudah ditopang oleh \[6\] Gazeau 2024 (ACNE04 v2) dan \[12\] Prokhorov 2024. Di Bab II, tambahkan \[6\] dan \[12\] di sebelah \[15\] bila Wu dikutip untuk ACNE04.
- **\[7\] Geng 2016, \[8\] Hayashi 2008, \[9\] He 2016:** belum ada pengganti terbaru. Usulkan ke pembimbing agar dikecualikan dari batas 5 tahun dengan alasan: Hayashi adalah *grading criteria* klinis yang dipakai ACNE04, ResNet-50 adalah arsitektur yang dipakai langsung, dan Geng adalah sumber metode *label distribution learning* (LDL).

---

## 6. Ringkasan sisipan

| Lokasi | Sitasi lama | Sitasi baru |
| --- | --- | --- |
| Bab III 3.2, Decoder | \[16\] | \[20\] |
| Bab III 3.3, Ketidakpastian | \[4\] | \[17\] |
| Bab III 3.3, Interval Wilson | \[14\] | \[18\], \[19\] |
| Bab III 3.3, QWK | \[3\] | \[21\] |
| Bab IV, Level 3 | \[14\] | (cukup \[14\]) |

## 7. Catatan sebelum menyalin ke bab

1. Bab III dan IV saat ini **tidak memuat nomor sitasi** di kalimat-kalimat di atas, jadi sisipan ini juga memasang sitasi lama (\[3\], \[4\], \[14\], \[16\]).
2. Berkas `.docx` (Bab II, IV, V) harus disunting terpisah dari `.md`. Dokumen ini hanya mengubah teks.
3. Narasi Level 3 pada Bab II dan III masih menunggu revisi (lihat catatan memori "Level 3: revisi narasi tertunda"). Gabungkan perubahan sitasi ini dengan revisi tersebut.
4. Semua isian "Cek" dikerjakan sebelum sitasi baru benar-benar dipakai.
