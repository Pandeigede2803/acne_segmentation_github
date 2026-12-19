# BAB III METODOLOGI PENELITIAN

## 3.1 Metode Pengumpulan Data

Penelitian ini tidak mengumpulkan citra baru dari pasien. Data berasal dari dataset publik ACNE04 (Wu dkk., 2019) dalam versi ACNE04-v2 yang disempurnakan oleh Gazeau dkk. (2024). Subbab ini menguraikan sumber dan isi data, sebaran kelasnya, hasil audit yang dilakukan sebelum pelatihan, serta protokol yang dikunci berdasarkan temuan audit.

### 3.1.1 Sumber dan Isi Data

Data yang dipakai adalah ACNE04-v2, yang terdiri atas 1.204 citra wajah unik dan 32.443 anotasi lokasi lesi dalam berkas JSON resmi. Setiap anotasi berupa lingkaran pada posisi lesi. Label keparahan dan jumlah lesi per citra diambil dari berkas label resmi NNEW. Label pada seluruh 1.204 citra konsisten dengan ambang Hayashi (≤ 5, ≤ 20, ≤ 50, dan > 50 lesi), sehingga label NNEW dapat dipandang sebagai fungsi pasti dari jumlah lesi.

Sebaran sampel per kelas disajikan pada Tabel 3. 1. Sebarannya timpang: Level 1 dan Level 0 mencakup hampir 90% data, sedangkan Level 3 hanya 19 citra.

**Tabel 3. 1 Distribusi kelas ACNE04-v2 (1.204 citra)**

| Kelas Hayashi | Jumlah lesi | Jumlah citra | Proporsi |
|---|---|---|---|
| Level 0 (ringan) | sampai 5 | 487 | 40,5% |
| Level 1 (sedang) | 6 sampai 20 | 576 | 47,8% |
| Level 2 (berat) | 21 sampai 50 | 122 | 10,1% |
| Level 3 (sangat berat) | lebih dari 50 (tersensor) | 19 | 1,6% |

Pada Level 3, berkas NNEW hanya memberi kepastian bahwa jumlah lesi melebihi 50. Angka yang tercatat berbeda-beda antar-file fold pada rentang 51 sampai 65, sedangkan pada Level 0 sampai 2 angkanya identik di seluruh file. Karena itu jumlah lesi Level 3 diperlakukan sebagai data tersensor dengan batas bawah 51 (lihat 2.2.3).

Gambar 3. 2 memperlihatkan hal ini secara rinci. Pada panel (a), tiap citra Level 3 muncul pada lima berkas fold dan jumlah lesinya berubah-ubah dengan rentang 51 sampai 65; contohnya `levle3_133` tercatat 52 pada satu berkas dan 65 pada berkas lain. Hanya satu dari 19 citra (`levle3_104`) yang angkanya sama pada kelima berkas. Panel (b) menunjukkan bahwa pada Level 0, 1, dan 2 tidak ada satu pun citra yang hitungannya berbeda antar-berkas (0 dari 487, 576, dan 122 citra), sedangkan pada Level 3 terdapat 18 dari 19 citra. Karena angka Level 3 tidak konsisten antar-berkas, nilai tersebut tidak layak dipakai sebagai target regresi, dan hanya kepastian bahwa jumlahnya melebihi 50 yang dipertahankan.

![Gambar 3. 2](Gambar_3_2_Level3_Tersensor.png)

**Gambar 3. 2 Jumlah lesi Level 3 pada berkas NNEW: (a) nilai per citra pada lima berkas fold; (b) jumlah citra dengan hitungan berbeda antar-berkas menurut level**

### 3.1.2 Audit Data

Sebelum pelatihan, seluruh citra, label, jumlah lesi, dan anotasi diaudit. Temuan dan keputusan protokol yang diambil disajikan pada Tabel 3. 2.

**Tabel 3. 2 Temuan audit data dan keputusan protokol**

| No | Temuan audit | Keputusan protokol |
|---|---|---|
| 1 | Label NNEW konsisten dengan ambang Hayashi pada 1.204 dari 1.204 citra | Jumlah lesi (count) NNEW dipakai sebagai target penghitungan |
| 2 | Jumlah lesi Level 3 berbeda antar-file fold (rentang 51–65) pada 19 citra | Level 3 ditandai tersensor; target ≥ 51 dengan *hinge loss* |
| 3 | Jumlah lingkaran anotasi hanya sebagian memetakan ke label; median selisih dengan count NNEW adalah 13 | Target penghitungan memakai count NNEW, bukan jumlah lingkaran |
| 4 | Terdapat grup citra duplikat dan hampir kembar yang terpisah pada fold uji resmi NNEW | Satu grup duplikat ditempatkan pada satu fold; 77 citra berpindah dari fold resmi |
| 5 | Sebagian grup duplikat memuat label yang saling bertentangan | Citra ditandai `dup_label_conflict`; metrik dilaporkan dengan dan tanpa citra tersebut |
| 6 | 34 citra memiliki awalan nama berkas yang tidak sesuai label NNEW | Label NNEW dipakai, nama berkas diabaikan |
| 7 | Level 3 hanya 19 citra (4, 4, 2, 2, dan 7 per fold) | Evaluasi memakai gabungan prediksi *out-of-fold* (*pooled*) |
| 8 | 589 citra memiliki sedikitnya satu anotasi yang jatuh ke mask lingkaran (rata-rata rasio 0,067) | Mask dilaporkan sebagai turunan lingkaran anotasi, bukan anotasi piksel dokter |

Temuan nomor 4 berarti pembagian fold resmi NNEW tidak dapat dipakai apa adanya karena citra yang sama atau hampir sama dapat jatuh ke fold latih dan fold uji sekaligus. Pembagian lima fold pada penelitian ini diturunkan dari fold resmi NNEW yang dibatasi pada 1.204 citra, kemudian dikoreksi agar setiap grup duplikat berada pada satu fold. Duplikat persis dideteksi dari *hash* piksel, sedangkan citra hampir kembar dari *difference hash* (dHash) dengan jarak Hamming ≤ 2. Sebaran citra per fold dan per kelas setelah koreksi ditunjukkan pada Tabel 3. 3.

Contoh citra duplikat ditunjukkan pada Gambar 3. 1. Pada panel (a), dua citra identik berlabel Level 1 ditempatkan pada fold resmi yang berbeda (fold 0 dan fold 4), sehingga satu citra dapat menjadi data latih sementara salinannya menjadi data uji. Pada panel (b), dua citra yang identik secara piksel diberi label berbeda (Level 1 dan Level 2), yang menunjukkan adanya konflik anotasi pada data sumber.

![Gambar 3. 1](Gambar_3_1_Contoh_Duplikat.png)

**Gambar 3. 1 Contoh citra duplikat pada ACNE04-v2 (potongan area pipi): (a) label sama pada fold resmi berbeda; (b) citra identik dengan label berbeda**

**Tabel 3. 3 Sebaran citra per fold dan kelas**

| Fold | Level 0 | Level 1 | Level 2 | Level 3 | Total |
|---|---|---|---|---|---|
| 0 | 98 | 125 | 31 | 4 | 258 |
| 1 | 103 | 120 | 30 | 4 | 257 |
| 2 | 97 | 114 | 20 | 2 | 233 |
| 3 | 97 | 106 | 21 | 2 | 226 |
| 4 | 92 | 111 | 20 | 7 | 230 |

### 3.1.3 Protokol yang Dikunci

Berdasarkan hasil audit, protokol eksperimen dikunci sebelum pelatihan dimulai untuk menjaga konsistensi:

1. Resolusi masukan 512 × 512 dengan *letterbox*, dan tanpa peningkatan kualitas citra (*enhancement* dinonaktifkan).
2. Evaluasi lima fold dengan grup duplikat berada pada satu fold, dan prediksi *out-of-fold* digabung.
3. Jumlah lesi NNEW hanya menjadi target saat pelatihan. Saat inferensi hanya citra yang menjadi masukan.
4. Fold uji dibuka satu kali. Penyetelan hiperparameter hanya dilakukan pada pembagian dalam (*inner split*) dari data latih fold 0.
5. Augmentasi hanya dilakukan secara *online* pada data latih setelah pembagian fold.
6. Seluruh eksperimen memakai satu *seed* acak, yaitu 42.

---

## Catatan untuk penulis (hapus sebelum dimasukkan ke tesis)

**Ada ketidakkonsistenan angka duplikat yang harus Anda putuskan.** Itu sebabnya Tabel 3. 2 saya tulis tanpa menyebut jumlah grup duplikat.

| Sumber | Yang tertulis |
|---|---|
| `data/reports/audit.md` | 36 grup duplikat persis, 49 pasangan near-duplicate, 44 grup berukuran > 1, 12 grup berkonflik label |
| `README.md` dan `DOKUMENTASI.md` | "36 grup duplikat/near-duplicate terpisah di fold resmi", 8 pasang identik berlabel beda, 29 citra `dup_label_conflict` |

Angka-angkanya mengukur hal berbeda (grup lawan citra, persis lawan persis+near, terpisah di fold lawan seluruhnya), jadi belum tentu salah, tetapi tidak bisa dirangkai menjadi satu kalimat tanpa dicek ke `manifest.csv` (kolom `group_id`, `dup_label_conflict`). Kalimat novelty 1.6 yang saya tulis sebelumnya ("36 grup duplikat persis dan 49 pasangan hampir kembar, dengan 12 grup berlabel bertentangan") memakai `audit.md`. Setelah Anda cek, samakan angkanya di 1.6 dan di sini.

Hal lain yang perlu dicek:

1. **Versi padding.** Ada dua folder laporan: `reports/` dan `reports_v2pad/`. Yang kedua memakai padding warna konstan, dan 104 citra memiliki padding > 25% luas kanvas. Pastikan paket yang dipakai pada model akhir yang mana, lalu cocokkan angka audit dan bagian "letterbox" di 3.2.1. Protokol menyebut *letterbox* tanpa menyebut jenis padding.
2. **Keputusan nomor 5 dan 6 di Tabel 3. 2** (metrik dengan dan tanpa citra konflik, label NNEW dipakai) saya ambil dari `README.md`. Pastikan analisis "tanpa citra konflik" benar-benar dijalankan, kalau tidak, hapus kalimatnya.
3. **Fold override.** `audit.md` mencatat status fold: 1.121 resmi, 77 dipindah karena grup, 4 *overlap* diselesaikan, 2 tanpa fold ditetapkan. `protocol.json` menulis "5 citra tumpang tindih". Angka 4 dan 5 mungkin beda satuan (grup lawan citra). Jika ingin disebut, pakai satu sumber.
4. **Tabel 3. 3** diambil dari `audit.md` versi `reports/`. Verifikasi bahwa totalnya sama di `reports_v2pad/`.
5. **Sumber unduhan dataset.** Naskah menyebut ACNE04-v2 dari Gazeau dkk. (2024). Repositori yang tercatat di dokumen Anda adalah `AIpourlapeau/acne04v2`. Tambahkan URL dan tanggal akses di Daftar Pustaka jika gaya sitasi mengharuskannya.
6. **Alur pengumpulan data**: bila pembimbing meminta gambar, bisa dibuat Gambar 3.1 (ACNE04 → ACNE04-v2 → audit → paket data → 5 fold). Saya belum membuatnya.
