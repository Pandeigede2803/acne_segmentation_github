# Dokumentasi: Memasukkan A6 ke Tesis

Panduan langkah demi langkah untuk memasukkan varian A6 (label *one-hot* + fusi AMFM) ke Bab III, IV, dan V. Dokumen kerja, bukan bagian naskah.

Dokumen pendamping: `LAPORAN_A6_dan_Saran_Narasi.md` (angka A6 dan draf kalimat). Dokumen ini fokus pada **apa yang diubah, di mana, dan urutannya**.

## 0. Status saat ini

| Hal | Status |
|---|---|
| A6 sudah dilatih | Ya. Lima fold, seed 42, protokol sama dengan A0–A5. Hasil di Drive `exp01-a6/A6/f{0-4}_s42` |
| Perlu training ulang | **Tidak** |
| CI bootstrap A6 | **Belum dihitung** |
| Bab III, IV, V | Belum memuat hasil A6. Bab III 3.2.4 hanya menyebut A6 sebagai varian yang "dapat ditambahkan" |
| File `.docx` | Belum disinkronkan |

**Satu hal harus diakui di naskah:** A6 dijalankan **setelah** hasil A5 diketahui (pasca-hoc), jadi bukan bagian dari rancangan awal. Kalimat Bab III saat ini ("dapat ditambahkan") menyiratkan rencana. Ini harus diluruskan, lihat langkah 3.

## 1. Pembacaan hasil (ringkas)

A6 **setara A2, bukan di atasnya**.

| Varian | Akurasi | Macro-F1 | QWK | Recall L3 |
|---|---|---|---|---|
| A2 | 0,794 | 0,673 | 0,779 | 5/19 |
| A5 | 0,760 | 0,653 | 0,745 | 6/19 |
| **A6** | **0,794** | **0,688** | **0,780** | **6/19** |

Yang boleh dikatakan: AMFM pada label *one-hot* tidak mengubah akurasi secara berarti (A6 ≈ A2), dan penurunan A5 tidak dapat dijelaskan oleh AMFM saja.
Yang tidak boleh: "A6 lebih baik dari A2", atau "CM-LDS menyebabkan penurunan" (rancangan bukan faktorial, satu seed).

## 2. Langkah 1 — Hitung CI

> **Status: sudah dikerjakan** (18 Des 2026). Hasil di `hasil_a6_ci/`; angka dan CI sudah ada di `SISIPAN_A6_untuk_Laporan_Tesis_Terbaru.md`. Bagian ini dibiarkan sebagai catatan cara reproduksi.


Angka A6 di laporan dijumlahkan dari *confusion matrix* per fold. **CI bootstrap belum ada.** Semua sel bertanda `[isi CI]` bergantung pada langkah ini.

### 2.1 Siapkan folder

`evaluate_pooled.py` membaca `runs_dir/<experiment>/<varian>/f{fold}_s{seed}/test_predictions.csv`. A6 ada di folder eksperimen terpisah (`exp01-a6`), sedangkan A0–A5 di folder eksperimen lain. Satu pemanggilan hanya menerima satu `--experiment`.

Pilihan:
- **Disarankan:** di Drive, salin folder `A6` ke folder eksperimen A0–A5 (jadi `<exp A0–A5>/A6/f{0-4}_s42/`). Salinan saja, jangan pindahkan, supaya `exp01-a6` tetap utuh sebagai catatan.
- Alternatif: buat folder baru yang berisi salinan `A2`, `A5`, `A6`.

**Cek dulu:** `test_predictions.csv` ada di kelima fold A6. Kalau tidak ada, perlu menjalankan ulang prediksi (checkpoint tidak disimpan kalau `SAVE_FINAL_MODELS = False`), dan itu berarti training ulang.

### 2.2 Jalankan evaluasi untuk semua varian sekaligus

Jalankan **A0–A6 dalam satu pemanggilan**, jangan A6 saja, supaya bootstrap-nya memakai pengambilan ulang yang sama:

```bash
python scripts/evaluate_pooled.py \
  --runs-dir <drive>/runs --experiment <exp A0–A5> \
  --variants A0 A1 A2 A3 A4 A5 A6 \
  --seeds 42 --package /content/cmlds_work/package \
  --out <drive>/runs/<exp A0–A5>/reports_a6 \
  --bootstrap 2000 --seed 0 --plots \
  --compare A1:A0 A2:A1 A2:A0 A3:A2 A4:A3 A5:A4 A6:A2 A5:A6
```

Atau di notebook `cmlds_colab.ipynb`: set `RUN_VARIANTS = ["A0","A1","A2","A3","A4","A5","A6"]` lalu jalankan sel 6. Pasangan `A6:A2` dan `A5:A6` sudah ada di daftar `pairs` notebook.

### 2.3 Verifikasi sebelum mengganti apa pun

Bandingkan keluaran untuk A0–A5 dengan Tabel 4.2 dan 4.4 yang sudah ada di Bab IV (mis. A5 akurasi 0,760 [0,735–0,784]).

- **Sama:** lanjut.
- **Beda:** jangan timpa. Penyebab yang mungkin: `--seed` atau `--bootstrap` berbeda dari yang dulu dipakai, atau paket data berbeda. Cari dulu penyebabnya.

Hasil yang diambil: `pooled_report.md`, `pooled_summary.csv`, `pooled_results.json`.

## 3. Langkah 2 — Bab III (3.2.4 Varian Ablasi)

File: `BAB_III_3.2_3.3_Metode_Analisis_Data.md`

### 3.1 Kalimat pembuka subbab (baris 112)

Sebelum: "Ada enam varian. Tiap varian menambah satu komponen pada varian sebelumnya..."

Usulan: ubah jadi "Ada enam varian utama (A0 sampai A5) dan satu varian tambahan (A6)." Kalimat "tiap varian menambah satu komponen pada varian sebelumnya" hanya berlaku untuk A0–A5. A6 memutus rantai itu (A6 = A2 + AMFM, bukan A5 tanpa CM-LDS yang bertingkat), jadi batasi kalimat itu ke A0–A5.

### 3.2 Tabel 3.5

Tambah baris di bawah A5, dengan tanda pasca-hoc:

```
| A6* | ya | ya | ya | one-hot | ya |
```
Catatan kaki: "\* A6 dijalankan setelah hasil A5 diketahui, sebagai analisis diagnostik."

### 3.3 Pasangan yang dibandingkan

Tambah dua butir:
- A6 dengan A2: pengaruh AMFM pada label *one-hot*.
- A5 dengan A6: pengaruh CM-LDS pada fusi AMFM.

### 3.4 Paragraf A6 (baris 135) — ganti

Sebelum: "Varian A6 (...) dapat ditambahkan untuk memisahkan pengaruh AMFM dari pengaruh CM-LDS... Hasil A6 dilaporkan terpisah dari A0 sampai A5."

Usulan: "Varian A6 (semua komponen aktif, label *one-hot*) dijalankan setelah hasil A5 diketahui, untuk memisahkan pengaruh AMFM dari pengaruh CM-LDS. A6 dibandingkan dengan A2 (efek AMFM) dan A5 dengan A6 (efek CM-LDS pada fusi AMFM). Karena dijalankan pasca-hoc, A6 dibaca sebagai analisis diagnostik, bukan varian dalam rancangan awal. Protokolnya sama dengan A0 sampai A5."

**Keputusan yang perlu Anda ambil:** laporan A6 menaruh A6 di Tabel 4.2 dengan tanda bintang, sedangkan kalimat lama Bab III bilang "dilaporkan terpisah". Pilih satu. Saran: ikuti laporan A6 (satu tabel, ada bintang), dan paragraf di atas sudah konsisten dengan itu.

### 3.5 Catatan di akhir berkas

Hapus butir 9 ("A6 ditulis sebagai varian opsional. Hapus paragrafnya bila A6 tidak jadi dijalankan.") karena A6 sudah jalan.

## 4. Langkah 3 — Bab IV

File: `BAB_IV_Hasil_dan_Pembahasan.md`

| # | Lokasi | Perubahan | Sumber isi |
|---|---|---|---|
| 1 | Pembuka bab (baris 3) | Sebut A6 sebagai analisis tambahan di 4.3.3 | — |
| 2 | 4.2, kalimat awal (baris 22) | "varian A0 sampai A5" → "A0 sampai A5 dan A6*". Cek ulang rentang akurasi "76,0% sampai 79,4%": A6 = 79,4%, masih dalam rentang | Langkah 1 |
| 3 | Tabel 4.2 | Baris A6* di bawah A5, dengan CI dari langkah 1 + catatan kaki pasca-hoc | Langkah 1 |
| 4 | Gambar 4.1 | Buat ulang dengan A6 (`--plots` atau `make_visuals.py`) | Langkah 1 |
| 5 | Tabel 4.3 | Baris A6*. *Recall* dari *confusion matrix*: L0 0,867; L1 0,747; L2 0,803; L3 0,316 (6/19). Dice dan Count MAE ambil dari `pooled_report.md`, **bukan** rata-rata per fold (Dice ≈ 0,453, MAE ≈ 2,95 hanyalah rata-rata per fold, bukan angka *pooled*) | Langkah 1 |
| 6 | Tabel 4.4 | Dua baris baru: `A6 − A2 (AMFM, one-hot)` dan `A5 − A6 (CM-LDS pada fusi AMFM)`, dengan CI | Langkah 1 |
| 7 | Gambar 4.2 | Buat ulang dengan dua pasangan baru | Langkah 1 |
| 8 | 4.3.3 (judul) | "Fusi AMFM (A5)" → "Fusi AMFM (A5 dan A6)" | — |
| 9 | 4.3.3 (isi) | Tambah tiga paragraf dari `LAPORAN_A6` bagian 5.1, **dengan bagian [CI] diisi** | LAPORAN_A6 §5.1 |
| 10 | 4.3.3, kalimat lama | Revisi dua klaim dari `LAPORAN_A6` §5.4: "A5 adalah varian terakhir" tidak lagi benar, dan "Fusi tampak membuat model condong..." terlalu umum | LAPORAN_A6 §5.4 |
| 11 | Tabel 4.5 | Kolom A6* (per fold: 76,7 / 84,0 / 81,5 / 76,1 / 78,3, rata-rata 79,3) | LAPORAN_A6 §5.3 |
| 12 | Tabel 4.6 | Kolom A6* *recall* Level 3 per fold: 2/4, 2/4, 1/2, 0/2, 1/7 | LAPORAN_A6 §2.4 |
| 13 | Daftar keterbatasan, baris 6 | Ganti dengan versi A5 dan A6, tambah baris 7 tentang interaksi AMFM × CM-LDS | LAPORAN_A6 §5.5 |
| 14 | Tabel 4.7 (capaian) | Cek apakah ada baris yang menyebut "enam varian" atau AMFM | — |
| 15 | Catatan penulis (baris 168+) | Perbarui "Sumber angka" dan daftar gambar | — |

**Penting di butir 9:** isi `[CI]` sebelum bab dikirim. Draf di `LAPORAN_A6` sengaja berhati-hati, jadi jangan lepas kehati-hatiannya saat CI sudah ada. Kalau CI selisih A6 − A2 memuat nol dan A5 − A6 memuat nol, kesimpulannya tetap "tidak terbedakan", bukan "A6 lebih baik".

## 5. Langkah 4 — Bab V

File: `BAB_V_Penutup.md`

- **Butir 3** ("Pelunakan label dan fusi AMFM tidak memberi peningkatan"): tambah kalimat dari `LAPORAN_A6` §5.6: "Fusi AMFM tidak memberi peningkatan pada label *one-hot* (A6 ≈ A2). Penurunan pada A5 tampak terkait dengan kombinasi fusi dan CM-LDS, sebuah dugaan yang perlu diuji dengan beberapa *seed* sebelum dijadikan klaim."
- **Butir 1**: kalimat "varian A2 sampai A5" tetap benar, tidak perlu diubah.
- **Saran/keterbatasan:** tambah satu kalimat bahwa uji interaksi AMFM × CM-LDS butuh *seed* tambahan atau rancangan faktorial.

## 6. Langkah 5 — Sinkronisasi `.docx`

Perubahan di atas hanya di `.md`. Berkas yang perlu disinkronkan terpisah:
- `BAB_IV_Hasil_dan_Pembahasan.docx`
- `BAB_V_Penutup.docx`
- Bab III belum punya `.docx` di folder ini
- `Laporan_Training_A0_A5.docx` (sumber Tabel 4.2–4.5) kalau ingin tetap konsisten

## 7. Hal yang tidak boleh terlewat

1. **Pasca-hoc.** Jangan menulis A6 seolah bagian rancangan awal. Tulis urutannya apa adanya.
2. **Satu seed.** Selisih 3,4 poin A6 vs A5 bisa berasal dari variasi pelatihan. Jangan jadikan klaim.
3. **Bukan faktorial.** Dari A4, A5, A6 hanya bisa diambil dugaan tentang interaksi, bukan kesimpulan.
4. **Waktu latih berbeda antar-fold** (fold 0–2 ±4.600–5.000 detik, fold 3–4 ±2.400 detik, kemungkinan beda GPU). Hasil tidak terpengaruh, tapi catat bila diminta untuk reproduksibilitas.
5. **Matriks konfusi A6** per fold sudah ada di `metrics.json`, gambarnya belum dibuat. Opsional.
6. **Sitasi.** Tidak ada sitasi baru yang perlu untuk A6.

## 8. Daftar periksa

- [ ] `test_predictions.csv` A6 lima fold ada di Drive
- [ ] A6 disalin ke folder eksperimen A0–A5
- [ ] Evaluasi A0–A6 dijalankan, angka A0–A5 cocok dengan Tabel 4.2 dan 4.4 yang sudah ada
- [ ] Bab III: kalimat pembuka, Tabel 3.5, pasangan, paragraf A6, hapus butir 9
- [ ] Bab IV: butir 1–15 pada tabel di atas
- [ ] Bab V: butir 3 dan saran
- [ ] Gambar 4.1 dan 4.2 dibuat ulang
- [ ] Semua `[CI]` dan `[isi CI]` sudah terisi
- [ ] `.docx` disinkronkan

## 9. Estimasi

Langkah 1 (CI) sekitar beberapa menit di Colab bila `test_predictions.csv` lengkap. Sisanya penyuntingan teks. Tidak ada training ulang.
