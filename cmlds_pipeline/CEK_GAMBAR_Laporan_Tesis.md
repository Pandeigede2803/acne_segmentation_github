# Cek Gambar Laporan Tesis (Bab IV)

Sumber: ekspor Google Docs `Laporan_Tesis_ACNE04_terbaru` (diperiksa 20 Des 2026).
Gambar diambil dari berkas docx hasil ekspor dan dicek satu per satu.

## Ringkasan status

| Gambar | Status | Tindakan |
|---|---|---|
| Gambar 4. 1 Akurasi pooled | Sudah memuat A6*, angka benar (A6 = 79,4) | Tidak ada |
| Gambar 4. 2 Selisih akurasi berpasangan | Sudah memuat A6 − A2 dan A6 − A5, warna merah untuk interval tanpa nol | Tidak ada |
| Confusion matrix pooled (akhir 4.4) | **Masih A0–A5 (6 panel)**, belum ada A6 | **Ganti** dengan `Gambar_4_Confusion_A0_A6.png` |
| Selisih A4 − A3 | Belum dicek | Cek |
| Recall per kelas A4 dan A5 | Belum dicek (tidak memuat A6, kemungkinan tidak perlu diubah) | Cek |
| Matriks konfusi A3 dan A4 (4.3.2) | Belum dicek (tidak memuat A6, kemungkinan tidak perlu diubah) | Cek |

## Gambar yang harus diganti

### Confusion matrix A0–A6
- Lokasi: akhir subbab 4.4 (Level 3 dan Analisis Kesalahan), sebelum 4.5. Caption saat ini: "Confusion matrix pooled varian A0 sampai A5 (baris = label asli; jumlah dan persentase per baris)".
- Ganti gambar lama dengan `cmlds_pipeline/Gambar_4_Confusion_A0_A6.png`.
- Ubah caption menjadi "...varian A0 sampai **A6**..." dan tambahkan "*A6 dijalankan pasca-hoc" bila perlu.
- Ubah entri di Daftar Gambar (muncul dua kali di naskah). Nomor di Daftar Gambar ("Gambar 4. 5") dan di isi ("Gambar 4. 4") tidak sama, jadi update *field* (F9) setelah mengganti.
- Isi gambar: tata letak 3×3, A6 menjadi panel ketujuh. Panel A0–A5 dihitung ulang dari file prediksi dan sama dengan gambar lama.
- Angka A6: akurasi 79,4%; L0 422/63/2/0; L1 105/430/41/0; L2 1/19/98/4; L3 0/3/10/6 (recall L3 = 6 dari 19; 10 citra L3 diprediksi L2).
- Gambar `Gambar_4_Confusion_A6.png` (satu panel) tidak perlu dipakai bila gambar gabungan ini dipakai.

## Catatan gambar yang sudah benar

- Gambar 4. 1: sumbu x berlabel "A6*" dan ada catatan "*A6 dijalankan pasca-hoc" di bawah sumbu. Caption tidak perlu diubah.
- Gambar 4. 2: sembilan baris pasangan (A1−A0 sampai A6−A5). Label baris A6 − A2 "(AMFM, one-hot)" dan A6 − A5 "(label, dengan AMFM)". Pastikan teks 4.2 dan 4.3.3 menyebut dua pasangan baru ini.

## Berkas

- `Gambar_4_1_Akurasi_Pooled_A6.png`
- `Gambar_4_2_Selisih_Berpasangan_A6.png`
- `Gambar_4_Confusion_A0_A6.png` (baru)
- Skrip: `hasil_a6_ci/make_figs_a6.py` (Gambar 4.1, 4.2, confusion A6 tunggal). Skrip confusion gabungan ada di folder scratchpad sesi ini dan belum disalin ke proyek.

## Masalah non-gambar yang ditemukan saat mengecek dokumen (ringkas, untuk ditindaklanjuti nanti)

1. Paragraf A6 di 4.3.3 terlalu kuat ("terbukti signifikan", "mengonfirmasi", "interaksi negatif") dan bertentangan dengan 4.6 dan Bab V yang menyebutnya dugaan.
2. Bab V butir 2: "satu-satunya selisih berpasangan yang signifikan" sudah tidak benar (A5 − A2 dan A6 − A5 juga tidak memuat nol).
3. Tabel 4.7 tujuan 3: "menurunkan akurasi terhadap A2, A3, dan A4" → A5 − A4 interval memuat nol, jadi cukup A2 dan A3.
4. 3.2.4: "setelah hasil A5 diketahui" dan "setelah hasil A2 diketahui" tidak konsisten.
5. Bab V butir 1: "keenam varian" dan "A2 hingga A5" perlu menjadi tujuh varian dan A2–A6.
6. Sitasi [14], [18], [19] belum ditemukan di isi teks (hanya di Daftar Pustaka).
7. Bagian 4.4 belum memuat A6 (Wilson 6/19 = [0,154–0,540]; 57,9% citra L3 diprediksi < 51 lesi).
