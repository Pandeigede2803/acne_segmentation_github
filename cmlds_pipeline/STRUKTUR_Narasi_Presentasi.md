# Struktur Narasi Presentasi Tesis

Kerangka alur dan pertanyaan pemandu. Kalimat ditulis sendiri.
Asumsi durasi: sekitar 15–20 menit.

**Alur utama:** masalah → celah → usulan → bukti → arti hasil → batas

---

## 1. Pembuka: mengapa ini penting (±1–2 menit)
- Apa masalah klinis dari penilaian tingkat keparahan jerawat secara manual?
- Mengapa otomatisasi dibutuhkan?
- Pertanyaan pemandu: apa satu kalimat yang membuat penguji peduli?

## 2. Celah dan tujuan (±2 menit)
- Apa yang sudah dilakukan penelitian sebelumnya (rujukan 2021 ke atas)?
- Apa yang belum terjawab?
- Pertanyaan pemandu: apa rumusan masalah Anda, dan apakah tujuan penelitian menjawabnya satu per satu?

## 3. Data dan desain evaluasi (±2 menit)
- Dataset ACNE04-v2, 4 kelas Hayashi, 5-fold, pooled out-of-fold.
- Pertanyaan pemandu: mengapa desain evaluasi dijelaskan sebelum model? Agar penguji percaya angka-angkanya.

## 4. Model dan varian ablasi (±3 menit)
- Satu gambar arsitektur, lalu tabel A0–A5 yang menunjukkan apa yang ditambahkan di tiap langkah.
- Pertanyaan pemandu: bagaimana menjelaskan "ablasi" dalam satu kalimat, tanpa membaca semua komponen?

## 5. Hasil (±4–5 menit)
Susun sebagai cerita, bukan daftar tabel.
- Apa yang naik, dan apa yang tidak?
- Mana perbedaan yang interval kepercayaannya tidak memuat nol, dan mana yang memuatnya?
- Bagaimana kelas L3 yang hanya 19 citra?
- Pertanyaan pemandu: apa tiga angka paling penting yang harus diingat penguji?

## 6. A6 sebagai kontrol (±1–2 menit)
- Mengapa A6 dibuat?
- Apa yang dijawab A6 tentang penurunan A5?
- Pertanyaan pemandu: bagaimana menyampaikannya jujur sebagai kontrol pasca-hoc dan dugaan, bukan sebab-akibat?

## 7. Pembahasan dan keterbatasan (±2 menit)
- Apa arti hasil ini secara klinis dan metodologis?
- Keterbatasan: satu *seed*, L3 kecil, mask turunan lingkaran, tanpa koreksi perbandingan ganda.
- Pertanyaan pemandu: keterbatasan mana yang paling mungkin ditanyakan, dan apa jawabannya?

## 8. Penutup (±1 menit)
- Jawab rumusan masalah satu per satu.
- Saran penelitian lanjutan: lebih banyak *seed*, data L3 tambahan, perbandingan backbone modern.

---

## Tips latihan mandiri
- Tulis tiap bagian sebagai 2–3 poin, bukan paragraf penuh. Jangan menghafal teks.
- Latih bagian 5 dan 6 paling banyak, karena di situ pertanyaan penguji paling mungkin muncul.
- Siapkan jawaban untuk "mengapa ResNet-50 (2016)?". Pembenarannya ada di `AUDIT_Metode_dan_Justifikasi_Backbone.md`.

## Rujukan di folder ini
- Angka A0–A6 dan CI: `hasil_a6_ci/pooled_report.md`
- Teks A6 untuk laporan: `SISIPAN_A6_untuk_Laporan_Tesis_Terbaru.md`

## Langkah berikutnya
1. Anda menulis draf narasi per bagian.
2. Kirim ke Claude untuk dikoreksi: alur, kesesuaian angka dengan tabel, klaim yang terlalu kuat.
