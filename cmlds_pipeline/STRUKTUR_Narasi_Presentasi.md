# Struktur Narasi Presentasi Tesis

Kerangka alur dan pertanyaan pemandu. Asumsi durasi: sekitar 15–20 menit.

Keterangan: teks bagian 1–3 di bawah adalah draf Anda yang sudah dikoreksi. Bagian yang diubah atau ditambah ditandai ***tebal miring***.

**Alur utama:** masalah → celah → usulan → bukti → arti hasil → batas

---

## 1. Pembuka: mengapa ini penting (±1–2 menit)

- Apa masalah klinis dari penilaian tingkat keparahan jerawat secara manual?

Masalah klinis dari penilaian tingkat keparahan jerawat adalah ***variasi antar-penilai dan beban kerja menghitung lesi secara manual***. ***Jumlah lesi yang dihitung bisa sedikit berbeda antar-penilai, sehingga label keparahan kurang konsisten.*** Karena itu dibutuhkan otomatisasi ***sebagai alat bantu bagi dokter***, dengan model *machine learning* yang menggabungkan segmentasi lesi, penghitungan jumlah lesi (counting), dan klasifikasi tingkat keparahan dalam satu model.

- Mengapa otomatisasi dibutuhkan?

***Penilaian manual memakan waktu dan bergantung pada penilai. Model otomatis berpotensi membuat penilaian lebih cepat dan konsisten.***

- Pertanyaan pemandu: apa satu kalimat yang membuat penguji peduli?

***Penelitian ini membangun model otomatis yang berpotensi membantu dokter menilai tingkat keparahan jerawat secara lebih konsisten.***

## 2. Celah dan tujuan (±2 menit)

- Apa yang sudah dilakukan penelitian sebelumnya?

***Dataset ACNE04 berasal dari Wu dkk. (2019), lalu penelitian berlanjut sampai 2026:***

- ***Wu dkk. (2019): melatih grading dan counting bersama memakai label distribution learning; akurasi 83,70% pada 5-fold resmi (1.457 citra). Keterbatasan: belum memakai informasi segmentasi lesi.***
- ***Lin dkk. (2022), KIEGLFN: fusi fitur global dan lokal berpandu pengetahuan klinis; akurasi 84,52%. Tugasnya hanya klasifikasi.***
- ***Lin dkk. (2023), DED: knowledge distillation dari teacher network yang memakai bukti lesi; akurasi 86,06%. Teacher network melihat bukti lesi saat pelatihan, lalu mengajarkan hasilnya ke student network yang hanya menerima citra. Tugasnya tetap klasifikasi.***
- ***Prokhorov & Kalinin (2024): label distribution smoothing yang peka skala keparahan, untuk grading dan counting; akurasi 84,11 ± 1,94%. Keterbatasan: belum memakai informasi segmentasi lesi.***
- ***Chen dkk. (2025): pembelajaran pseudo-label semi-terawasi dengan segmentasi kulit kasar. Segmentasinya berfokus pada area kulit wajah secara umum, bukan lesi. Akurasi 87,33% pada hold-out 80/20.***
- ***Gao dkk. (2025): deteksi lesi dan grading pada subset 733 citra; akurasi 91,2% pada 147 citra uji.***
- ***Shahriar dkk. (2026): grading, counting, dan deteksi dengan bounding box, bukan mask piksel; akurasi 80,82% pada hold-out 72/8/20. Melaporkan macro-F1 (0,7877) dan QWK (0,8807), uji berpasangan (McNemar dengan koreksi Holm) pada subset eksternal, serta mengaudit duplikat berbasis hash SHA-256 (preprint).***
- ***Angka-angka ini tidak bisa dibandingkan langsung karena protokolnya berbeda (5-fold resmi, hold-out, atau subset).***

- Apa yang belum terjawab?

***Pertama, audit ACNE04-v2 menemukan citra duplikat yang terpisah di fold latih dan uji, serta jumlah lesi Level 3 yang berbeda antar-berkas NNEW (rentang 51–65, pada 18 dari 19 citra). Kedua, kebanyakan studi hanya melaporkan akurasi tanpa interval kepercayaan atau QWK. Ketiga, kontribusi tiap komponen (segmentasi, counting, pelunakan label) belum diuji lewat ablasi yang terisolasi.***

- Rumusan masalah:

1. Bagaimana merancang kerangka hibrida yang menyatukan segmentasi, penghitungan lesi, dan klasifikasi keparahan dalam satu jaringan multi-task, ***dan seberapa besar kontribusi tiap komponennya terhadap klasifikasi?***
2. ***Apakah pelunakan label berbasis jumlah lesi, CM-LDS, dan fusi AMFM memberi tambahan di atas label one-hot?***
3. Bagaimana mengevaluasi secara adil di ACNE04-v2 ***mengingat jumlah lesi Level 3 yang tersensor, duplikat antar-fold, dan label yang bertentangan pada grup duplikat?***

- Tujuan:

1. Membangun kerangka hibrida multi-task untuk segmentasi, ***penghitungan lesi (counting)***, dan klasifikasi lewat ablasi bertingkat.
2. ***Menguji kontribusi pelunakan label berbasis jumlah lesi dan morfologi (CM-LDS) serta fusi AMFM.***
3. ***Menyusun protokol evaluasi yang adil: fold bebas kebocoran duplikat, evaluasi pooled out-of-fold, dan interval kepercayaan bootstrap.***

*(Samakan kalimat rumusan dan tujuan dengan Bab I 1.2 dan 1.4 di laporan.)*

## 3. Data dan desain evaluasi (±2 menit)

- Dataset ACNE04-v2, 4 kelas Hayashi, 5-fold, pooled out-of-fold.
- Pertanyaan pemandu: mengapa desain evaluasi dijelaskan sebelum model? Agar penguji percaya angka-angkanya.

***ACNE04-v2 memiliki keterbatasan. Setelah dibersihkan dari 1.457 citra asli, tersisa 1.204 citra unik. Level 3 hanya 19 citra (1,6%). Jumlah lesi Level 3 tercatat berbeda antar-berkas NNEW (51–65), padahal yang pasti hanyalah bahwa jumlahnya lebih dari 50. Karena itu jumlah lesi Level 3 diperlakukan sebagai data tersensor dengan batas bawah 51: model dikenai penalti (hinge loss) hanya jika prediksi jumlah lesinya di bawah 51, dan prediksi di atas 51 tidak dikenai penalti.***

***Agar angka bisa dipercaya, evaluasi dirancang sebagai berikut: grup citra duplikat ditempatkan pada satu fold (77 citra berpindah dari fold resmi) sehingga tidak ada kebocoran data; model dilatih dengan 5-fold dan prediksi out-of-fold digabung (pooled); interval kepercayaan dihitung dengan bootstrap 2000 resampel per grup duplikat; dan recall Level 3 dilaporkan dengan interval Wilson karena hanya 19 citra.***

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

## Antisipasi pertanyaan penguji

**"Apakah Anda meragukan dokter untuk menganalisis klasifikasi jerawat?"**

> "Tidak, Pak/Bu. Penelitian ini tidak meragukan dokter. Label yang dipakai model justru berasal dari dokter, jadi model belajar dari penilaian dokter dan tidak mungkin melampaui dokter. Yang dipersoalkan adalah variasi yang wajar pada penilaian manual: menghitung puluhan lesi di wajah itu melelahkan, dan hasil hitungan bisa sedikit berbeda antar-penilai atau antar-waktu. Model ini dimaksudkan sebagai alat bantu, misalnya untuk memberi hitungan awal dan penilaian kedua yang konsisten. Keputusan klinis tetap di tangan dokter. Model ini juga belum divalidasi secara klinis, jadi tidak layak dipakai sendirian."

Poin pendukung jika penguji mendesak:
- Model belum divalidasi klinis: akurasi pooled sekitar 0,79 dan recall Level 3 hanya 6 dari 19.
- Mask segmentasi diturunkan dari lingkaran anotasi, bukan gambar piksel dokter, jadi dokter tetap sumber kebenarannya.
- Klaim "variasi antar-penilai": siapkan satu rujukan 2021 ke atas. Belum ada di daftar pustaka; kalau belum ada, ucapkan sebagai motivasi umum, bukan temuan Anda.

---

## Tips latihan mandiri

- Tulis tiap bagian sebagai 2–3 poin, bukan paragraf penuh. Jangan menghafal teks.
- Latih bagian 5 dan 6 paling banyak, karena di situ pertanyaan penguji paling mungkin muncul.
- Siapkan jawaban untuk "mengapa ResNet-50 (2016)?". Pembenarannya ada di `AUDIT_Metode_dan_Justifikasi_Backbone.md`.

## Rujukan di folder ini

- Angka A0–A6 dan CI: `hasil_a6_ci/pooled_report.md`
- Teks A6 untuk laporan: `SISIPAN_A6_untuk_Laporan_Tesis_Terbaru.md`

## Langkah berikutnya

1. Anda menulis draf bagian 4–8.
2. Kirim ke Claude untuk dikoreksi langsung menjadi teks yang benar.
