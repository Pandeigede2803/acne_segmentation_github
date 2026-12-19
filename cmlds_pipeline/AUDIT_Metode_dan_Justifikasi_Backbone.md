# Audit Metode (apakah ada yang usang?) dan Justifikasi Backbone

Dokumen ini menjawab pertanyaan: apakah ada metode di Bab III 3.2 yang sudah tidak mutakhir sehingga training harus diulang?

**Kesimpulan:** tidak ada komponen yang memaksa training diulang. Syarat instansi (referensi minimal 5 tahun terakhir) berlaku untuk sitasi, bukan untuk metode. Satu-satunya titik rawan adalah ResNet-50, dan itu bisa ditangani dengan justifikasi tertulis.

**Batasan audit.** Penilaian "masih dipakai" didasarkan pada pengetahuan umum dan hasil pencarian web singkat, bukan survei literatur sistematis. Info backbone paper lain (EfficientNet-B0, ConvNeXt-Tiny, ViT+CNN) berasal dari ringkasan hasil pencarian dan perlu dicek di paper aslinya sebelum dikutip.

---

## 1. Audit per komponen

| Komponen | Asal | Status | Ulang training? |
|---|---|---|---|
| ResNet-50 (*encoder*, pralatih ImageNet) | He 2016 [9] | Paling tua, tapi masih *baseline* standar. Paper acne lain memakai backbone berbeda: EfficientNet-B0 [21], ConvNeXt-Tiny (workshop 2026), ViT+CNN [5]. Pembimbing bisa bertanya kenapa bukan backbone yang lebih baru. | Tidak, asal dijustifikasi |
| *Dilated decoder* (laju 2) | Yu & Koltun 2016 [16] | Masih dipakai pada *skin lesion segmentation* [20] | Tidak |
| *Spatial attention* | Umum | Masih umum, mis. AD-Net [20] dan [1] | Tidak |
| *Label distribution smoothing* (A3–A5) | Prokhorov & Kalinin 2024 [12] | Terbaru | Tidak |
| CM-LDS dan AMFM | Kontribusi penelitian ini | Tidak berlaku | Tidak |
| BCE + Dice, smooth-L1, KL divergence, SGD | Standar | Lazim | Tidak |
| *Mixed precision*, *five-fold CV*, *out-of-fold pooled* | Standar | Lazim | Tidak |
| *Bootstrap*, Wilson interval, QWK | Statistik klasik | Masih standar, pendamping [17]–[21] | Tidak |
| Pembuatan *mask* (Lab kanal *a*, HSV, *robust threshold*) | Klasik, buatan sendiri | Bukan *state of the art*, tapi sudah dinyatakan sebagai sinyal bantu, bukan *ground truth* | Tidak |

---

## 2. Kenapa ResNet-50 tidak perlu diganti

1. **Desain penelitian adalah ablasi.** Enam varian (A0–A5) memakai data, *fold*, *seed*, dan hiperparameter yang sama. Yang diuji adalah pengaruh tiap komponen, bukan akurasi absolut tertinggi. Backbone yang tetap menjaga perbandingan itu adil.
2. **Mengganti backbone berarti mengulang semuanya:** enam varian, lima *fold* tiap varian, sekitar 80–90 menit per *fold* pada Tesla T4 (Bab III 3.2.5). Dan hasilnya tidak mengubah pertanyaan penelitian.
3. **Protokol sudah dikunci.** Hiperparameter disetel hanya pada *inner split fold* 0, dan data uji dibuka satu kali. Mengganti backbone berarti menyetel ulang dan merusak protokol itu.

**Risiko yang tetap ada.** Pembimbing atau penguji bisa menganggap hasil absolut kurang kompetitif dibanding backbone modern. Ini perlu diakui sebagai keterbatasan, bukan ditutupi.

---

## 3. Kalimat justifikasi (siap tempel)

### 3.1 Bab III, 3.2.2 Arsitektur Model (setelah poin Encoder)

> ResNet-50 dipilih sebagai *encoder* tetap pada semua varian. Penelitian ini adalah studi ablasi yang membandingkan pengaruh tiap komponen (segmentasi, penghitungan, pelunakan label, dan fusi morfologi), sehingga *backbone* dijaga konstan agar selisih antar-varian berasal dari komponen yang diuji, bukan dari perubahan arsitektur. ResNet-50 [9] masih lazim dipakai sebagai *baseline* dan tersedia dengan bobot pralatih ImageNet yang stabil.

### 3.2 Bab V, Keterbatasan dan Saran

> **Backbone.** Seluruh varian memakai ResNet-50 sebagai *encoder*. Penelitian lain pada ACNE04 melaporkan *backbone* yang lebih baru, seperti EfficientNet-B0 [21]. Perbandingan A5 dengan *backbone* modern (mis. ConvNeXt atau EfficientNet) tidak dilakukan dan dicatat sebagai pekerjaan lanjutan.

**Cek sebelum menyalin:** pastikan [21] memang memakai EfficientNet-B0 di ACNE04 (judul arXiv-nya menyebut EfficientNet-B0 dan Grad-CAM). Kalimat tentang ConvNeXt dan ViT+CNN sengaja tidak diberi nomor sitasi karena belum dicek langsung. Kalau mau disebut, cek [5] (ViT+CNN, AcneDGNet) dan cari paper ConvNeXt-nya.

---

## 4. Pilihan kalau penguji tetap menuntut backbone modern

| Opsi | Biaya | Dampak |
|---|---|---|
| A. Hanya justifikasi + keterbatasan (usulan utama) | Nol | Cukup bila penguji menilai desain ablasi |
| B. Satu eksperimen pembanding: A5 dengan satu backbone modern (mis. ConvNeXt-Tiny), lima *fold* | Sekitar 7 jam GPU (5 fold × 80–90 menit) | Menunjukkan hasil tidak bergantung pada ResNet-50. Protokol dan hiperparameter harus dijaga sama. Ini perkiraan kasar, backbone lain bisa lebih lambat. |
| C. Ganti backbone untuk semua varian A0–A5 | Sekitar 6 kali opsi B | Tidak disarankan. Mahal, dan tidak mengubah kesimpulan ablasi. |

Urutan yang disarankan: A dulu, B hanya bila diminta secara eksplisit.

---

## 5. Hal yang perlu ditanyakan ke pembimbing

1. Apakah penilaian instansi hanya soal umur sitasi, atau juga kemutakhiran metode?
2. Apakah karya klasik ([7] Geng, [8] Hayashi, [9] He) boleh dikecualikan dari batas 5 tahun?
3. Apakah satu eksperimen pembanding backbone (opsi B) diperlukan, atau cukup keterbatasan di Bab V?
