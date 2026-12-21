# Rekomendasi Jurnal Pengganti Tesis ACNE04 — Publikasi 2022–2026

**Tanggal:** 20 Desember 2026  
**Tujuan:** Menyesuaikan daftar pustaka tesis acne severity grading terhadap persyaratan referensi maksimal berusia lima tahun, tanpa salah atribusi ilmiah.  
**Dokumen pendamping:** VALIDASI_DAFTAR_PUSTAKA_TESIS_ACNE04.md

## Log koreksi pasca-audit (20 Desember 2026)

- **Hayashi:** DOI sebelumnya keliru. [Laman Wiley untuk DOI yang salah](https://onlinelibrary.wiley.com/doi/10.1111/j.1346-8138.2008.00462.x) berjudul *Announcements*, Vol. 35(4), sedangkan [laman Wiley yang benar](https://onlinelibrary.wiley.com/doi/10.1111/j.1346-8138.2007.00403.x-i1) berjudul *Establishment of grading criteria for acne severity*, Vol. 35(5), pp. 255–260. Tahun publikasi 2008. Metadata DOI yang berbeda di PubMed tidak dipakai sebagai rujukan DOI. Pemeriksaan langsung melalui API Crossref tidak berhasil di sesi ini; validasi menggunakan laman jurnal resmi Wiley.
- **SS-ALDL:** penulis lengkap Wenjie Liu, Lei Zhang, Jianwei Zhang, Jiaqi Li, Junyou Wang, Xian Jiang. [ScienceDirect: metadata, Abstract, Introduction, dan cuplikan dataset](https://www.sciencedirect.com/science/article/abs/pii/S1568494624010287). Abstrak menyatakan joint grading/counting dan penggunaan ACNE04, RetinaMNIST, serta satu dataset privat. Cuplikan metode menyatakan hubungan distribusi label dan konsistensi fitur; detail angka dan split belum disahkan dari PDF penuh.
- **Qu:** [ScienceDirect: Highlights, Abstract, dan cuplikan Datasets](https://www.sciencedirect.com/science/article/abs/pii/S1746809425011553) menyatakan ACNE04 untuk acne grading/counting dan APTOS 2019 untuk klasifikasi retinopati diabetik. Evaluasi dataset ini terverifikasi melalui penerbit; accuracy dan protokol split belum disahkan dari PDF penuh.
- **Peringkat jurnal:** lima venue rekomendasi telah dicocokkan kembali ke laman profil SCImago berdasarkan kategori dan tahun 2025. Ini bukan verifikasi akreditasi SINTA, bukan JCR Quartile, bukan pula jaminan quartile tahun publikasi.

### Bukti verifikasi quartile SJR 2025 (lima jurnal rekomendasi)

| Paper | Jurnal | Kategori SCImago | Quartile | SJR | Sumber |
|---|---|---|---|---:|---|
| Alzahrani 2022 | Computers | Computer Networks and Communications | Q1 | 0,935 | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100886391&tip=sid) |
| Liu 2024 | Applied Soft Computing | Software | Q1 | 1,456 | [SCImago](https://www.scimagojr.com/journalsearch.php?q=18136&tip=sid) |
| Huang 2023 | Diagnostics | Clinical Biochemistry; Internal Medicine | Q2; Q2 | 0,848 | [SCImago](https://www.scimagojr.com/journalsearch.php?clean=0&q=21100852989&tip=sid) |
| Naveed 2024 | Neural Computing and Applications | Software | Q1 | 1,067 | [SCImago](https://www.scimagojr.com/journalsearch.php?q=24800&tip=sid) |
| Qu 2026 | Biomedical Signal Processing and Control | Signal Processing | Q1 | 1,336 | [SCImago](https://www.scimagojr.com/journalsearch.php?q=4700152237&tip=sid) |

Kategori *Clinical Biochemistry* memang tercantum untuk jurnal Diagnostics; bukan kategori spesifik artikel Huang tentang diabetic retinopathy. Kategori Internal Medicine juga tercantum dengan Q2 pada 2025. Quartile tidak berarti artikel secara individual berada pada ranking tersebut. Periksa kebijakan institusi tentang tahun quartile, indexing dan ekuivalensi SINTA 2 sebelum menyatakan lolos syarat.

## 1. Strategi kepatuhan

Untuk pengumpulan pada tahun 2026, gunakan **2022–2026** sebagai rentang lima tahun kalender yang konservatif. Konfirmasikan kepada prodi apabila institusi menghitung tepat 60 bulan, menggunakan tahun akademik, atau menerapkan ketentuan persentase artikel terbaru alih-alih seluruh referensi.

- Utamakan artikel jurnal internasional yang telah terbit resmi dan memiliki DOI serta relevansi langsung.
- Gunakan versi terbit jurnal, bukan tahun unggahan awal arXiv, jika karya yang sama sudah diterbitkan.
- Jangan mengubah tahun, judul, penulis, atau venue karya lama agar terlihat baru.
- Jika referensi lama hanya boleh digunakan terbatas, ajukan pengecualian bagi sumber primer teori, dataset, metrik, dan metode dasar.
- Jika sumber primer lama tidak diizinkan, gunakan publikasi terbaru yang benar-benar membahas atau menerapkan konsep lama tersebut, dengan menyatakan atribusi secara transparan.
- SJR Q1/Q2 tidak sama dengan SINTA 1/2. Kelayakan jurnal internasional terhadap aturan SINTA kampus tetap perlu konfirmasi.

## 2. Matriks penggantian referensi

| Referensi awal | Konsep | Jurnal terbaru yang direkomendasikan | Tahun terbit | Tindakan |
|---|---|---|---:|---|
| Hayashi et al. (2008) | Kriteria empat kelas acne severity | Alzahrani et al., *Computers* | 2022 | Gunakan sebagai sumber sekunder yang secara eksplisit menjelaskan kriteria Hayashi. Sumber asal tetap Hayashi 2008. |
| Wu et al. (2019) | ACNE04 dan anotasi lesi | Alzahrani et al., *Computers*; Liu et al., *Applied Soft Computing* | 2022, 2024 | Untuk statistik dan penggunaan dataset. Wu tetap pencipta dataset, bukan Alzahrani ataupun Liu. |
| Geng (2016) | Label Distribution Learning (LDL) | Liu et al., SS-ALDL, *Applied Soft Computing* | 2024 | Untuk penerapan LDL pada grading dan counting serta hubungan antarkelas. Bukan penemuan awal LDL. |
| Cohen (1968) | Weighted Kappa | Huang et al., *Diagnostics* | 2023 | Bagian 2.3 memuat formula dan bobot kuadratik QWK. Domain retinopati, bukan acne. |
| Wightman et al. (2021) | ResNet-50 dan training recipe | Huang et al., *Diagnostics* | 2023 | Untuk penggunaan dan pengaturan pelatihan ResNet-50 dalam medical ordinal grading. Tidak membuktikan semua klaim khusus paper Wightman. |
| Yu & Koltun (2016) | Dilated convolution dan receptive field | Naveed et al., *Neural Computing and Applications*; Alzahrani et al., *Computers* | 2024, 2022 | Untuk penerapan dilated convolution pada segmentasi kulit dan acne grading. |
| Pembaruan state of the art | Acne grading, lesion counting, class imbalance | Qu et al., *Biomedical Signal Processing and Control* | 2026 | Tambahkan sebagai pembanding terkini; bukan pengganti sumber primer Hayashi/Wu untuk semua klaim. |

## 3. Publikasi jurnal yang direkomendasikan

Quartile yang dicantumkan telah dicocokkan ke profil SCImago dan menggunakan **SJR 2025 pada kategori yang disebut**, bukan konversi ke SINTA dan bukan jaminan quartile pada tahun awal artikel terbit. Periksa status sesuai ketentuan prodi.

### 3.1 Alzahrani et al. (2022)

Alzahrani, S., Al-Bander, B., & Al-Nuaimy, W. (2022). Attention Mechanism Guided Deep Regression Model for Acne Severity Grading. *Computers*, 11(3), 31.

- **DOI:** [10.3390/computers11030031](https://doi.org/10.3390/computers11030031)
- [Artikel penerbit](https://www.mdpi.com/2073-431X/11/3/31)
- **Jenis:** artikel jurnal.
- **SJR 2025:** Q1 — Computer Networks and Communications. [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100886391&tip=sid)
- **Bukti isi:** pendahuluan menjelaskan skala Hayashi dan batas kelas. Bagian 3.1 menjelaskan ACNE04 (1.457 gambar dan 18.983 bounding box). Bagian metode/Figure 2 memperkenalkan dilated U-Net sebagai regressor density map yang dipandu attention berbasis bounding box Faster R-CNN; bukan segmentasi lesi piksel.

**Klaim yang didukung:** kriteria Hayashi, penggunaan ACNE04, acne lesion counting, dilated convolution, dan attention dalam konteks acne.

**Batas penggunaan:** paper ini bukan sumber penemu skala Hayashi atau dataset ACNE04. Jangan mengklaim bahwa penggunaan dilated U-Net ditambah attention adalah novelty baru tanpa membandingkannya dengan metode Alzahrani.

### 3.2 Liu et al. (2024) — SS-ALDL

Liu, W., Zhang, L., Zhang, J., Li, J., Wang, J., & Jiang, X. (2024). SS-ALDL: Consistency-based semi-supervised label distribution learning for acne severity classification. *Applied Soft Computing*, 167 (Part A), 112254.

- **DOI:** [10.1016/j.asoc.2024.112254](https://doi.org/10.1016/j.asoc.2024.112254)
- [Artikel penerbit](https://www.sciencedirect.com/science/article/pii/S1568494624010287)
- [Kode implementasi](https://github.com/JeaneyLau/semi-supervised-LDL)
- **Jenis:** artikel jurnal Elsevier.
- **SJR 2025:** Q1 — Software. [SCImago](https://www.scimagojr.com/journalsearch.php?q=18136&tip=sid)
- **Bukti isi:** Abstract dan Introduction serta cuplikan dataset pada [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1568494624010287) menyatakan tiga distribusi label (severity, lesion counts, severity diturunkan dari count), joint grading/counting dan feature similarity consistency. ACNE04, RetinaMNIST, dan dataset privat disebut eksplisit. PDF lengkap, detail angka dan split belum diperiksa.

**Klaim yang didukung:** label distribution learning dapat diterapkan pada penilaian severity dan penghitungan lesi, serta memodelkan hubungan antara label/kelas yang berdekatan.

**Implikasi terhadap novelty:** kombinasi LDL, grading, counting, dan multi-task learning telah diteliti. Jangan mengklaim kombinasi ini secara umum sebagai kontribusi orisinal tesis.

### 3.3 Huang et al. (2023)

Huang, Y., Lin, L., Cheng, P., Lyu, J., Tam, R., & Tang, X. (2023). Identifying the Key Components in ResNet-50 for Diabetic Retinopathy Grading from Fundus Images: A Systematic Investigation. *Diagnostics*, 13(10), 1664.

- **DOI:** [10.3390/diagnostics13101664](https://doi.org/10.3390/diagnostics13101664)
- [Artikel penerbit](https://www.mdpi.com/2075-4418/13/10/1664)
- **Jenis:** artikel jurnal. Versi awal arXiv 2021 tidak menghapus fakta bahwa versi jurnal resmi terbit 2023.
- **SJR 2025:** Q2 — Internal Medicine dan Clinical Biochemistry (keduanya tercantum di profil SCImago). [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100852989&tip=sid)
- **Bukti isi:** bagian 2.3 mendefinisikan Quadratic Weighted Kappa (QWK), matriks observasi dan ekspektasi, serta formula pembobotan kuadratik. Bagian 3 membahas pengaturan pelatihan ResNet-50.

**Klaim yang didukung:** QWK dapat digunakan untuk evaluasi klasifikasi ordinal karena kesalahan prediksi dengan jarak kelas lebih besar mendapat penalti lebih besar. ResNet-50 digunakan sebagai baseline grading medis.

**Batas penggunaan:** penelitian ini berkaitan dengan retinopati diabetik, bukan ACNE04. Tidak boleh digunakan sebagai sumber asal dataset, kriteria Hayashi, atau hasil acne grading.

### 3.4 Naveed et al. (2024)

Naveed, A., Naqvi, S. S., Khan, T. M., Iqbal, S., Wani, M. Y., & Khan, H. A. (2024). AD-Net: Attention-based dilated convolutional residual network with guided decoder for robust skin lesion segmentation. *Neural Computing and Applications*, 36, 22277–22299.

- **DOI:** [10.1007/s00521-024-10362-4](https://doi.org/10.1007/s00521-024-10362-4)
- [Artikel penerbit Springer](https://link.springer.com/article/10.1007/s00521-024-10362-4)
- **Jenis:** artikel jurnal (versi terbit resmi; bukan hanya preprint).
- **SJR 2025:** Q1 — Software. [SCImago](https://www.scimagojr.com/journalsearch.php?q=24800&tip=sid)
- **Bukti isi:** abstrak menjelaskan residual network dengan dilated convolution, variasi dilation rate untuk memperluas receptive field, spatial feature enhancement dan guided decoder.

**Klaim yang didukung:** dilated convolution memperluas receptive field, dan spatial attention dapat digunakan dalam arsitektur segmentasi lesi kulit.

**Batas penggunaan:** tujuan paper adalah segmentasi lesi kulit secara umum, bukan secara khusus validasi acne severity atau dataset ACNE04.

### 3.5 Qu et al. (2026) — Pembaruan state of the art

Qu, L., Shao, D., Ma, L., Yao, J., & Yi, S. (2026). A coarse-to-fine framework for facial acne grading and lesion counting. *Biomedical Signal Processing and Control*, 112 (Part D), 108644.

- **DOI:** [10.1016/j.bspc.2025.108644](https://doi.org/10.1016/j.bspc.2025.108644)
- [Artikel penerbit](https://www.sciencedirect.com/science/article/pii/S1746809425011553)
- **Jenis:** artikel jurnal (volume terbit Februari 2026; DOI mengandung tahun 2025).
- **SJR 2025:** Q1 — Signal Processing. [SCImago](https://www.scimagojr.com/journalsearch.php?q=4700152237&tip=sid)
- **Bukti isi:** Highlights, Abstract dan cuplikan Datasets pada [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1746809425011553) menyatakan coarse-to-fine grading dan lesion counting pada ACNE04, serta eksperimen APTOS 2019 untuk retinopati diabetik. Angka hasil dan protokol split masih perlu PDF lengkap.

**Klaim yang didukung:** pendekatan hierarkis coarse-to-fine merupakan salah satu metode terbaru untuk membedakan kelas severity dan mengatasi distribusi kelas yang tidak seimbang.

**Batas penggunaan:** sebelum memasukkan angka eksperimen ke tabel SOTA, periksa PDF lengkap dan protokol evaluasi, terutama split, unit sampling, dan distribusi kelas.

## 4. Contoh revisi kalimat tesis

### 4.1 Kriteria Hayashi

**Hindari:** “Alzahrani et al. (2022) mengembangkan kriteria Hayashi.”

**Gunakan:**

> Penentuan tingkat keparahan jerawat mengacu pada kriteria Hayashi sebagaimana dijelaskan oleh Alzahrani et al. (2022). Skala tersebut membedakan empat tingkat severity berdasarkan jumlah lesi inflamasi pada separuh wajah.

Untuk definisi klinis Hayashi, mild adalah 0–5 lesi, moderate 6–20, severe 21–50, dan very severe lebih dari 50. Dalam ACNE04, kelas mild pada kriteria dataset dimulai dari 1 lesi (1–5). Jelaskan perbedaan antara kriteria klinis dan label dataset; jangan mencampurkan jenis lesi.

Jika kampus mengizinkan referensi klasik, kutip Hayashi (2008) langsung dengan Alzahrani (2022) sebagai penguat terbaru.

### 4.2 Dataset ACNE04

> ACNE04 merupakan dataset publik untuk acne severity grading dan lesion counting yang terdiri dari 1.457 citra wajah dan 18.983 anotasi bounding box lesi, sebagaimana dijelaskan oleh Alzahrani et al. (2022).

Wu et al. (2019) tetap merupakan sumber primer dataset. Jika diperlukan atribusi pencipta tetapi sitasi langsung lama tidak diizinkan, gunakan sitasi sekunder dengan format yang disetujui prodi.

### 4.3 Label Distribution Learning

> Penerapan label distribution learning pada acne severity grading dapat mengintegrasikan informasi kelas severity dan jumlah lesi serta memanfaatkan kedekatan antarlabel, sebagaimana ditunjukkan melalui pendekatan SS-ALDL (Liu et al., 2024).

### 4.4 Quadratic Weighted Kappa

> Quadratic Weighted Kappa (QWK) digunakan untuk menilai kesesuaian prediksi dengan label aktual pada klasifikasi ordinal dengan memberikan bobot kesalahan kuadratik berdasarkan jarak antara kelas prediksi dan kelas aktual (Huang et al., 2023).

### 4.5 Dilated convolution dan spatial attention

> Dilated convolution digunakan untuk memperluas receptive field, sedangkan mekanisme attention digunakan untuk meningkatkan representasi fitur spasial dalam segmentasi lesi kulit (Naveed et al., 2024). Alzahrani et al. (2022) memanfaatkan dilated U-Net dengan attention untuk regresi peta kepadatan dalam lesion counting dan acne grading, bukan segmentasi lesi piksel.

### 4.6 ResNet-50

> ResNet-50 digunakan sebagai backbone ekstraksi fitur, dengan mengacu pada penerapannya pada klasifikasi ordinal medis yang dilaporkan oleh Huang et al. (2023).

Jangan menjadikan artikel tersebut sebagai bukti bahwa ResNet-50 diciptakan pada 2023.

## 5. Sumber fundamental yang masih perlu dipertahankan jika diizinkan

| Publikasi | Tahun | Jenis | Alasan dipertahankan |
|---|---:|---|---|
| Hayashi et al., Establishment of grading criteria for acne severity | 2008 | Jurnal | Sumber asli definisi klinis kriteria Hayashi. [DOI](https://doi.org/10.1111/j.1346-8138.2007.00403.x-i1) |
| Wu et al., Joint Acne Image Grading and Counting via Label Distribution Learning | 2019 | ICCV | Sumber asli ACNE04 dan penerapan LDL untuk joint grading/counting. [DOI](https://doi.org/10.1109/ICCV.2019.01074) |
| Geng, Label Distribution Learning | 2016 | IEEE TKDE | Landasan teori LDL. [DOI](https://doi.org/10.1109/TKDE.2016.2545658) |
| Cohen, Weighted kappa | 1968 | Jurnal | Sumber metodologi weighted kappa. [DOI](https://doi.org/10.1037/h0026256) |
| Yu & Koltun, Multi-Scale Context Aggregation by Dilated Convolutions | 2016 | ICLR | Rujukan awal dilated convolution. [Publikasi](https://gfx.cs.princeton.edu/gfx/pubs/Yu_2016_MCA/index.php) |

**Jangan menghapus karena alasan usia saja apabila sumber primer penting dapat dicantumkan melalui pengecualian institusi.** Sebuah jurnal baru yang mengutip sumber lama merupakan bukti bahwa konsep digunakan/dijelaskan kembali, bukan berarti menjadi penemunya.

## 6. Referensi 2024 yang bukan masalah usia, tetapi masalah jenis publikasi

| Sumber | Jenis | Tindakan |
|---|---|---|
| Prokhorov & Kalinin (2024) | IEEE ISBI, prosiding internasional | Tetap merupakan prior art penting untuk scale-adaptive LDS. Ajukan izin sebagai referensi tambahan, bukan artikel jurnal. [DOI](https://doi.org/10.1109/ISBI56570.2024.10635668) |
| Gazeau et al. (2024) | MICCAI, prosiding Springer | Merupakan sumber primer ACNE04-v2. Ajukan izin sebagai sumber dataset, bukan jurnal. Tidak boleh diganti dengan jurnal lama yang hanya membahas ACNE04. [DOI](https://doi.org/10.1007/978-3-031-72086-4_7) |

## 7. Dampak terhadap novelty MA-LDS

Paper baru di atas memperkuat kebutuhan membatasi klaim novelty.

| Prior art | Yang sudah dilakukan | Konsekuensi untuk tesis |
|---|---|---|
| Alzahrani (2022) | Dilated U-Net, attention, lesion counting dan severity grading | Kombinasi komponen tersebut saja tidak cukup menunjukkan novelty. |
| Prokhorov & Kalinin (2024) | Scale-adaptive label distribution smoothing dengan pendekatan batas kelas | Smoothing berdasarkan posisi count terhadap batas severity bukan baru. |
| Liu et al. (2024) | Semi-supervised LDL untuk grading/counting dan hubungan distribusi label | Joint grading/counting dan LDL sudah tersedia. |
| Qu et al. (2026) | Coarse-to-fine acne grading dan lesion counting dengan perhatian pada imbalance | Perlu dimasukkan sebagai pembanding terkini. |

**Hipotesis novelty yang harus diuji**, bukan dianggap sudah terbukti:

> MA-LDS memanfaatkan informasi morfologis lesi untuk mengadaptasi besaran smoothing distribusi label, berbeda dari smoothing yang hanya ditentukan oleh posisi lesion count pada batas kelas severity.

Klaim tersebut harus didukung rumus eksplisit, pemeriksaan literatur yang lebih luas, implementasi pembanding, dan ablation:
1. Hard label (baseline).
2. LDL standar.
3. Scale-adaptive LDS (Prokhorov & Kalinin).
4. Morphology-adaptive LDS (usulan).
5. Model lengkap dengan fusion/segmentasi, jika komponen tersebut benar-benar digunakan.

Jangan membandingkan hasil antarpaper tanpa menguji konsistensi dataset, split, dan metrik. ACNE04-v2 adalah subset ACNE04 yang diberi anotasi ulang, sehingga potensi data leakage harus ditangani.

## 8. Checklist final

- [ ] Konfirmasi apakah seluruh referensi harus terbit dalam 5 tahun terakhir, atau hanya persentase tertentu.
- [ ] Konfirmasi apakah jurnal internasional Scopus/SJR Q1–Q2 diterima sebagai alternatif SINTA 2.
- [ ] Konfirmasi apakah sumber primer teori/dataset dan prosiding bereputasi boleh menjadi pengecualian.
- [ ] Gunakan versi jurnal untuk artikel dengan versi arXiv yang lebih lama.
- [ ] Pastikan setiap DOI cocok dengan judul dan metadata referensi.
- [ ] Impor metadata resmi DOI (misalnya via Zotero/Mendeley); penulis SS-ALDL sudah dilengkapi sesuai laman penerbit. Periksa kembali konflik DOI Hayashi dengan Wiley.
- [ ] Cocokkan setiap klaim dalam naskah dengan bagian paper yang benar.
- [ ] Tambahkan SS-ALDL dan Qu et al. ke tabel related work, serta Alzahrani dan Prokhorov ke analisis novelty.
- [ ] Periksa kembali semua metrik dan protokol pembagian data pada bagian hasil serta perbandingan literatur.

## 9. Kesimpulan dan batas pemeriksaan

Lima publikasi utama di bagian 3 terbit pada 2022–2026 dan memiliki identitas publikasi resmi. Mereka dapat menggantikan atau melengkapi sumber teori lama untuk klaim yang secara nyata didukung. Audit ini tidak menjamin semua klaim di naskah tesis asli sudah tervalidasi atau seluruh referensi memenuhi aturan institusi, karena pedoman kampus dan naskah lengkap belum diperiksa. Verifikasi quartile adalah berdasarkan kategori SJR 2025, bukan akreditasi SINTA langsung.
