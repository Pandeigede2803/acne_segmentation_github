# VALIDASI INDEPENDEN DAFTAR PUSTAKA TESIS ACNE04
**Tanggal pemeriksaan:** 20 Desember 2026  
**Dokumen yang diperiksa:** AUDIT_Daftar_Pustaka_Risiko_dan_Dampak.md  
**Fokus:** keaslian publikasi, ketepatan bibliografi, relevansi klaim, status venue, SINTA/Scopus, dan risiko terhadap metodologi.

> **Kesimpulan:** Hayashi (2008) dan Prokhorov & Kalinin (2024, IEEE ISBI) merupakan sumber nyata dan relevan. Justru entri Hayashi 2021 dan Prokhorov 2024 yang diklaim terbit di IEEE TMI tidak berhasil diverifikasi. Jangan menghapus sumber asli yang valid; perbaiki entri dan atribusi klaim.

## 1. Lingkup dan batas pemeriksaan

- Pemeriksaan ini dilakukan terhadap **19 entri dalam dokumen audit**, bukan keseluruhan naskah tesis dan daftar pustaka aslinya. Nomor mengikuti dokumen audit, belum merupakan nomor bibliografi final.
- Bukti diutamakan dari penerbit, PubMed, situs konferensi resmi, repositori penulis dan arXiv. Untuk quartile digunakan SCImago Journal Rank (SJR).
- Status **terverifikasi** berarti identitas publikasinya ditemukan; tidak otomatis berarti setiap klaim dalam tesis terbukti, seluruh PDF telah diperiksa, atau publikasinya memenuhi aturan kampus.
- Judul yang tidak ditemukan disebut **belum terverifikasi / jangan digunakan**; hasil negatif pencarian bukan bukti mutlak bahwa karya tidak pernah ada.
- Asal entri salah tidak dapat dipastikan tanpa riwayat versi dan naskah asli. Kemiripan nama penulis tidak membuktikan judul yang dicantumkan benar.
- Quartile di bawah adalah SJR **tahun 2025**, kecuali dinyatakan lain, bukan klaim tentang quartile pada tahun penerbitan artikel atau konversi otomatis ke SINTA.

## 2. Ringkasan hasil audit

Audit lama inkonsisten: ringkasan menyebut 13 OK, 3 distorsi, 3 tidak ditemukan, tetapi tabel berisi 14 entri OK dan 5 entri bermasalah. Pemeriksaan ulang menghasilkan pengelompokan berikut berdasarkan versi terbit yang berhasil ditemukan.

| Kelompok | Jumlah | Nomor lama |
|---|---:|---|
| Artikel jurnal dengan versi terbit resmi ditemukan | 8 | [1], [2], [4], [5], [10], [11], [17], [18] |
| Prosiding konferensi dengan versi resmi ditemukan | 3 | [6], [12], [14] |
| Preprint/workshop, bukan artikel jurnal terkonfirmasi | 1 | [9] |
| Preprint 2026 teridentifikasi melalui indeks/jejak publikasi, versi jurnal belum terkonfirmasi | 2 | [13], [19] |
| Entri seperti ditulis tidak terverifikasi, perlu diganti/dihapus | 5 | [3], [7], [8], [15], [16] |
| **Total** | **19** | |

**Perubahan penting dibanding audit sebelumnya:** [4], [17], dan [18] mempunyai versi artikel jurnal, sedangkan [14] sudah terbit dalam prosiding ICML 2025. Jadi, tujuh entri yang semula dianggap preprint tidak otomatis semuanya merupakan preprint-only.

## 3. Validasi 19 entri

| Ref lama | Identitas publikasi dan bukti | Jenis/status venue | Putusan | Catatan relevansi/tindakan |
|---|---|---|---|---|
| [1] | Alzahrani, Al-Bander & Al-Nuaimy (2022), *Attention Mechanism Guided Deep Regression Model for Acne Severity Grading*. Computers 11(3), 31. [DOI](https://doi.org/10.3390/computers11030031), [penerbit](https://www.mdpi.com/2073-431X/11/3/31) | Jurnal, SJR 2025 Q1 | VALID | Relevan untuk attention dan regresi severity; tidak otomatis bukti tentang CLT. Audit lama menduga salah sitasi [1] di 4.4. |
| [2] | Chen et al. (2025), *Feature Feedback-Based Pseudo-Label Learning for Multi-Standards in Clinical Acne Grading*. Bioengineering 12(4), 342. [DOI](https://doi.org/10.3390/bioengineering12040342), [repositori NTU](https://scholars.lib.ntu.edu.tw/entities/publication/15db54ad-afa3-4bb6-bc90-9a246f0a874f) | Jurnal, SJR 2025 Q2 (Bioengineering) | VALID | Relevan dengan pseudo-label dan segmentasi area wajah; jangan menyamakan metode dengan MA-LDS tanpa membandingkan isi. |
| [3] | Huang 2023, judul “Quadratic weighted kappa optimization…” di IEEE TMI tidak ditemukan secara cocok. Artikel nyata: Huang et al. (2023), *Identifying the Key Components in ResNet-50 for Diabetic Retinopathy Grading from Fundus Images: A Systematic Investigation*. Diagnostics 13(10), 1664. [DOI](https://doi.org/10.3390/diagnostics13101664), [PubMed](https://pubmed.ncbi.nlm.nih.gov/37238149/), [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10216935/) | Entri asli tidak terverifikasi; pengganti adalah jurnal | GANTI | Huang nyata menggunakan QWK pada grading retinopati, bukan sumber ACNE04-v2. Gunakan Cohen untuk dasar weighted kappa dan Gazeau untuk dataset v2. |
| [4] | El Jurdi, Varoquaux & Colliot (2025), *Confidence intervals for performance estimates in brain MRI segmentation*. Medical Image Analysis 103, 103565. [DOI](https://doi.org/10.1016/j.media.2025.103565), [PubMed](https://pubmed.ncbi.nlm.nih.gov/40367699/), [preprint 2023](https://arxiv.org/abs/2307.10926) | Jurnal, SJR 2025 Q1 | VALID — UPDATE | Ganti versi arXiv dengan jurnal 2025. Relevan untuk pelaporan CI dalam evaluasi segmentasi, dengan catatan domain dan metrik berbeda. |
| [5] | Gao et al. (2025), *Evaluation of an acne lesion detection and severity grading model for Chinese population in online and offline healthcare scenarios*. Scientific Reports 15, 1119. [DOI](https://doi.org/10.1038/s41598-024-84670-z), [penerbit](https://www.nature.com/articles/s41598-024-84670-z) | Jurnal, SJR 2025 Q1 | VALID | Relevan untuk deteksi dan grading; hasil pada populasi/protokol berbeda tidak langsung setara dengan ACNE04. |
| [6] | Gazeau et al. (2024), *AcneAI: A new acne severity assessment method using digital images and deep learning*. MICCAI 2024, LNCS 15005, 68–78. [DOI](https://doi.org/10.1007/978-3-031-72086-4_7), [MICCAI](https://papers.miccai.org/miccai-2024/042-Paper2216.html), [PDF](https://papers.miccai.org/miccai-2024/paper/2216_paper.pdf) | Prosiding internasional Springer/MICCAI, bukan jurnal SINTA | VALID | **Terverifikasi sebagai sumber ACNE04-v2.** Sistem paper ini juga memiliki skor severity kontinu 0–100; jangan menyamakan hasil ICC dengan accuracy/QWK. |
| [7] | Kou 2023, judul “LDL for facial age estimation: A survey, TPAMI” belum terverifikasi. Artikel nyata Kou et al. (2023), *Inaccurate Label Distribution Learning*, [arXiv:2302.13000](https://arxiv.org/abs/2302.13000). Alternatif jurnal: Geng (2016), *Label Distribution Learning*, IEEE TKDE 28(7), 1734–1748. [DOI](https://doi.org/10.1109/TKDE.2016.2545658), [PDF](https://palm.seu.edu.cn/xgeng/files/tkde16.pdf) | Entri asli tidak terverifikasi; Geng adalah jurnal; Kou 2023 yang ditemukan preprint | GANTI | Geng sumber lebih langsung untuk konsep LDL/ambiguitas. Kou berfokus pada distribusi label bising. Jangan menukar judul/venue dan menganggap klaim identik. |
| [8] | Hayashi 2021 “Updated clinical guidelines…” J Dermatol 48(3) tidak terverifikasi. Artikel asli: Hayashi, Akamatsu, Kawashima & Acne Study Group (2008), *Establishment of grading criteria for acne severity*. J Dermatol 35(5), 255–260. [DOI](https://doi.org/10.1111/j.1346-8138.2008.00462.x), [PubMed](https://pubmed.ncbi.nlm.nih.gov/18477223/) | Pengganti jurnal internasional, SJR 2025 Q1 (Dermatology) | GANTI, JANGAN HAPUS SUMBER ASLI | Sumber primer definisi severity. Gunakan 2008, bukan mengubah tahun agar terlihat baru. |
| [9] | Wightman, Touvron & Jégou (2021), *ResNet strikes back: An improved training procedure in timm*. [arXiv:2110.00476](https://arxiv.org/abs/2110.00476), [catatan workshop](https://mlanthology.org/neuripsw/2021/wightman2021neuripsw-resnet/) | Preprint/workshop, bukan jurnal terkonfirmasi | VALID secara identitas | Mendukung posisi ResNet sebagai baseline pada konteks 2021 dan pengaruh training recipe. Tidak cukup untuk klaim mutlak bahwa ResNet masih paling unggul pada 2026. |
| [10] | Lin et al. (2022), *KIEGLFN: A unified acne grading framework on face images*. Computer Methods and Programs in Biomedicine 221, 106911. [DOI](https://doi.org/10.1016/j.cmpb.2022.106911), [PubMed](https://pubmed.ncbi.nlm.nih.gov/35640393/) | Jurnal, SJR 2025 Q1 | VALID | Relevan untuk framework grading dan perbandingan literatur. |
| [11] | Lin et al. (2023), *DED: Diagnostic Evidence Distillation for acne severity grading on face images*. Expert Systems with Applications 228, 120312. [DOI](https://doi.org/10.1016/j.eswa.2023.120312), [penerbit](https://www.sciencedirect.com/science/article/pii/S095741742300814X) | Jurnal, SJR 2025 Q1 | VALID | Relevan untuk penggabungan bukti diagnostik; periksa metode dan protokol sebelum mengklaim novelty. |
| [12] | Prokhorov & Kalinin (2024), *Improving Acne Image Grading with Label Distribution Smoothing*. IEEE ISBI. [DOI](https://doi.org/10.1109/ISBI56570.2024.10635668), [IEEE Xplore](https://ieeexplore.ieee.org/document/10635668), [PDF](https://arxiv.org/pdf/2403.00268), [agenda resmi](https://biomedicalimaging.org/2024/oral-sessions-list-2/) | Prosiding internasional IEEE; bukan jurnal TMI/SINTA | VALID | Sumber prior art paling dekat untuk scale-adaptive LDS. Angka baseline 83,70% adalah pelatihan ulang Wu; hasil kombinasi 84,11% ± 1,94. |
| [13] | Shahriar et al. (2026), *LENS-GRF: Permutation-Invariant Lesion Evidence Network with Gated Residual Fusion for Acne Severity Grading and Multi-Rater Clinical Oracle Analysis*. [arXiv ID](https://arxiv.org/abs/2610.00294), [daftar publikasi AMIR Lab](https://www.amirlab.org/publications), [salinan halaman metadata](https://arxiv.cnoctave.top/abs/2610.00294) | Preprint 2026; jurnal belum terkonfirmasi | VALIDASI LANJUTAN | Identitas ditemukan melalui jejak lab dan indeks, tetapi akses langsung versi arXiv tidak menghasilkan metadata lengkap pada pemeriksaan ini. Daftar penulis di jejak publik berbeda; cocokkan versi PDF asli sebelum disitasi. Jangan perlakukan sebagai jurnal. |
| [14] | Bowyer, Aitchison & Ivanova (2025), *Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints*. ICML 2025, PMLR 267, 81143–81184. [prosiding resmi](https://proceedings.mlr.press/v267/bowyer25a.html), [arXiv](https://arxiv.org/abs/2503.01747) | Prosiding konferensi/position paper, bukan jurnal | VALID — UPDATE | Sudah terbit resmi. Konteks LLM, bukan langsung evaluasi tesis acne; perlu justifikasi penerapan statistik pada metrik yang digunakan. |
| [15] | Prokhorov & Kalinin 2024, “Benchmark dataset…” IEEE Transactions on Medical Imaging 43(2), tidak ditemukan cocok. Bukti karya nyata: [12]. | Entri asli tidak terverifikasi | HAPUS | Jangan dipertahankan sebagai studi terpisah. Untuk dataset asli, gunakan Wu et al. ICCV 2019. Untuk LDS dan hasil eksperimen, gunakan [12]. |
| [16] | Punn & Agarwal 2022, “Dilated convolutions…” Medical Image Analysis 78 tidak terverifikasi. Artikel nyata: *Modality specific U-Net variants for biomedical image segmentation: a survey*, Artificial Intelligence Review 55, 5845–5889. [DOI](https://doi.org/10.1007/s10462-022-10152-1), [PubMed](https://pubmed.ncbi.nlm.nih.gov/35250146/) | Entri asli tidak terverifikasi; pengganti survei jurnal nyata | GANTI | Untuk receptive field gunakan Yu & Koltun (ICLR 2016) dan/atau [17] versi jurnal yang secara eksplisit menjelaskan dilated convolution. Punn untuk survei U-Net saja. |
| [17] | Naveed et al. (2024), *AD-Net: Attention-based dilated convolutional residual network with guided decoder for robust skin lesion segmentation*. Neural Computing and Applications 36, 22277–22299. [penerbit Springer](https://link.springer.com/article/10.1007/s00521-024-10362-4), [DOI](https://doi.org/10.1007/s00521-024-10362-4), [arXiv](https://arxiv.org/abs/2409.05420) | Jurnal, SJR 2025 Q1 | VALID — UPDATE | Abstrak jurnal secara eksplisit mendukung perluasan receptive field melalui dilated convolution dan penggunaan spatial attention. Domain skin lesion segmentation (bukan khusus acne). |
| [18] | Ting et al. (2025), *AstroMLab 1: Who wins astronomy jeopardy!?* Astronomy and Computing 51, 100893. [DOI](https://doi.org/10.1016/j.ascom.2024.100893), [penerbit Elsevier](https://www.sciencedirect.com/science/article/pii/S2213133724001082), [arXiv 2024](https://arxiv.org/abs/2407.11194) | Jurnal (SJR 2025 0,598; quartile Q2 dilaporkan indeks sekunder, perlu verifikasi kategori pada SCImago) | VALID — UPDATE/REVIEW | Studi benchmarking LLM astronomi, bukan acne. Jika hanya untuk klaim statistik, validasi apakah prosedur yang dirujuk benar-benar sama; pertimbangkan sumber statistik primer yang lebih langsung. |
| [19] | Zeng et al. (2026), judul versi yang terindeks *Interpretable Image-Level Acne Severity Grading via EfficientNet-B0 Transfer Learning and Grad-CAM*. [arXiv ID](https://arxiv.org/abs/2607.26461), [indeks](https://papers.cool/arxiv/2607.26461) | Preprint 2026; jurnal belum terkonfirmasi | VALIDASI LANJUTAN | Relevan untuk acne grading/QWK; audit ini menemukan jejak indeks dan ringkasan literatur, tetapi tidak mengonfirmasi metadata versi PDF langsung. Jangan masukkan ke tabel jurnal terakreditasi. Periksa ukuran working set, pembagian data, dan potensi ketidaksetaraan protokol. |

## 4. Hayashi: kepastian identitas dan konteks ilmiah

### 4.1 Sumber primer yang benar

Hayashi, N., Akamatsu, H., Kawashima, M., & Acne Study Group. (2008). Establishment of grading criteria for acne severity. *The Journal of Dermatology, 35*(5), 255–260.

- DOI: [10.1111/j.1346-8138.2008.00462.x](https://doi.org/10.1111/j.1346-8138.2008.00462.x)
- [PubMed PMID 18477223](https://pubmed.ncbi.nlm.nih.gov/18477223/)
- [PDF asli Wiley](https://onlinelibrary.wiley.com/doi/pdfdirect/10.1111/j.1346-8138.2007.00403.x-i1)
- [Repositori Fujita Health University](https://pure.fujita-hu.ac.jp/en/publications/establishment-of-grading-criteria-for-acne-severity/)

**Catatan DOI:** halaman Wiley yang ditemukan juga menampilkan pengenal alternatif berakhiran 2007.00403.x-i1, sedangkan PDF asli, PubMed, dan repositori universitas menuliskan DOI 2008.00462.x. Gunakan DOI yang tercetak dalam PDF dan tercatat di PubMed; cocokkan judul, penulis, volume, dan halaman. Jangan menganggap dua pengenal itu sebagai dua paper yang berbeda.

Hayashi memiliki karya panduan klinis lain yang benar-benar nyata, yaitu *Japanese Dermatological Association Guidelines: Guidelines for the treatment of acne vulgaris 2017*, terbit dalam The Journal of Dermatology pada 2018, 45(8), 898–935 ([PubMed](https://pubmed.ncbi.nlm.nih.gov/29782039/), [DOI](https://doi.org/10.1111/1346-8138.14355)). Paper lain itu tidak membuktikan bahwa judul “Updated clinical guidelines…” tahun 2021 dalam tesis adalah sah.

### 4.2 Definisi kelas: wajib dibedakan

| Kelas | Hayashi 2008 (klinis, lesi inflamasi pada setengah wajah) | Wu 2019 (ACNE04, kriteria dataset) |
|---|---|---|
| Mild | 0–5 | 1–5 |
| Moderate | 6–20 | 6–20 |
| Severe | 21–50 | 21–50 |
| Very severe | >50 | >50 |

Hayashi menghitung lesi inflamasi (papula dan pustula), bukan semua komedo dan seluruh jenis lesi. Hubungan antara klasifikasi klinis dan label dataset tidak boleh diasumsikan identik tanpa melihat protokol anotasi. Untuk model tesis yang menghitung semua deteksi, jelaskan bagaimana jenis lesi dan cakupan wajah dipetakan ke target severity.

**Mengapa namanya sering disebut:** Wu et al. menggunakan kriteria Hayashi untuk membangun ACNE04, dan Prokhorov & Kalinin memperbaiki pembelajaran label pada batas kelas yang ditentukan oleh skala yang sama. Dengan demikian, Hayashi adalah sumber klinis primer dari titik awal masalah penelitian, bukan pencipta dataset atau algoritma ML.

Sumber Wu: [IEEE ICCV 2019](https://doi.org/10.1109/ICCV.2019.01074), [PDF resmi CVF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Wu_Joint_Acne_Image_Grading_and_Counting_via_Label_Distribution_Learning_ICCV_2019_paper.pdf), terutama Table 1.

## 5. Prokhorov & Kalinin: yang benar versus yang salah

### 5.1 Identitas resmi

Prokhorov, K., & Kalinin, A. A. (2024). Improving Acne Image Grading with Label Distribution Smoothing. In *2024 IEEE International Symposium on Biomedical Imaging (ISBI)*.

- DOI penerbit: [10.1109/ISBI56570.2024.10635668](https://doi.org/10.1109/ISBI56570.2024.10635668)
- [IEEE Xplore](https://ieeexplore.ieee.org/document/10635668)
- [arXiv metadata](https://arxiv.org/abs/2403.00268) / [PDF penuh](https://arxiv.org/pdf/2403.00268)
- [Program resmi ISBI 2024](https://biomedicalimaging.org/2024/oral-sessions-list-2/)
- [Repositori kode penulis](https://github.com/openface-io/acne-lds)

**Sangat penting:** paper terbit sebagai prosiding IEEE ISBI, bukan IEEE Transactions on Medical Imaging. Entri [15] dalam audit lama tidak boleh dianggap publikasi kedua atau diberi reputasi jurnal TMI.

### 5.2 Verifikasi Table 1, halaman PDF 4; bagian 3.1–3.3

| Metode yang diuji Prokhorov & Kalinin | Accuracy (%, mean ± SD sebagaimana dilaporkan) |
|---|---:|
| Model LDL Wu et al., dilatih ulang oleh Prokhorov & Kalinin | 83,70 ± 1,53 |
| LD smoothing | 83,90 ± 1,48 |
| New class ranges | 83,63 ± 1,32 |
| Kombinasi kedua perubahan | **84,11 ± 1,94** |

Pada bagian 3.2, penulis menjelaskan mereka tidak dapat mereproduksi hasil Wu secara persis, sehingga melatih ulang model LDL dari awal dengan kode sumber, backbone ResNet-50, jadwal training, dan 5-fold cross-validation yang ditetapkan. Oleh karena itu, **83,70% bukan hasil metode baru Prokhorov, dan bukan angka yang boleh begitu saja diklaim sebagai hasil asli Wu.**

Saran kalimat:

> Prokhorov dan Kalinin (2024) melaporkan akurasi 83,70% ± 1,53 untuk model LDL Wu yang dilatih ulang, dan 84,11% ± 1,94 ketika menggabungkan smoothing adaptif terhadap batas kelas dengan pengubahan interval kelas pada cabang klasifikasi, berdasarkan evaluasi ACNE04.

Jangan menulis bahwa kenaikan 0,41 poin persentase ini signifikan secara statistik tanpa uji yang mendukungnya. Untuk tabel SOTA, gunakan angka dengan definisi yang sama, dataset/split yang sama, metrik yang sama, dan protokol evaluasi yang dijelaskan. Jika berbeda, labeli sebagai perbandingan literatur, bukan bukti superioritas eksperimen langsung.

### 5.3 Mengapa paper ini harus sering diperiksa dalam tesis

Paper ini adalah **prior art langsung**, bukan pencipta ACNE04. Ia sudah mengombinasikan LDL dengan smoothing yang menyesuaikan posisi lesion count terhadap batas kelas (skala Hayashi).

Konsekuensi terhadap MA-LDS yang diusulkan:

- Menggunakan smoothing adaptif terhadap ambang hitungan saja bukan novelty karena telah dilakukan Prokhorov & Kalinin.
- Jika novelty adalah **morphology-dependent smoothing** (contoh: parameter smoothing bergantung pada fitur morfologi lesi), buktikan formulanya berbeda dari scale-adaptive LDS terdahulu.
- Jangan mengklaim bahwa kombinasi grading + counting atau LDL + smoothing baru tanpa literatur pembanding.
- Uji ablation minimal: baseline hard label, LDL, scale-adaptive LDS terdahulu (implementasi setara), morphology-adaptive LDS yang diusulkan, serta kontribusi cabang segmentasi/fusion bila memang menjadi komponen penelitian.
- Klaim bahwa pendekatan baru mengungguli [12] belum boleh dibuat sebelum protokol dan hasil statistik diverifikasi.

## 6. Dataset: Wu dan Gazeau, bukan Prokhorov

| Dataset | Sumber primer | Ukuran dan anotasi terverifikasi |
|---|---|---|
| ACNE04 (2019) | Wu et al., *Joint Acne Image Grading and Counting via Label Distribution Learning*, ICCV 2019. [DOI](https://doi.org/10.1109/ICCV.2019.01074), [PDF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Wu_Joint_Acne_Image_Grading_and_Counting_via_Label_Distribution_Learning_ICCV_2019_paper.pdf), [repositori](https://github.com/xpwu95/LDL) | 1.457 gambar; 18.983 bounding box lesi |
| ACNE04-v2 (2024) | Gazeau et al., MICCAI 2024. [PDF resmi](https://papers.miccai.org/miccai-2024/paper/2216_paper.pdf) (halaman 3), [repositori resmi dataset](https://github.com/AIpourlapeau/acne04v2/blob/main/README.md) | 1.204 gambar; 32.443 anotasi; subset bertanda ulang dari ACNE04 |

**Risiko kebocoran data:** ACNE04-v2 bukan dataset eksternal yang sepenuhnya independen, karena menggunakan sebagian gambar ACNE04 yang diberi anotasi ulang. Jika keduanya digabung, cocokkan ID/nama file/hash gambar, jaga citra yang sama agar hanya berada dalam satu split, dan gunakan patient-level grouping jika ID pasien tersedia. Jangan mengklaim external validation independen hanya karena nama dataset berbeda.

## 7. Apakah seluruhnya minimal jurnal SINTA 2?

**Tidak.** SINTA 2 merupakan kategori akreditasi jurnal nasional di Indonesia; quartile Scopus/SCImago adalah sistem pengukuran yang berbeda. Q1/Q2 bukan sinonim SINTA 1/2. Prosiding internasional dapat bereputasi sangat baik, tetapi tetap bukan artikel jurnal.

Rujukan resmi: [FAQ SINTA](https://sinta.kemdiktisaintek.go.id/home/faq), [portal SINTA](https://sinta.kemdiktisaintek.go.id/). Kelayakan terhadap persyaratan tesis bergantung pada pedoman resmi prodi. Audit ini belum memperoleh pedoman tesis S2 ITB STIKOM Bali yang memastikan apakah prosiding internasional, preprint, artikel lama, atau jurnal Scopus diterima.

### 7.1 Posisi venue jurnal yang sudah ditemukan

SJR 2025 digunakan untuk memberikan konteks reputasi terkini, bukan sertifikasi akreditasi SINTA atau bukti quartile historis tiap artikel.

| Referensi | Venue | Quartile SJR 2025/kategori | Bukti |
|---|---|---|---|
| [1] | Computers | Q1 — Computer Networks and Communications | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100886391&tip=sid) |
| [2] | Bioengineering | Q2 — Bioengineering | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100886380&tip=sid) |
| [4] versi terbit | Medical Image Analysis | Q1 — Radiology, Nuclear Medicine and Imaging | [SCImago](https://www.scimagojr.com/journalsearch.php?q=17271&tip=sid) |
| [5] | Scientific Reports | Q1 — Multidisciplinary | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100200805&tip=sid) |
| [10] | Computer Methods and Programs in Biomedicine | Q1 — Software | [SCImago](https://www.scimagojr.com/journalsearch.php?q=23604&tip=sid) |
| [11] | Expert Systems with Applications | Q1 — Engineering (miscellaneous) | [SCImago](https://www.scimagojr.com/journalsearch.php?q=24201&tip=sid) |
| [17] versi terbit | Neural Computing and Applications | Q1 — Software | [SCImago](https://www.scimagojr.com/journalsearch.php?q=24800&tip=sid) |
| [18] versi terbit | Astronomy and Computing | SJR 0,598; Q2 dilaporkan indeks sekunder, belum dikonfirmasi kategori pada SCImago | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100241218&tip=sid), [indeks sekunder](https://researchjournalrank.com/journal/astronomy-and-computing) |
| Pengganti [8] | The Journal of Dermatology | Q1 — Dermatology | [SCImago](https://www.scimagojr.com/journalsearch.php?q=24863&tip=sid) |
| Pengganti [7] (Geng) | IEEE Transactions on Knowledge and Data Engineering | Q1 — Computer Science Applications | [SCImago](https://www.scimagojr.com/journalsearch.php?q=17362&tip=sid) |
| Pengganti [3] (Huang) | Diagnostics | Q2 — Clinical Biochemistry | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100852989&tip=sid) |
| Alternatif [7] (Kou et al., 2025) | IEEE Transactions on Neural Networks and Learning Systems | Q1 — Computer Networks and Communications | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100235616&tip=sid) |
| Pengganti [16] (survei Punn) | Artificial Intelligence Review | Q1 — Linguistics and Language (kategori terbaik yang tampil) | [SCImago](https://www.scimagojr.com/journalsearch.php?q=24141&tip=sid) |
| Tambahan QWK (Cohen) | Psychological Bulletin | Q1 — Psychology (miscellaneous) | [SCImago](https://www.scimagojr.com/journalsearch.php?q=13443&tip=sid) |

### 7.2 Venue yang tidak memenuhi kategori "artikel jurnal" secara literal

| Referensi | Jenis aktual | Status |
|---|---|---|
| [6] Gazeau 2024 | MICCAI, prosiding Springer | Nyata dan sangat relevan sebagai sumber dataset; persetujuan prodi untuk kuota jurnal belum diketahui |
| [12] Prokhorov 2024 | IEEE ISBI, prosiding | Nyata, penting untuk prior art; bukan jurnal TMI |
| [14] Bowyer 2025 | ICML, prosiding PMLR | Nyata, tetapi bukan jurnal; relevansi lintas domain perlu diperiksa |
| [9] Wightman 2021 | Workshop/preprint | Jangan dihitung sebagai jurnal tanpa versi jurnal resmi |
| [13] Shahriar 2026 | Preprint yang teridentifikasi | Versi jurnal belum terkonfirmasi |
| [19] Zeng 2026 | Preprint yang teridentifikasi | Versi jurnal belum terkonfirmasi |

Jika ketentuan kampus berbunyi “minimal SINTA 2 atau jurnal internasional bereputasi”, minta penjelasan tertulis apakah Q1/Q2 Scopus/SJR diterima dan apakah penilaian menggunakan tahun artikel terbit atau tahun pengumpulan. Jika hanya jurnal yang diakui untuk kuota minimum, sumber konferensi yang fundamental dapat dipertahankan sebagai referensi tambahan jika prodi mengizinkan. Jangan mengganti paper asal dataset atau prior art dengan jurnal yang kurang relevan semata-mata untuk menaikkan peringkat daftar pustaka.

## 8. Perbaikan klaim dan rujukan prioritas

| Bagian berdasarkan audit lama | Masalah | Rujukan yang harus digunakan / tindakan |
|---|---|---|
| 1.1, 2.1 | Atribusi ACNE04 ke Prokhorov atau sitasi [15] | Tambahkan Wu 2019 sebagai sumber primer. [12] untuk penggunaan dataset, bukan penciptaannya. |
| 1.3 | Klaim ACNE04-v2 dari [3] | Gazeau et al. 2024 [6] dan repository annotation resmi; jelaskan overlap. |
| 1.1, 2.2.1 | Hayashi 2021 | Ganti ke Hayashi 2008, kutip langsung sumber klinis. Jelaskan lesi inflamasi setengah wajah dan adaptasi ACNE04. |
| 2.2.4 | LDL dan label ambigu [7], [15] | Geng (2016), Wu (2019), Prokhorov (2024). Klaim noise pada distribusi label perlu rujukan khusus, bukan disamakan dengan seluruh fenomena ambiguity. |
| 2.2.2, 3.2.2 | Dilated convolution [16] | Yu & Koltun (2016) [publikasi asli ICLR](https://gfx.cs.princeton.edu/gfx/pubs/Yu_2016_MCA/index.php) dan Naveed et al. 2024 versi jurnal (DOI di atas). |
| 2.2.6, 3.2.6 | QWK [3] | Cohen (1968), *Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit*, Psychological Bulletin 70(4), 213–220. [DOI](https://doi.org/10.1037/h0026256), [PubMed](https://pubmed.ncbi.nlm.nih.gov/19673146/); Huang 2023 untuk penerapan QWK pada ordinal medical grading. Jelaskan bobot kuadratik dan implementasi evaluasi. |
| 4.4 | CLT/interval estimasi, diduga salah kutip [1] | Cocokkan teks asli; El Jurdi 2025 untuk CI segmentasi, Bowyer 2025 untuk konteks LLM Fewer Datapoints bila relevan. Pertimbangkan sumber statistik primer sesuai desain estimasi dan unit sampling. |
| 4.5 | Perbandingan 83,70% dan “SOTA Prokhorov [15]” | Ganti [15] dengan [12]; 83,70% adalah baseline Wu retrained, 84,11% hasil kombinasi. Jangan membandingkan QWK dengan accuracy. |

### 8.1 Rujukan tambahan untuk LDL dan label ambiguity

Geng, X. (2016). Label Distribution Learning. *IEEE Transactions on Knowledge and Data Engineering, 28*(7), 1734–1748. [DOI](https://doi.org/10.1109/TKDE.2016.2545658), [PDF penulis](https://palm.seu.edu.cn/xgeng/files/tkde16.pdf).

Bila tesis secara spesifik membahas *instance-dependent noisy label distributions*, Kou et al. memiliki artikel jurnal lain dengan judul *Instance-Dependent Inaccurate Label Distribution Learning*, IEEE Transactions on Neural Networks and Learning Systems 36(1), 1425–1437, terbit edisi Januari 2025 ([DOI](https://doi.org/10.1109/TNNLS.2023.3329870), [PubMed](https://pubmed.ncbi.nlm.nih.gov/37956010/)). Ini bukan survey facial age estimation maupun paper arXiv yang sama secara otomatis.

## 9. Checklist sebelum menyerahkan tesis

- [ ] Ganti lima entri bermasalah [3], [7], [8], [15], [16] dengan sumber primer terverifikasi atau hapus klaim yang tidak didukung.
- [ ] Masukkan Wu 2019 secara langsung ke daftar referensi (bukan hanya melalui sitasi sekunder).
- [ ] Gunakan DOI versi terbit [4], [17], [18] dan versi PMLR untuk [14].
- [ ] Gunakan nama penulis yang benar: **Nobukazu Hayashi**, tahun 2008; cek definisi jumlah lesi dan cakupan wajah.
- [ ] Pertahankan Prokhorov & Kalinin sebagai prior art; jangan mencantumkan entri TMI yang tidak terverifikasi.
- [ ] Audit protokol dan data pada MA-LDS, termasuk overlap ACNE04 dan ACNE04-v2.
- [ ] Periksa versi PDF asli [13] dan [19], penulis, tanggal, venue, metode, dan data split.
- [ ] Cocokkan setiap kalimat penting dalam naskah dengan halaman/bagian/tabel dari sumber yang dirujuk.
- [ ] Verifikasi aturan prodi tentang batas tahun, persentase jurnal terakreditasi, status Scopus, prosiding dan preprint.
- [ ] Lakukan renumbering daftar pustaka setelah semua perubahan, bukan sebelum.
- [ ] Periksa akhir agar tidak ada DOI yang merujuk judul lain, duplikasi paper, atau klaim hasil tanpa protokol perbandingan.

## 10. Putusan akhir

**Status: belum siap diserahkan tanpa revisi sitasi.** Namun, masalah ini dapat diperbaiki tanpa menghapus Hayashi dan Prokhorov dari landasan teori: kedua sumber sah dan fundamental untuk penelitian ini. Yang harus dihapus atau diganti adalah entri bibliografi yang tidak dapat dibuktikan; yang harus dikoreksi adalah klaim yang bergantung pada entri tersebut.

Prioritaskan **keabsahan, ketepatan klaim, serta integritas perbandingan** di atas sekadar tahun terbit atau reputasi venue. Publikasi klasik dapat diperlukan sebagai sumber primer dan publikasi konferensi dapat menjadi prior art penting, tetapi keduanya tidak otomatis memenuhi kuota jurnal prodi. Status final kepatuhan institusional memerlukan pedoman prodi dan daftar pustaka/naskah asli lengkap.
