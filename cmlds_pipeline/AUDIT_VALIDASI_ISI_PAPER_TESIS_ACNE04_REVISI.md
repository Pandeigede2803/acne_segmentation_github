# Audit Validasi Isi Paper Tesis ACNE04 dan ACNE04-v2

**Tanggal audit:** 20 Desember 2026  
**Fokus:** Kecocokan antara klaim naskah dan isi publikasi, bukan sekadar keberadaan DOI atau judul.  
**Topik tesis:** Hybrid acne severity grading, lesion segmentation/counting, ResNet-50, Dilated U-Net + Spatial Attention, AMFM, dan MA-LDS.

Dokumen ini melengkapi audit daftar pustaka dan rekomendasi publikasi 2022–2026 sebelumnya. Dokumen ini tidak mengubah naskah tesis atau dokumen audit lama secara otomatis. Tautan PDF yang tersedia diberikan bersama tautan penerbit/DOI; tidak semua paper berakses terbuka.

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

## 1. Ringkasan keputusan

| Prioritas | Publikasi | Status validasi isi | Tindakan |
|---|---|---|---|
| Tinggi | Liu et al. (2024), SS-ALDL | Terverifikasi melalui abstrak dan cuplikan penerbit | Pertahankan klaim grading/counting dan kontribusi LDL; jangan menambahkan angka yang belum dicek. |
| Tinggi | Qu et al. (2026), CFGF | Sebagian | Pertahankan deskripsi metode; tunda angka SOTA sampai bagian hasil dan protokol PDF dibaca. |
| Tinggi | Gazeau et al. (2024), AcneAI | Terverifikasi | Pertahankan sumber ACNE04-v2; jelaskan anotasi lingkaran dan hubungan subset. |
| Tinggi | Shahriar et al. (2026), LENS-GRF | Terverifikasi dengan kualifikasi | Pertahankan angka 80,82%; jelaskan duplikat, batas evaluasi dan status preprint. |
| Tinggi | Zeng et al. (2026) | Terverifikasi dengan kualifikasi | Pertahankan 93,5% dengan n = 2.983; jangan bandingkan langsung dengan ACNE04 asli. |
| Tinggi | Gao et al. (2025), AcneDGNet | Angka benar; interpretasi perlu koreksi | 91,2% pada 147 citra, menggunakan AGS, bukan Hayashi. |
| Tinggi | Chen et al. (2025), FF-PLL | Angka benar; deskripsi perlu koreksi | 87,33% pada 292 citra; AFSS merupakan segmentasi kulit wajah. |
| Tinggi | Alzahrani et al. (2022) | Klaim segmentasi lesi keliru | Koreksi menjadi regresi density map untuk counting. |
| Sedang | Lin et al. (2022), KIEGLFN | Angka valid; detail fold belum lengkap | 84,52%; 5-fold didukung systematic review, identitas fold belum diperiksa. |
| Sedang | Lin et al. (2023), DED | Angka dan peran teacher valid; protokol belum lengkap | 86,06%; jangan nyatakan 5-fold resmi tanpa bukti primer. |
| Sedang | Naveed et al. (2024), AD-Net | Terverifikasi melalui abstrak | Gunakan untuk dilated convolution dan spatial attention pada lesi kulit secara umum. |
| Sedang | El Jurdi et al. (2025) | Terverifikasi | Gunakan untuk CI/bootstrap dalam evaluasi segmentasi medis; jangan salah atribusikan domain. |
| Sedang | Hayashi et al. (2008) | Terverifikasi | Pertahankan sumber primer jika institusi mengizinkan; jelaskan ambang dan jenis lesi. |
| Pencocokan | Huang (2023), Prokhorov (2024), Bowyer (2025), Ting (2024) | Pengguna telah memeriksa bagian relevan | Tautan dan batas atribusi disediakan; bukan audit ulang isi lengkap. |

## 2. Audit prioritas tinggi — bukti dan tautan

### 2.1 Liu et al. (2024) — SS-ALDL

**Penulis:** Wenjie Liu, Lei Zhang, Jianwei Zhang, Jiaqi Li, Junyou Wang, Xian Jiang.

**Judul:** SS-ALDL: Consistency-based semi-supervised label distribution learning for acne severity classification.  
**Venue:** Applied Soft Computing, 167, 112254.

- [DOI / paper resmi](https://doi.org/10.1016/j.asoc.2024.112254)
- [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1568494624010287)
- [Repositori kode penulis](https://github.com/JeaneyLau/semi-supervised-LDL)

**Lokasi bukti:** abstrak, cuplikan metodologi dan bagian dataset pada penerbit.

**Hasil:** benar menggunakan ACNE04 untuk grading dan counting. Kerangka menghubungkan distribusi severity, distribusi jumlah lesi, dan distribusi severity yang diturunkan dari jumlah lesi. Pembelajaran semi-supervised menggunakan konsistensi representasi/fitur untuk memanfaatkan data tidak berlabel.

**Revisi yang aman:**

> Liu et al. (2024) mengembangkan SS-ALDL yang mengintegrasikan distribusi label tingkat keparahan dan jumlah lesi melalui pembelajaran semi-supervised berbasis konsistensi.

**Batas:** hasil numerik, konfigurasi loss lengkap, dan protokol eksperimen belum disahkan dari PDF lengkap. Jangan menyamakan consistency-based LDL dengan smoothing yang menggunakan morfologi lesi tanpa membaca formula lengkap. Joint grading/counting dengan LDL bukan novelty baru.

### 2.2 Qu et al. (2026) — CFGF

**Judul:** A coarse-to-fine framework for facial acne grading and lesion counting.  
**Venue:** Biomedical Signal Processing and Control, 112 (Part D), 108644.

- [DOI / paper resmi](https://doi.org/10.1016/j.bspc.2025.108644)
- [ScienceDirect — artikel](https://www.sciencedirect.com/science/article/pii/S1746809425011553)
- [ScienceDirect — abstrak](https://www.sciencedirect.com/science/article/abs/pii/S1746809425011553)

**Lokasi bukti:** abstrak, cuplikan bagian Datasets dan evaluasi ACNE04.

**Hasil:** kerangka CFGF menggunakan fitur multiskala CNN untuk coarse grading (kelompok keparahan rendah/tinggi) dan estimasi jumlah lesi. Hasil coarse grading mengarahkan fitur ke classifier fine-level. Ada modul FR1D dan scheduler VLLR. ACNE04 digunakan untuk jerawat, APTOS 2019 untuk domain retinopati.

**Revisi yang aman:**

> Qu et al. (2026) mengembangkan kerangka coarse-to-fine untuk mengintegrasikan grading dan estimasi jumlah lesi pada ACNE04 dengan klasifikasi hierarkis.

**Belum terverifikasi:** angka accuracy, MAE counting, pembagian train/validation/test, metode pemilihan checkpoint, dan apakah menggunakan fold yang sama dengan tesis. Tulis **NR — belum diverifikasi** pada tabel kerja, bukan angka perkiraan. Akses PDF lengkap melalui perpustakaan kampus sebelum menyatakan SOTA.

### 2.3 Gazeau et al. (2024) — AcneAI / ACNE04-v2

**Judul:** AcneAI: A New Acne Severity Assessment Method Using Digital Images and Deep Learning.  
**Venue:** MICCAI 2024, prosiding Springer, pp. 68–78.

- [DOI / paper resmi](https://doi.org/10.1007/978-3-031-72086-4_7)
- [PDF resmi MICCAI](https://papers.miccai.org/miccai-2024/paper/2216_paper.pdf)
- [Repositori resmi ACNE04-v2, termasuk JSON anotasi](https://github.com/AIpourlapeau/acne04v2)

**Lokasi bukti:** PDF §3.2 dan bagian data availability; README repositori resmi menjelaskan statistik dan format anotasi.

**Hasil:**

- ACNE04-v2 berisi **1.204 citra** dan **32.443 anotasi lesi**, menurut repositori penulis.
- Merupakan subset dari ACNE04 yang diseleksi dan dianotasi ulang; bukan kohort eksternal independen.
- Format anotasi yang dirilis berupa pusat koordinat dan radius lingkaran untuk tiap lesi.
- AcneAI mencakup segmentasi, penilaian lesi individual, dan agregasi menjadi skor keparahan kontinu 0–100.

**Revisi yang aman:**

> Gazeau et al. (2024) memperbarui anotasi pada subset ACNE04 dan merilis ACNE04-v2, yang mencakup 1.204 citra dan 32.443 anotasi lesi berbasis koordinat pusat dan radius.

**Risiko penting:** jika lingkaran dirasterisasi menjadi mask untuk Dilated U-Net, definisikan sebagai pseudo-mask berbasis anotasi lingkaran, bukan ground truth kontur piksel manual. Jika menilai Dice/IoU terhadap pseudo-mask, hasil menunjukkan kecocokan terhadap anotasi tersebut. Atur split berdasarkan ID citra induk sebelum menyebarkan ACNE04 dan ACNE04-v2 ke partisi berbeda; hindari satu citra identik berada di train dan test.

### 2.4 Shahriar et al. (2026) — LENS-GRF

**Judul:** LENS-GRF: Permutation-Invariant Lesion Evidence Network with Gated Residual Fusion for Acne Severity Grading and Multi-Rater Clinical Oracle Analysis.  
**Venue:** arXiv:2610.00294 (preprint; judul/penomoran tabel dapat berubah antarversi).

- [Halaman arXiv](https://arxiv.org/abs/2610.00294)
- [PDF arXiv](https://arxiv.org/pdf/2610.00294)
- [Salinan PDF yang dapat dibaca saat audit](https://arxiv.cnoctave.top/pdf/2610.00294) — mirror, bukan laman resmi penerbit.

**Lokasi bukti pada versi PDF 17 halaman yang diperiksa:** §2.2 dan Tabel 2 (split), §3.1.2 dan Tabel 4 (hasil), §3.1.3 (threshold), §3.1.4 (duplikat), §3.2.4 dan Tabel 7 (uji berpasangan eksternal).

| Parameter | Hasil |
|---|---:|
| Dataset ACNE04 | 1.457 citra |
| Training | 1.049 |
| Validation | 116 |
| Testing | 292 |
| Skema split | Sekitar 72/8/20 |
| Accuracy otomatis | 80,82% |
| Macro-F1 | 0,7877 |
| QWK | 0,8807 |
| Balanced accuracy | 78,92% |

**Audit duplikat:** 15 pasangan file identik lintas partisi berdasarkan SHA-256: 10 train–test, tiga train–validation, dan dua validation–test. Lima pasangan memiliki label severity yang bertentangan. Peneliti mempertahankan split yang diuji; duplikat tersebut tidak dihapus secara retrospektif. Besar pengaruhnya terhadap akurasi tidak dikuantifikasi. Audit hash juga tidak memastikan independensi pasien atau mengidentifikasi seluruh near-duplicate.

**Uji statistik:** exact McNemar dengan koreksi Holm, pada subset eksternal PLSBRACNE01 yang sama (148 subjek) untuk perbandingan model/oracle. Jangan mengatakan bahwa seluruh selisih akurasi internal ACNE04 telah terbukti signifikan berdasarkan uji ini. Pemilihan threshold detektor dilakukan secara retrospektif, sehingga independensinya dari hasil test tidak dapat dijamin.

**Hasil oracle bukan hasil otomatis:** rata-rata 95,89% dengan kotak lesi ground truth tidak boleh ditampilkan sebagai akurasi pipeline otomatis. Performa eksternal otomatis pada kohort lengkap 200 subjek sebesar 35%, menunjukkan batas transfer lintas domain/kriteria.

**Revisi yang aman:**

> Shahriar et al. (2026) melaporkan akurasi 80,82% pada evaluasi internal ACNE04, dengan macro-F1 0,7877 dan QWK 0,8807, serta mengidentifikasi pasangan citra identik lintas partisi yang sebagian memiliki label severity berbeda.

**Hapus:** klaim "satu-satunya penelitian yang melaporkan macro-F1 dan QWK". Zeng (2026) turut melaporkan kedua metrik. Klaim keunikan kombinasi uji statistik juga memerlukan tinjauan yang lebih luas. Cantumkan nomor versi arXiv dan tanggal akses ketika memasukkan paper ini ke tesis.

### 2.5 Zeng et al. (2026) — EfficientNet-B0 dan Grad-CAM

**Judul:** Interpretable Image-Level Acne Severity Grading via EfficientNet-B0 Transfer Learning and Grad-CAM: An Open, Cross-Platform Reference Implementation Validated on the ACNE04 Benchmark.  
**Venue:** arXiv:2607.26461 (preprint).

- [Halaman arXiv](https://arxiv.org/abs/2607.26461)
- [PDF arXiv](https://arxiv.org/pdf/2607.26461)
- [Salinan PDF 22 halaman yang dapat dibaca saat audit](https://zga-arxiv.unionpdf.com/pdf/2607.26461) — mirror.

**Lokasi bukti:** abstrak, §2.1 (variasi penilai), §3.1 dan Tabel 1 (dataset), §3.5 (metrik), bagian hasil dan pembahasan.

| Parameter | Hasil |
|---|---:|
| Korpus ACNE04 yang diperluas | 2.983 citra |
| Train / validation / test | 2.088 / 447 / 448 |
| Split stratified | 70/15/15 |
| Random seed | 42 |
| Accuracy | 93,5% |
| Macro-F1 | 0,944 |
| QWK | 0,956 |
| CI 95% accuracy | 91,3%–95,6% |
| CI 95% macro-F1 | 92,4%–96,2% |
| CI 95% QWK | 0,935–0,973 |

**Temuan:** korpus yang digunakan dilaporkan telah dideduplikasi dan mencakup subset resolusi 1024 tambahan. Paper juga menyebut verifikasi pada rilis kanonik 1.457 citra menggunakan MATLAB, tetapi angka 93,5% di atas berasal dari korpus 2.983 citra, bukan hasil 5-fold standar ACNE04. Dengan demikian, 91,3%–95,6% adalah interval kepercayaan dari hasil 93,5%, bukan rentang akurasi beberapa metode.

**Variasi antar-penilai:** abstrak menjelaskan bahwa penilaian manual pada skala IGA, GEA, atau Hayashi dipengaruhi variasi antar-penilai dan kondisi pengambilan gambar. §2.1 mengaitkan perbedaan skala dengan potensi pergeseran penilaian. Ini merupakan latar belakang yang mereka bahas, bukan bukti bahwa mereka mengukur inter-rater variability secara langsung atas semua citra ACNE04.

**Kalimat parafrasa yang aman:**

> Penilaian keparahan jerawat secara manual masih dapat dipengaruhi variasi antar-penilai dan kondisi pengambilan citra (Zeng et al., 2026).

**Batas:** perlu memeriksa implementasi deduplikasi dan pengelompokan gambar lintas resolusi sebelum menyatakan tidak ada leakage. Tidak ada dasar untuk menuduh studi ini mengalami leakage hanya dari besarnya akurasi. Jangan bandingkan skor 93,5% langsung dengan 1.457 citra kanonik.

### 2.6 Gao et al. (2025) — AcneDGNet

**Judul:** Evaluation of an acne lesion detection and severity grading model for Chinese population in online and offline healthcare scenarios.  
**Venue:** Scientific Reports, 15, 1119.

- [DOI / paper resmi](https://doi.org/10.1038/s41598-024-84670-z)
- [Full-text resmi di PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC11706930/)
- [PubMed](https://pubmed.ncbi.nlm.nih.gov/39774300/)

**Lokasi bukti:** Table 1 (jumlah citra menurut dataset dan stage), Table 3 (hasil retrospektif), bagian metode grading dan Discussion (AGS).

| Parameter | Hasil |
|---|---:|
| Data ACNE04 untuk development | 586 |
| Data ACNE04 untuk evaluation | 147 |
| Total subset ACNE04 | 733 |
| Accuracy ACNE04 | 91,2% |

**Temuan:** angka 91,2% benar. Model memakai Acne Grading System (AGS) yang digunakan di China; dataset dan tugas tidak identik dengan Hayashi empat kelas. Model development juga memanfaatkan dataset lain. Nilai 91,2% adalah hasil subset ACNE04 pada evaluasi retrospektif offline, bukan accuracy 1.457 citra ACNE04 kanonik.

**Revisi Tabel 2.1:**

> Gao et al. (2025) — AcneDGNet; subset ACNE04 (733 citra, 147 citra uji), standar AGS, akurasi 91,2%; tidak langsung sebanding dengan grading Hayashi.

### 2.7 Chen et al. (2025) — FF-PLL

**Judul:** Feature Feedback-Based Pseudo-Label Learning for Multi-Standards in Clinical Acne Grading.  
**Venue:** Bioengineering, 12(4), 342.

- [DOI / paper resmi](https://doi.org/10.3390/bioengineering12040342)
- [Full-text penerbit](https://www.mdpi.com/2306-5354/12/4/342)
- [PDF penerbit](https://www.mdpi.com/2306-5354/12/4/342/pdf)

**Lokasi bukti:** §4.1 dan Table 3 (jumlah data), §4.3 serta Table 7 dan Table 10 (accuracy); bagian AFSS, Figure 4 dan §4.5.2 (jenis segmentasi).

- ACNE04: 1.457 citra.
- Training/development: 1.165 citra; test: 292 citra (sekitar 80/20).
- Accuracy: **87,33%** pada konfigurasi utama.
- All-Facial Skin Segmentation (AFSS) merupakan encoder–decoder adaptasi LinkNet untuk memisahkan kulit wajah dari elemen nonkulit dan latar. Paper mengklaim segmentasi kulit yang lebih halus daripada alternatif tertentu; istilah "kasar" bukan deskripsi yang aman.

**Revisi yang aman:**

> Chen et al. (2025) menerapkan AFSS untuk segmentasi area kulit wajah dan pengurangan gangguan latar sebagai pendukung acne severity grading pada ACNE04, dengan akurasi 87,33% pada 292 citra uji.

**Hapus:** pernyataan bahwa AFSS adalah segmentasi lesi individual, atau menyebutnya kasar tanpa definisi dan bukti pembanding. Catat bahwa training mencakup kerangka semi-supervised, dan jangan menduga proporsi labeled/unlabeled hanya dari split 80/20.

### 2.8 Alzahrani et al. (2022) — prioritas koreksi tertinggi

**Judul:** Attention Mechanism Guided Deep Regression Model for Acne Severity Grading.  
**Venue:** Computers, 11(3), 31.

- [DOI / paper resmi](https://doi.org/10.3390/computers11030031)
- [Full-text penerbit](https://www.mdpi.com/2073-431X/11/3/31)
- [PDF penerbit, halaman 6 — metode dilated U-Net](https://www.mdpi.com/2073-431X/11/3/31/pdf?version=1645589652#page=6)
- [PDF penerbit, halaman 7 — Figure 2 dan protokol](https://www.mdpi.com/2073-431X/11/3/31/pdf?version=1645589652#page=7)

**Lokasi bukti:** metode, Figure 2, persamaan (2)–(3), §4 hasil.

Dilated U-Net berperan sebagai regressor peta kepadatan, dibantu attention dari bounding box Faster R-CNN. Keluaran akhir adalah density map dan digunakan untuk memperkirakan jumlah lesi. U-Net adalah arsitektur yang berasal dari segmentasi, tetapi pemakaiannya dalam paper ini bukan segmentasi kontur tiap lesi.

**Klaim di §2.2.2 yang perlu dihapus:** "Dilated convolution telah digunakan dalam segmentasi lesi jerawat oleh Alzahrani et al. (2022)."

**Pengganti:**

> Alzahrani et al. (2022) memanfaatkan dilated convolution dalam regresi peta kepadatan yang dipandu attention untuk penghitungan lesi jerawat.

**Implikasi:** tetap relevan sebagai prior art dilated U-Net + attention dalam analisis jerawat. Jangan menggunakan perbedaan nama arsitektur semata sebagai bukti novelty model tesis.

## 3. Audit prioritas sedang

### 3.1 Lin et al. (2022) — KIEGLFN

**Judul:** KIEGLFN: A unified acne grading framework on face images.  
**Venue:** Computer Methods and Programs in Biomedicine, 221, 106911.

- [DOI / paper resmi](https://doi.org/10.1016/j.cmpb.2022.106911)
- [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0169260722002930)
- [PubMed](https://pubmed.ncbi.nlm.nih.gov/35640393/)
- [Kode resmi](https://github.com/linyi0604/KIEGLFN)
- [Systematic review 2025 yang memuat angka dan protokol](https://www.mdpi.com/2075-4426/15/6/238)

**Hasil:** accuracy 84,52% pada ACNE04 dan 59,35% pada PLSBRACNE01. Systematic review mencantumkan 5-fold CV pada ACNE04. KIEGLFN menggunakan key information enhancement dan global–local fusion. Jangan menyamakan mekanismenya dengan DED teacher–student tahun 2023.

**Batas:** identitas fold resmi, seed dan split tiap fold belum diperiksa langsung di PDF primer. Tulis "5-fold CV, dilaporkan dalam systematic review" sampai bukti primer tersedia.

### 3.2 Lin et al. (2023) — DED

**Judul:** DED: Diagnostic Evidence Distillation for acne severity grading on face images.  
**Venue:** Expert Systems with Applications, 228, 120312.

- [DOI / paper resmi](https://doi.org/10.1016/j.eswa.2023.120312)
- [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S095741742300814X)
- [Kode resmi](https://github.com/linyi0604/DED-Diagnostic-Evidence-Distillation-for-Acne-Severity-Grading-on-Face-Images)
- [Systematic review 2025](https://www.mdpi.com/2075-4426/15/6/238)

**Hasil:** accuracy **86,06%** pada ACNE04; 67,56% pada PLSBRACNE01. Teacher network memanfaatkan bukti diagnostik yang tersedia saat training untuk membantu student, dengan subtask joint learning. Student dapat melakukan grading tanpa menyediakan anotasi lesi manual saat inference.

**Batas:** systematic review menyebut hold-out pada kedua dataset. Klaim "5-fold resmi yang identik" belum bisa disahkan; perlu bagian eksperimen PDF primer dan/atau code split. Jangan menyimpulkan angka Lin 2022 dan Lin 2023 langsung sebanding hanya karena nama ACNE04 sama.

### 3.3 Naveed et al. (2024) — AD-Net

**Judul:** AD-Net: Attention-based dilated convolutional residual network with guided decoder for robust skin lesion segmentation.  
**Venue:** Neural Computing and Applications, 36, 22277–22299.

- [DOI / paper resmi](https://doi.org/10.1007/s00521-024-10362-4)
- [Springer](https://link.springer.com/article/10.1007/s00521-024-10362-4)
- [Preprint](https://arxiv.org/abs/2409.05420)
- [PDF preprint](https://arxiv.org/pdf/2409.05420)

**Lokasi bukti:** abstrak dan deskripsi arsitektur.

**Hasil:** residual block menggunakan dilated convolution dengan dilation rate bervariasi untuk memperluas receptive field. ASFEB meningkatkan informasi fitur spasial pada skip connection, disertai guided decoder.

**Kalimat aman:**

> Naveed et al. (2024) menggabungkan dilated convolution dan mekanisme attention pada fitur spasial dalam arsitektur segmentasi lesi kulit.

**Batas:** penelitian terkait segmentasi lesi kulit secara umum, bukan bukti spesifik bahwa metode tersebut telah divalidasi pada acne lesion segmentation atau ACNE04. Gunakan versi jurnal 2024 sebagai sitasi utama.

### 3.4 El Jurdi et al. (2025) — CI/bootstrap

**Judul:** Confidence intervals for performance estimates in brain MRI segmentation.  
**Venue:** Medical Image Analysis, 103, 103565.

- [DOI / paper resmi](https://doi.org/10.1016/j.media.2025.103565)
- [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1361841525001124)
- [PubMed](https://pubmed.ncbi.nlm.nih.gov/40367699/)
- [Preprint dan versi revisi](https://arxiv.org/abs/2307.10926)
- [PDF preprint](https://arxiv.org/pdf/2307.10926)

**Lokasi bukti:** abstrak, bagian metode bootstrap dan confidence interval; preprint revisi 2025.

**Hasil:** memperlihatkan pentingnya CI untuk estimasi performa segmentasi medis dan membandingkan pendekatan parametrik dengan bootstrap. Eksperimen dilakukan pada segmentasi MRI 3D dengan Dice dan Hausdorff distance; penarikan ulang sampel dilakukan pada unit evaluasi/subjek.

**Kalimat aman untuk §2.2.7:**

> Confidence interval dapat digunakan untuk mengungkap ketidakpastian estimasi performa model pada data uji yang terbatas. El Jurdi et al. (2025) membahas pendekatan parametrik dan bootstrap pada evaluasi segmentasi medis.

**Batas:** jangan menyatakan paper ini secara khusus membahas bootstrap QWK pada ACNE04. Bila menggunakan bootstrap untuk accuracy, macro-F1 dan QWK, hitung ulang metrik pada sampel ulang yang sesuai dengan unit independen; gunakan patient-level/group-level bootstrap bila citra berulang dari pasien yang sama teridentifikasi. Untuk selisih antarmodel pada test set yang sama, gunakan resampling berpasangan. Sitasi versi jurnal 2025, bukan hanya preprint tahun 2023.

### 3.5 Hayashi et al. (2008) — sumber definisi klinis

**Judul:** Establishment of grading criteria for acne severity.  
**Venue:** The Journal of Dermatology, 35(5), 255–260.

- [DOI / paper resmi](https://doi.org/10.1111/j.1346-8138.2007.00403.x-i1)
- [Wiley — artikel primer dan Table 5](https://onlinelibrary.wiley.com/doi/10.1111/j.1346-8138.2007.00403.x-i1) · [PubMed — metadata DOI bermasalah; gunakan DOI Wiley](https://pubmed.ncbi.nlm.nih.gov/18477223/)
- [Wu et al. (2019), PDF primer ACNE04 — Table 1, halaman 5](https://openaccess.thecvf.com/content_ICCV_2019/papers/Wu_Joint_Acne_Image_Grading_and_Counting_via_Label_Distribution_Learning_ICCV_2019_paper.pdf#page=5)
- [Systematic review 2025 sebagai pendukung terbaru](https://pmc.ncbi.nlm.nih.gov/articles/PMC12194645/)

| Severity | Hayashi klinis 2008 | Kriteria dataset Wu/ACNE04 2019 |
|---|---:|---:|
| Mild | 0–5 | 1–5 |
| Moderate | 6–20 | 6–20 |
| Severe | 21–50 | 21–50 |
| Very severe | >50 | >50 |

**Hasil:** Hayashi adalah sumber nyata dan primer. Paper menemukan hubungan penilaian global dengan jumlah lesi inflamasi berupa papula dan pustula pada separuh wajah, bukan dengan jumlah komedo. ACNE04 menggunakan rentang mild dimulai dari 1 pada tabel dataset. Angka 0–5 dan 1–5 adalah rentang jumlah lesi, bukan nomor kelas model.

**Klaim yang aman:**

> Skala Hayashi membagi keparahan menjadi empat kategori berdasarkan jumlah papula dan pustula pada separuh wajah. Dalam ACNE04, rentang kelas mild pada definisi dataset dimulai dari satu lesi.

Jangan mengasumsikan total bounding box segala jenis lesi selalu setara dengan jumlah inflamasi klinis Hayashi. Untuk output classifier pilih definisi label aktual dataset; bedakan prediksi grade dataset dan pengukuran klinis.

## 4. Paper yang telah dibaca pengguna — tautan dan batas atribusi

| Paper | URL resmi / PDF | Catatan |
|---|---|---|
| Huang et al. (2023), Identifying the Key Components in ResNet-50 for Diabetic Retinopathy Grading from Fundus Images | [DOI](https://doi.org/10.3390/diagnostics13101664) · [Penerbit](https://www.mdpi.com/2075-4418/13/10/1664) · [PDF](https://www.mdpi.com/2075-4418/13/10/1664/pdf) | §2.3 QWK dan penggunaan ResNet-50. Domain retinopati; bukan acne. |
| Prokhorov & Kalinin (2024), publikasi ISBI | [DOI resmi](https://doi.org/10.1109/ISBI56570.2024.10635668) · [arXiv](https://arxiv.org/abs/2403.00268) · [PDF](https://arxiv.org/pdf/2403.00268) | Tabel 1 sudah dibaca pengguna. Prior art scale-adaptive LDS. Merupakan prosiding, bukan artikel IEEE Transactions on Medical Imaging. |
| Bowyer et al. (2025) | [arXiv](https://arxiv.org/abs/2503.01747) · [PDF](https://arxiv.org/pdf/2503.01747) | Pengguna telah melihat pembahasan/kutipan Wilson. Status terbit jurnal belum ditetapkan dalam audit ini. |
| Ting et al. (2024), AstroMLab 1 | [arXiv](https://arxiv.org/abs/2407.11194) · [PDF](https://arxiv.org/pdf/2407.11194) | Pengguna telah melihat pembahasan/kutipan Wilson. Periksa versi penerbit jika tersedia. |

**Catatan Prokhorov:** berdasarkan audit sebelumnya, angka 83,70% pada Tabel 1 merupakan hasil Wu et al. yang dilaporkan ulang, bukan hasil model Prokhorov sendiri; angka 83,90 dan 84,11 ± 1,94 adalah konfigurasi yang berbeda. Cocokkan kembali label kolom dan konfigurasi dari PDF sebelum mengambil angka. Jangan menggunakan entri fiktif "Benchmark dataset ... IEEE TMI 43(2)". DOI di atas adalah publikasi ISBI yang dimaksud.

**Catatan Wilson:** Wilson interval untuk proporsi (misalnya accuracy pada observasi Bernoulli yang independen) tidak otomatis sesuai untuk QWK, macro-F1, atau korelasi repeated views. Untuk perbedaan model gunakan prosedur yang cocok dengan desain berpasangan. Jangan menyatakan Bowyer/Ting sebagai penemu Wilson interval.

## 5. Matriks perbaikan Tabel 2.1 (SOTA / related work)

NR = nilai atau detail belum berhasil diverifikasi, bukan berarti paper tidak melaporkannya.

| Studi | Dataset / kriteria | Protokol | Accuracy | Macro-F1 | QWK | Kelayakan dibandingkan langsung |
|---|---|---|---:|---:|---:|---|
| Lin 2022 | ACNE04 (1.457), Hayashi-oriented | 5-fold berdasarkan review; fold identik belum diperiksa | 84,52% | NR | NR | Kandidat pembanding; verifikasi fold primer. |
| Lin 2023 | ACNE04 (1.457), Hayashi-oriented | Detail primer belum diperiksa; review menyebut hold-out | 86,06% | NR | NR | Kandidat pembanding; jangan mengasumsikan 5-fold. |
| Liu 2024 | ACNE04 | Belum diperiksa lengkap | NR | NR | NR | Prior art LDL; perlu PDF untuk angka. |
| Gazeau 2024 | ACNE04 / ACNE04-v2, skor kontinu AcneAI | Endpoint berbeda | NR | NR | NR | Pembanding metode/dataset, bukan ranking akurasi Hayashi. |
| Chen 2025 | ACNE04 (1.457), Hayashi-oriented | 1.165/292, hold-out | 87,33% | NR | NR | Bandingkan dengan syarat split dan training identik. |
| Gao 2025 | Subset ACNE04 (733), AGS | 586 development / 147 testing | 91,2% | NR | NR | Tidak langsung sebanding: label dan dataset berbeda. |
| Qu 2026 | ACNE04 | NR | NR | NR | NR | Prior art grading/counting; angka tunggu PDF. |
| Shahriar 2026 | ACNE04 (1.457), Hayashi-oriented | 1.049/116/292; duplikat ditemukan | 80,82% | 0,7877 | 0,8807 | Dengan kualifikasi duplikat, threshold retrospektif, dan preprint. |
| Zeng 2026 | Korpus ACNE04 diperluas (2.983) | 2.088/447/448 | 93,5% | 0,944 | 0,956 | Tidak langsung sebanding: korpus dan split berbeda; preprint. |

**Aturan:** jangan mengurutkan angka lintas standar dan split sebagai leaderboard tunggal. Sebut tabel sebagai "Perbandingan studi terkait dengan protokol heterogen" jika belum dilakukan reproduksi menggunakan protokol yang sama. Sediakan tabel terpisah untuk benchmarking terkendali yang menggunakan split, data, kriteria label, metric definition, dan informasi input inference yang identik. Jangan memasukkan hasil oracle/ground-truth-assisted ke kolom hasil otomatis.

## 6. Dampak terhadap novelty tesis

| Prior art | Implikasi |
|---|---|
| Wu 2019 dan Liu 2024 | Joint severity grading, lesion counting dan LDL sudah ada. |
| Alzahrani 2022 | Dilated U-Net + attention sudah digunakan untuk acne density regression. |
| Gazeau 2024 | Segmentasi lesi dan agregasi severity sudah diteliti. |
| Prokhorov 2024 | Scale-adaptive LDS sudah menjadi prior art penting. |
| Qu 2026 | Coarse-to-fine grading dan counting sudah diteliti. |
| Shahriar 2026 | Fusi evidence lesi dan global classifier dengan gated residual fusion sudah dilaporkan. |

**Hipotesis novelty yang layak diuji, bukan klaim yang sudah terbukti:**

- MA-LDS: distribusi label dikondisikan secara eksplisit pada informasi morfologi lesi, bukan hanya jumlah lesi atau jarak ke batas kelas.
- AMFM: fusion fitur global dan morfologi dengan mekanisme adaptif yang dijelaskan melalui formula dan dibandingkan dengan fusion sederhana serta prior art yang paling dekat.
- Kontribusi segmentasi/counting harus diuji terpisah, termasuk validitas pseudo-mask dan error propagasi.

Rencana ablation yang disarankan:

1. ResNet-50 dengan hard label.
2. ResNet-50 dengan LDL standar.
3. Scale-adaptive LDS sebagai baseline prior art.
4. MA-LDS tanpa AMFM.
5. AMFM tanpa MA-LDS.
6. Model lengkap AMFM + MA-LDS.
7. Bila relevan, ablation cabang segmentasi/counting dan perbandingan metode fusi sederhana.

Seluruh ablation harus menggunakan split, preprocessing, dan metode pemilihan model yang sebanding. Penetapan novelty final memerlukan pencarian prior art yang lebih luas serta inspeksi formula/code paper terkait.

## 7. Persyaratan kampus: 5 tahun dan minimal SINTA 2

**Tidak semua sumber pada audit ini merupakan jurnal SINTA 2 atau lebih tinggi.** Keaslian, relevansi isi, status peer review, indeks, dan usia publikasi adalah pemeriksaan yang terpisah.

| Kelompok | Paper | Tindakan |
|---|---|---|
| Artikel jurnal 2022–2026 | Liu, Qu, Gao, Chen, Alzahrani, Lin 2022/2023, Naveed, El Jurdi, Huang | Periksa status indeks jurnal, kategori dan tahun quartile serta ekuivalensi yang disetujui prodi. |
| Prosiding 2024 | Gazeau (MICCAI), Prokhorov (ISBI) | Bukan jurnal SINTA; ajukan sebagai referensi primer dataset dan prior art. |
| Preprint 2026 | Shahriar, Zeng | Bukan jurnal terakreditasi; gunakan sebagai literatur tambahan dengan label preprint jika kampus mengizinkan. |
| Status versi jurnal belum diperiksa dalam audit ini | Bowyer, Ting | Verifikasi apakah telah terbit secara resmi; gunakan versi jurnal jika ada. |
| Sumber fundamental di luar rentang 2022–2026 | Hayashi 2008, Wu 2019 | Ajukan pengecualian untuk definisi klinis dan dataset; pendukung terbaru tidak mengubah identitas penemu. |

SINTA 1/2 adalah akreditasi jurnal nasional. Quartile Scopus/SJR atau WoS tidak otomatis menjadi SINTA 1/2; pengakuan ekuivalensinya harus mengikuti pedoman prodi. Lima jurnal rekomendasi telah diverifikasi ulang kategori dan quartile SJR 2025 pada log koreksi. **Peringkat venue lainnya belum diverifikasi ulang.** Rentang 2022–2026 dipakai sebagai asumsi konservatif berdasarkan lima tahun kalender, bukan kepastian cara institusi menghitung usia publikasi.

## 8. Checklist final yang harus diselesaikan

- [ ] Koreksi kalimat tentang Alzahrani di §2.2.2.
- [ ] Koreksi deskripsi AFSS Chen: segmentasi kulit wajah, bukan lesi.
- [ ] Tambahkan kriteria AGS, ukuran subset, dan jumlah data uji pada baris Gao.
- [ ] Koreksi perbandingan Zeng; tidak menempatkan 93,5% sebagai SOTA di protokol ACNE04 asli.
- [ ] Catat duplikat dan keterbatasan threshold Shahriar; jelaskan bahwa uji McNemar berlaku pada subset eksternal.
- [ ] Hapus klaim bahwa Shahriar satu-satunya pelapor macro-F1 dan QWK.
- [ ] Buka PDF lengkap Liu, Qu, Lin 2022, Lin 2023; cocokkan protokol dan angka dengan tabel aslinya.
- [ ] Pastikan angka Prokhorov tidak tertukar dengan angka Wu yang dikutip ulang.
- [ ] Cek versi resmi/arXiv serta penomoran tabel yang dipakai.
- [ ] Jelaskan format anotasi ACNE04-v2; buat split tanpa overlap dengan ACNE04 induk.
- [ ] Konfirmasi izin institusi bagi referensi klasik, konferensi, preprint, serta jurnal internasional ekuivalen SINTA 2.
- [ ] Cocokkan setiap kalimat dalam naskah lengkap tesis dengan lokasi bukti pada dokumen sumber.
- [ ] Simpan PDF sah yang dapat diakses dan impor metadata DOI aktual melalui Zotero/Mendeley.

## 9. Batas audit

Audit ini mencocokkan klaim yang disebutkan pengguna, tidak seluruh kalimat naskah tesis karena naskah lengkap tidak disertakan. Tautan ke penerbit, DOI, repositori penulis, arXiv, dan PDF yang telah ditemukan disertakan untuk membantu pemeriksaan manual. Tautan mirror preprint ditandai secara eksplisit; untuk sitasi akademik prioritaskan arXiv resmi atau versi penerbit yang sah. Tautan PDF penerbit dapat memerlukan akses institusi atau berubah. Angka yang belum terverifikasi dibiarkan NR, bukan direkonstruksi. Paper Liu, Qu, dan Lin belum seluruhnya diperiksa dari full-text; Naveed terutama dari abstrak. Huang, Prokhorov, Bowyer, dan Ting diperlakukan sebagai sumber yang telah diperiksa pengguna, bukan diklaim sudah diaudit ulang secara menyeluruh. Validasi bibliografis bukan bukti bahwa semua isi paper benar atau semua venue lolos aturan kampus.
