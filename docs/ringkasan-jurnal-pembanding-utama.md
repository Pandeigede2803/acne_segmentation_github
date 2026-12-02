# Analisis Komparatif Jurnal Pembanding Utama Klasifikasi Keparahan Jerawat (2021–2026)

## 1. Landasan Positioning Novelty dan Batasan Pustaka

Penetapan kebaruan ilmiah (*novelty*) dalam tugas klasifikasi keparahan jerawat (*acne severity grading*) berbasis kriteria Hayashi memerlukan pemetaan yang ketat terhadap literatur mutakhir sejak tahun 2021. Klaim klasik mengenai "penggabungan segmentasi dan klasifikasi" (*unified segmentation and classification*) tidak lagi memadai karena telah dieksplorasi secara luas oleh berbagai penelitian terkini. Oleh karena itu, kerangka perbaikan metode menggeser fokus kontribusi utama ke arah penggabungan informasi kuantitatif (*lesion counting*) dan kualitatif (*lesion morphology*) dalam satu representasi terpadu.

Dalam menyusun batasan tinjauan pustaka, dokumen rencana perbaikan menetapkan dua diferensiasi kritis terkait sumber rujukan:
*   **Status Wu dkk. (2019, ICCV)**: Publikasi pionir pembuat dataset ACNE04 ini tetap dikutip secara resmi, namun diposisikan secara ketat hanya sebagai **sumber dataset** dan bukan sebagai pembanding *novelty*, mengingat perkembangan arsitektur pembelajaran mendalam telah bergeser signifikan pasca-2021.
*   **Pengecualian Penelitian Non-Jerawat**: Studi seperti Fiaz (2025) yang mengevaluasi kerangka kerja *dual-task* pada dataset lesi kulit umum HAM10000 dikeluarkan dari daftar pembanding utama grading jerawat untuk menjaga relevansi domain klinis.

Melalui batasan tersebut, literatur pembanding utama dikelompokkan ke dalam enam poros metodologis: pendekatan penghalusan label berbasis jumlah lesi, regresi densitas dengan detektor eksternal, arsitektur bertahap (*two-stage*), fusi global-lokal berbasis atensi kulit, pembelajaran berlabel semu multi-standar, serta pembelajaran distribusi label lintas dataset.

---

## 2. Profil Mendalam Enam Jurnal Pembanding Utama

Setiap publikasi di bawah ini dianalisis secara terperinci mencakup identitas bibliografis terverifikasi, metodologi komputasi yang diterapkan, celah riset yang ditinggalkan, serta implikasi langsung terhadap diferensiasi metode yang diusulkan.

### 2.1 Prokhorov & Kalinin (ISBI 2024) — Label Distribution Smoothing Berbasis Jumlah Lesi

Sebagai salah satu rujukan langsung dalam perancangan distribusi probabilitas target, studi ini memperkenalkan mekanisme rekayasa label yang memanfaatkan hubungan ordinal antar-tingkat keparahan.

*   **Identitas dan Koordinat**: Dipublikasikan pada IEEE International Symposium on Biomedical Imaging (ISBI) 2024 dengan naskah pendahulu di arXiv:2403.00268 serta repositori kode terbuka `openface-io/acne-lds`. Dalam draf naskah proposal awal terdapat salah sitasi ke *Pattern Recognition Letters* (Vol. 178) yang telah diverifikasi dan dikoreksi ke ISBI.
*   **Pendekatan Teknis**: Metode ini menerapkan *Label Distribution Smoothing* (LDS) di mana distribusi probabilitas target dibentuk berdasarkan posisi jumlah lesi (*lesion count*) pada skala keparahan klinis. Pendekatan ini mengatasi kelemahan representasi *one-hot encoding* konvensional dengan menyebarkan massa probabilitas ke kelas-kelas tetangga secara proporsional terhadap kedekatan jumlah lesi dengan ambang batas keparahan.
*   **Celah Riset**: Rekayasa distribusi label yang dilakukan sepenuhnya bersifat univariat, yakni hanya mengandalkan estimasi kuantitas lesi tanpa memperhitungkan karakteristik fisik atau visual lesi itu sendiri.
*   **Diferensiasi Konkret**: Arsitektur yang diusulkan memperluas konsep ini menjadi CM-LDS (*Count-and-Morphology-Aware LDS*). Lebar smoothing ($\sigma$) tidak statis terhadap jumlah lingkaran semata, melainkan dimodulasi secara adaptif oleh deskriptor morfologi lesi (luas area, densitas, dan sebaran spasial) yang diekstraksi dari *predicted mask*. Dalam kerangka ablasi, pembuktian keunggulan varian A4 (CM-LDS) di atas A3 (LDS berbasis count gaya Prokhorov) menjadi tolok ukur pembuktian kebaruan utama.

### 2.2 Alzahrani dkk. (Computers MDPI 2022) — Regresi Densitas dengan Prior Deteksi Eksternal

Penelitian ini mengeksplorasi estimasi jumlah lesi jerawat sebagai jembatan penentuan tingkat keparahan melalui estimasi kepadatan spasial objek.

*   **Identitas dan Koordinat**: Dipublikasikan pada jurnal *Computers* (MDPI), Volume 11, Nomor 3, Artikel 31, Tahun 2022 dengan DOI `10.3390/computers11030031`. Terdapat koreksi sitasi dari draf awal yang sebelumnya merujuk ke *Computers in Biology and Medicine*.
*   **Pendekatan Teknis**: Penulis membangun sistem estimasi keparahan berbasis regresi peta kepadatan (*density regression*). Penghitungan jumlah lesi diperoleh melalui integrasi peta densitas yang diinisiasi menggunakan *prior* dari kerangka deteksi objek Faster R-CNN.
*   **Celah Riset**: Ketergantungan pada modul detektor eksternal (Faster R-CNN) menyebabkan beban komputasi bertingkat, dependensi inferensi yang kompleks, dan pemisahan propagasi gradien antara fase deteksi lesi dan regresi akhir.
*   **Diferensiasi Konkret**: Metode yang disempurnakan mengintegrasikan cabang *density head* langsung di dalam satu *backbone shared-encoder* yang sama. Peta densitas dipelajari secara *end-to-end* bersama tugas segmentasi dan klasifikasi menggunakan target Gaussian adaptif ($\sigma \propto r$, integral = 1) tanpa memerlukan modul detektor dua tahap terpisah.

### 2.3 Gazeau dkk. (MICCAI 2024) — Pipeline Segmentasi dan Skoring Dua Tahap (AcneAI)

Karya ini merepresentasikan paradigma mutakhir pada forum kecerdasan buatan medis terkemuka, sekaligus memperkenalkan tolak ukur data baru.

*   **Identitas dan Koordinat**: Dipresentasikan pada Medical Image Computing and Computer Assisted Intervention (MICCAI) 2024 (Paper 2216) yang memperkenalkan perangkat lunak AcneAI serta penyempurnaan dataset ACNE04-v2 (tersedia di repositori GitHub `AIpourlapeau/acne04v2`). Naskah ini mengoreksi sitasi keliru di draf awal yang mencantumkan *Journal of Investigative Dermatology*.
*   **Pendekatan Teknis**: Menerapkan arsitektur dua tahap terpisah (*two-stage pipeline*). Tahap pertama mengeksekusi segmentasi lesi pada citra wajah secara mandiri, kemudian representasi segmentasi tersebut diteruskan ke modul skoring sekunder untuk menetapkan derajat keparahan.
*   **Celah Riset**: Pemisahan pipeline menyebabkan adanya akumulasi galat (*error propagation*). Apabila segmentasi tahap pertama mengalami kegagalan deteksi, modul skoring tidak memiliki mekanisme kompensasi representasi global. Selain itu, inferensi bertingkat meningkatkan *latency* komputasi.
*   **Diferensiasi Konkret**: Kerangka perbaikan mengusung arsitektur *single-pass end-to-end*. Satu *backbone encoder* secara simultan membagi representasi fitur ke cabang segmentasi (*weak supervision*), cabang regresi densitas, dan kepala klasifikasi yang dihubungkan melalui modul *morphology-conditioned feature gating* (AMFM).

### 2.4 Lin dkk. (KIEGLFN 2022) — Kerangka Terpadu Berbasis Atensi Kulit

KIEGLFN (*Knowledge-Informed Explainable Global-Local Fusion Network*) merupakan tonggak penting yang membatasi orisinalitas klaim "fusi terpadu".

*   **Identitas dan Koordinat**: Dipublikasikan melalui Harbin Institute of Technology Scholar pada tahun 2022 sebagai kerangka kerja terpadu untuk penilaian keparahan jerawat pada citra wajah.
*   **Pendekatan Teknis**: Mengintegrasikan mekanisme atensi khusus area kulit (*skin attention*) serta pembelajaran transfer (*transfer learning*) untuk menggabungkan konteks wajah global dengan fitur lokal lesi. Metode ini mencatatkan akurasi pengujian sebesar 84,52% pada dataset ACNE04 asli.
*   **Celah Riset**: Meskipun menggabungkan aspek lokal dan global, KIEGLFN tidak memodelkan hubungan ordinal keparahan Hayashi secara eksplisit melalui distribusi label adaptif, serta tidak menyertakan modul penghitungan kepadatan lesi terkalibrasi (*calibrated density regression*).
*   **Diferensiasi Konkret**: Eksistensi KIEGLFN menegaskan bahwa klaim kebaruan tidak boleh lagi bertumpu pada sekadar "integrasi segmentasi dan klasifikasi". Titik pembeda spesifik dialihkan pada pemanfaatan *density head* yang terikat langsung dengan batas klinis Hayashi (5, 20, 50 lesi) serta penyaluran informasi morfologi hasil prediksi ke modul gating AMFM.

### 2.5 Chen dkk. (Bioengineering MDPI 2025) — FF-PLL dan Pembelajaran Pseudo-Label Multi-Standar

Sebagai salah satu pembanding dengan performa kuantitatif tertinggi pada dataset tolok ukur, publikasi ini menjadi acuan batas atas akurasi klasifikasi.

*   **Identitas dan Koordinat**: Dipublikasikan pada *Bioengineering* (MDPI), Volume 12, Nomor 4, Artikel 342, Tahun 2025, serta terindeks di PubMed Central dengan identitas PMC12024611.
*   **Pendekatan Teknis**: Mengembangkan kerangka FF-PLL yang memanfaatkan pembangkitan *pseudo-label* berbasis multi-standar dermatologis disertai segmentasi kulit terpandu. Model ini berhasil mencatatkan akurasi klasifikasi sebesar 87,33% pada dataset ACNE04.
*   **Celah Riset**: Optimasi model sepenuhnya diarahkan pada konsistensi *pseudo-label* antar-standar tanpa mengonstruksi estimasi kuantitatif beban lesi (*lesion burden*) secara eksplisit. Formulasi pembelajarannya tidak berorientasi pada jumlah lesi (*count-agnostic*) maupun morfologi lesi (*morphology-agnostic*).
*   **Diferensiasi Konkret**: Penelitian yang diusulkan tidak bersaing pada kompleksitas penataan multi-standar anotasi semu, melainkan membedah ketepatan pemetaan klinis standar Hayashi melalui penghitungan lesi kontinu ($\hat{N}$) yang dikombinasikan dengan penghalusan label distribusi (CM-LDS). Perbandingan dengan angka performa 87,33% diposisikan sebagai konteks literatur eksternal, mengingat variasi protokol evaluasi yang digunakan.

### 2.6 XD-LDL (ACM TOCH 2026) — Pembelajaran Distribusi Label Lintas-Dataset

Makalah ini merepresentasikan batas terdepan penerapan *Label Distribution Learning* (LDL) dalam domain evaluasi dermatologis.

*   **Identitas dan Koordinat**: Diterbitkan pada *ACM Transactions on Computing for Healthcare* (TOCH) tahun 2026.
*   **Pendekatan Teknis**: Mengusung pendekatan *cross-dataset LDL* yang menguji generalisasi lintas domain dengan memanfaatkan gabungan dataset ACNE04 dan AcneSCU menggunakan berbagai variasi arsitektur *backbone*. Fokus utamanya adalah ketahanan model saat diuji pada domain distribusi citra klinis yang berbeda.
*   **Celah Riset**: Formulasi pembentukan distribusi label dalam XD-LDL berorientasi pada transferabilitas statistik antar-domain, bukan pada dekomposisi morfologi atau densitas spasial lesi pada citra individual.
*   **Diferensiasi Konkret**: Penelitian yang direncanakan berfokus pada kedalaman representasi lokal citra tunggal melalui modul multi-task intramodel. Keunggulan ditunjukkan lewat perbaikan ketepatan klasifikasi pada kelas langka (Level 3) dan batas ordinal yang kabur dengan menyuntikkan vektor morfologi prediksi dan logaritma estimasi jumlah lesi $\log(\hat{N})$ ke dalam logit klasifikasi.

---

## 3. Matriks Komparasi Metodologis Antar-Pembanding

Tabel komparasi berikut merangkum dimensi arsitektur, mekanisme estimasi lesi, dan pemodelan matematis antara keenam jurnal pembanding utama terhadap kerangka kerja yang disempurnakan.

| Dimensi Evaluasi | Prokhorov & Kalinin (2024) | Alzahrani dkk. (2022) | Gazeau dkk. (2024) | Lin dkk. / KIEGLFN (2022) | Chen dkk. / FF-PLL (2025) | XD-LDL (2026) | Kerangka Kerja Diusulkan |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Arsitektur Utama** | Single-task grading | Pipeline deteksi + regresi | Two-stage pipeline | Kerangka fusi terpadu | Pseudo-label framework | Multi-backbone LDL | Multi-task shared-encoder |
| **Integrasi Pipeline** | End-to-end | Terpisah (eksternal Faster R-CNN) | Dua tahap mandiri | Terpadu (global-lokal) | Terpadu berbasis pseudo-label | End-to-end lintas dataset | Single-pass end-to-end |
| **Estimasi Kuantitas** | Posisi count pada label | Density regression | Dihitung dari hasil segmentasi | Tidak ada density head | Tidak eksplisit (*count-agnostic*) | Distribusi probabilitas | Shared density head ($\hat{N} = \Sigma \text{density}$) |
| **Integrasi Morfologi** | Tidak ada | Tidak ada | Mask segmentasi biner | Atensi area kulit | Segmentasi kulit umum | Tidak ada | Morphology-conditioned gating (AMFM) |
| **Formulasi Label / Loss** | LDS berbasis count univariat | Loss regresi densitas | Loss segmentasi + skoring terpisah | Cross-entropy bertingkat | Multi-standard pseudo-label loss | Cross-dataset KL-Divergence | CM-LDS (Loss KL terhadap count + morph) |
| **Performa Acuan ACNE04** | Fokus pada rekayasa label | Akurasi regresi densitas | Skoring AcneAI pada v2 | Akurasi 84,52% | Akurasi 87,33% | Metrik evaluasi LDL lintas dataset | Diuji via 5-fold pooled CV & ablasi |
| **Fungsi dalam Validasi** | Pembanding dasar varian A3 | Pembanding konseptual density | Pembanding arsitektur end-to-end | Pembatas klaim fusi | Tolok ukur batas atas akurasi | Pembanding formulasi LDL | Target pembuktian A4 dan A2/A5 |

---

## 4. Implikasi Pemosisian Novelty dan Validasi Ablasi

Berdasarkan telaah komprehensif terhadap keenam pembanding utama di atas, perumusan kontribusi akademik naskah tesis difokuskan pada pengujian hipotesis empiris yang ketat:

Pertama, keberadaan KIEGLFN (Lin dkk.), AcneAI (Gazeau dkk.), dan berbagai draf preprint 2026 (seperti CG-HAF dan LENS-GRF) secara definitif menutup peluang klaim kebaruan pada tataran "penggabungan segmentasi dan klasifikasi". Oleh karena itu, modul fusi fitur AMFM diposisikan secara objektif sebagai *morphology-conditioned feature gating* dan bukan sebagai arsitektur fusi yang belum pernah ada sebelumnya.

Kedua, kontribusi orisinalitas yang dapat dipertahankan secara ilmiah bertumpu pada dua pilar terukur:
1.  **Formulasi CM-LDS**: Membuktikan bahwa modulasi distribusi probabilitas menggunakan perpaduan jumlah lesi dan karakteristik morfologi menghasilkan kalibrasi ordinal yang lebih unggul dibandingkan LDS berbasis jumlah univariat gaya Prokhorov & Kalinin. Tolok ukur pembuktian ini diwujudkan melalui pengujian ablasi varian A4 terhadap varian A3.
2.  **Shared Density Head**: Mengonstruksi estimasi kepadatan lesi kontinu langsung dari representasi fitur laten bersama tanpa bantuan detektor objek eksternal bertahap seperti pada arsitektur Alzahrani dkk. Kontribusi ini dibuktikan melalui keunggulan varian A2 dan A5 terhadap baseline A0 dan A1.

Ketiga, seluruh perbandingan performa terhadap angka-angka literatur luar (seperti 84,52% milik Lin dkk. atau 87,33% milik Chen dkk.) wajib diperlakukan semata-mata sebagai konteks pemetaan literatur. Evaluasi komparatif yang sahih dan adil (*fair benchmark*) dijalankan secara internal menggunakan protokol terisolasi: 5-fold stratified cross-validation terkumpul (*pooled*), multi-seed, pemisahan berbasis hash data untuk mencegah kebocoran augmentasi, serta pengujian signifikansi statistik berpasangan.
