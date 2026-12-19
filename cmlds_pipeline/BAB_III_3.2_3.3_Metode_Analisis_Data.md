## 3.2 Metode Analisis Data

Subbab ini menjelaskan apa yang dilakukan pada data setelah audit selesai, mulai dari citra mentah sampai angka evaluasi. Urutannya: praproses dan pembuatan *mask* (3.2.1), arsitektur model (3.2.2), fungsi *loss* (3.2.3), varian ablasi (3.2.4), skema pelatihan (3.2.5), dan protokol evaluasi (3.2.6). Semua nilai parameter yang dilaporkan sama dengan konfigurasi yang dipakai pada eksperimen.

Gambar 3. 3 memperlihatkan alur keseluruhan. Data diaudit lebih dulu, lalu dipraproses dan dibagi menjadi lima *fold*. Setiap varian model dilatih pada empat *fold* dan diuji pada satu *fold* yang tersisa, dan langkah ini diulang sampai kelima *fold* pernah menjadi data uji. Prediksi dari kelima *fold* kemudian digabung, dan semua metrik beserta interval kepercayaannya dihitung satu kali dari gabungan itu.

![Gambar 3. 3](Gambar_3_3_Alur_Penelitian.png)

**Gambar 3. 3 Alur penelitian**

### 3.2.1 Praproses dan Augmentasi

Gambar 3. 4 merangkum praproses. Dari citra asli dan anotasi lingkaran dihasilkan tiga keluaran yang akhirnya digabung menjadi satu paket data: citra beserta *mask* (kolom kiri), pembagian *fold* (kolom tengah), serta label dan penanda sensor (kolom kanan).

![Gambar 3. 4](Gambar_3_4_Flowchart_Praproses.png)

**Gambar 3. 4 Diagram alir praproses data**

**Penyeragaman ukuran.** Citra asli berukuran 3.112 × 3.456 piksel, sedangkan model membutuhkan masukan yang seragam. Setiap citra diperkecil sampai sisi terpanjangnya 512 piksel tanpa mengubah perbandingan panjang dan lebar, diletakkan di tengah kanvas 512 × 512, dan ruang kosong di sisinya diisi dengan pantulan tepi citra (*reflect padding*). Cara ini disebut *letterbox*. Warna asli tidak diubah, dan tidak ada perbaikan kualitas citra seperti *histogram equalization*, *median filter*, atau *unsharp masking*. Koordinat lingkaran anotasi ikut disesuaikan dengan kanvas baru lalu dinormalisasi ke rentang 0 sampai 1.

**Pembuatan *mask*.** Dataset tidak punya anotasi per piksel, hanya lingkaran di sekitar tiap lesi. Karena itu *mask* dibuat sendiri dari warna kulit, satu lingkaran demi satu lingkaran:

1. Di sekeliling lingkaran dibuat cincin pembanding dengan jari-jari 3,0 kali jari-jari lingkaran. Cincin ini hanya memuat kulit di luar semua lingkaran dan di dalam area citra yang bukan *padding*.
2. Dari piksel pada cincin dihitung nilai khas kulit di sekitar lesi pada kanal *a* ruang warna CIE Lab (kanal yang membedakan hijau dari merah). Ambang dibuat dari nilai ini dengan metode kokoh (*robust threshold*), memakai faktor σ = 1,2.
3. Piksel di dalam lingkaran dianggap bagian lesi jika kanal *a*-nya melewati ambang itu, atau jika warnanya masuk rentang merah atau nanah (putih dan kuning) pada ruang warna HSV. Hasilnya dibatasi di dalam lingkaran.
4. Jika luas hasilnya kurang dari 2% luas lingkaran, atau cincin punya kurang dari 10 piksel yang valid, *mask* untuk lingkaran itu diganti dengan lingkaran penuh (*fallback*).

*Mask* akhir untuk satu citra adalah gabungan *mask* semua lingkaran di citra tersebut. Batas lesi di sini diturunkan dari lingkaran, bukan digambar oleh dokter, sehingga *mask* ini hanya sinyal bantu semi-otomatis dan bukan *ground truth* segmentasi (lihat 1.3). Pada 589 citra, sedikitnya satu lingkaran memakai *fallback*.

**Statistik morfologi.** Dari *mask* dihitung tiga ciri yang dipakai CM-LDS: luas relatif (proporsi piksel *mask* terhadap citra), jumlah komponen terhubung, dan sebaran spasial (rata-rata simpangan absolut posisi piksel terhadap titik pusatnya, pada sumbu x dan y). Ciri yang sama, ditambah koordinat pusat (*cx*, *cy*), juga dihitung dari *mask* prediksi oleh modul fusi (3.2.2).

**Augmentasi.** Augmentasi dilakukan saat pelatihan (*online*), hanya pada data latih, dan setelah pembagian *fold*. Tidak ada citra hasil augmentasi yang disimpan. Citra, *mask*, dan lingkaran ditransformasi bersama supaya tetap sejajar. Parameternya ada di Tabel 3. 4. Jika sebuah transformasi membuat lebih dari 10% lingkaran keluar dari citra, transformasi diulang (paling banyak 8 kali). Target jumlah lesi lalu dikalikan fraksi lingkaran yang masih terlihat, kecuali pada Level 3 (tersensor). Pengacakan ditentukan oleh *seed*, nomor epoch, dan indeks citra, jadi hasilnya dapat diulang.

**Tabel 3. 4 Parameter augmentasi (hanya data latih)**

| Transformasi | Nilai |
|---|---|
| Pencerminan horizontal | peluang 0,5 |
| Rotasi | acak, ±15° |
| Skala | acak, 0,90 sampai 1,15 |
| Translasi | acak, hingga ±5% ukuran citra |
| Kecerahan dan kontras | acak, ±15% |
| Saturasi | acak, ±10% |
| Syarat lingkaran terlihat | ≥ 90% |

Sebelum masuk model, citra dinormalisasi dengan rata-rata dan simpangan baku ImageNet.

### 3.2.2 Arsitektur Model

Model ini satu jaringan yang punya tiga keluaran (segmentasi, jumlah lesi, dan kelas keparahan) dan memakai satu *encoder* bersama (Gambar 3. 5). Bagian-bagiannya:

1. **Encoder.** ResNet-50 dengan bobot awal hasil pralatih di ImageNet. Fitur terdalamnya (2.048 kanal) diteruskan melalui modul atensi spasial.
2. **Decoder.** Empat blok *decoder* yang menerima *skip connection* dari *encoder*. Dua blok pertama memakai konvolusi melebar (*dilated*, laju 2) [16] dan dua blok berikutnya laju 1. *Dilated convolution* memperbesar *receptive field* tanpa menambah jumlah parameter, dan masih dipakai pada *skin lesion segmentation* [20]. Hasilnya diperbesar dan masuk ke *segmentation head* (dua lapis konvolusi), yang menghasilkan peta logit satu kanal berukuran 512 × 512.
3. **Counting head.** Fitur atensi dirata-ratakan secara spasial, diproyeksikan ke vektor global 128 dimensi, lalu masuk ke MLP 128 → 64 → 1. Keluarannya adalah log(1 + N), dengan N jumlah lesi.
4. **Classification head.** MLP 128(+1) → 64 → 4 dengan *dropout* 0,3. Masukan tambahannya adalah prediksi log-count yang dibagi 4,2 (≈ log(1 + 65)), sehingga hasil penghitungan ikut menentukan kelas.
5. **Modul fusi AMFM.** Dari *mask* prediksi (sigmoid keluaran segmentasi) dihitung empat ciri morfologi: luas, *cx*, *cy*, dan sebaran. Keempatnya diproyeksikan ke 128 dimensi oleh MLP 4 → 64 → 128. Vektor global **g** dan vektor morfologi **m** lalu digabung oleh gerbang α ∈ (0, 1)¹²⁸, yang dihasilkan MLP dari **g** dan **m** bersama-sama:

**Rumus 3. 1 Fusi Berbasis Morfologi (AMFM)**

f = α ⊙ g + (1 − α) ⊙ m,  α = σ( MLP([g ; m]) )

Vektor f menggantikan **g** sebagai masukan *counting head* dan *classification head*. Pada varian tanpa AMFM, f = **g**.

Saat model dipakai untuk memprediksi, masukannya hanya citra. *Mask* anotasi, jumlah lesi NNEW, dan statistik morfologi dari anotasi tidak dipakai. Ciri morfologi pada AMFM selalu berasal dari *mask* prediksi.

![Gambar 3. 5](Gambar_3_5_Arsitektur_Model.png)

**Gambar 3. 5 Arsitektur model**

### 3.2.3 Fungsi *Loss*

*Loss* total adalah jumlah berbobot dari empat komponen:

**Rumus 3. 2 *Loss* Total**

L = w_seg · L_seg + w_cls · L_cls + w_cnt · L_cnt + w_morf · L_morf

dengan w_seg = 1,0; w_cls = 1,0; w_cnt = 0,5; dan w_morf = 0,1.

**Segmentasi.** *Binary cross-entropy* (BCE) per piksel dijumlahkan dengan *Dice loss* terhadap *mask*, dengan bobot sama. *Dice loss* = 1 − Dice (Rumus 2. 14 pada Bab II).

**Klasifikasi.** Yang diukur adalah jarak (divergensi Kullback-Leibler) antara keluaran softmax **p** dan distribusi label target **q** (4 kelas), dengan bobot per kelas:

**Rumus 3. 3 *Loss* Klasifikasi**

L_cls = rata-rata dari [ w_k · Σ_c q_c · log( q_c / p_c ) ],  w_k = n / (4 · n_k)

Di sini k adalah kelas asli citra, n jumlah citra latih, dan n_k jumlah citra latih di kelas k. Pembobotan ini satu-satunya cara yang dipakai untuk menangani ketimpangan kelas; tidak ada *sampler* berimbang. Pada varian *one-hot*, **q** berupa vektor *one-hot*, sehingga L_cls sama dengan *cross-entropy* berbobot.

**Target distribusi (q) pada varian LDS.** Pada A3 sampai A5, **q** dibentuk dari jumlah lesi NNEW dengan cara Prokhorov dan Kalinin (2024). Langkahnya: jumlah lesi disebar menjadi distribusi Gauss pada 65 *bin* dengan simpangan baku σ = 3; sebaran itu diperhalus dengan bobot ε yang bernilai 1 di batas kelas Hayashi dan ε_min = 0,6 di tengah rentang kelas; terakhir hasilnya diringkas ke empat kelas Hayashi. Pada **CM-LDS** (A4 dan A5), σ juga disesuaikan dengan skor morfologi *m* ∈ (0, 1) dari *mask* anotasi:

**Rumus 3. 4 Modulasi σ pada CM-LDS**

σ′ = clip( σ · (1 + λ · (m − 0,5)), σ_min, σ_maks )

dengan λ = 0,5; σ_min = 1,5; dan σ_maks = 6,0. Skor *m* adalah sigmoid dari rata-rata skor-z tiga ciri: log luas, log(1 + jumlah komponen), dan sebaran. Rata-rata dan simpangan baku untuk skor-z dihitung hanya dari data latih pada *fold* yang bersangkutan, jadi tidak ada informasi dari *fold* uji yang ikut masuk. Citra Level 3 memakai jumlah lesi tetap 58 untuk membentuk **q**, karena nilai aslinya tidak dapat dipakai (3.1.1). Angka 58 hanya untuk target kelas dan tidak dipakai pada *loss* penghitungan.

**Penghitungan.** Pada Level 0 sampai 2 dipakai *smooth-L1* antara prediksi dan log(1 + N). Pada Level 3, jumlah lesi sebenarnya tidak diketahui secara pasti, jadi prediksi hanya dihukum bila terlalu rendah, yaitu di bawah batas bawah 51 (*hinge*):

**Rumus 3. 5 *Loss* Penghitungan dengan Sensor**

L_cnt = smoothL1( ĉ, log(1 + N) )  jika Level 0 sampai 2;  smoothL1( max(0, log(1 + 51) − ĉ), 0 )  jika Level 3

ĉ adalah keluaran *counting head* (skala log), dan *hinge* diterapkan pada skala log, bukan pada skala jumlah lesi.

**Morfologi.** Selisih kuadrat rata-rata (MSE) antara empat ciri morfologi dari *mask* prediksi dan dari *mask* anotasi.

Kode juga memuat komponen *ordinal*, tetapi bobotnya 0 sehingga tidak dipakai.

### 3.2.4 Varian Ablasi

Ada enam varian. Tiap varian menambah satu komponen pada varian sebelumnya (Tabel 3. 5), jadi pengaruh tiap komponen dapat dilihat satu per satu. Semua varian memakai data, *fold*, *seed*, dan hiperparameter yang sama; yang berbeda hanya komponen yang diaktifkan.

**Tabel 3. 5 Varian ablasi**

| Varian | Segmentasi | Penghitungan | Count → klasifikasi | Target label | AMFM |
|---|---|---|---|---|---|
| A0 | tidak | tidak | tidak | *one-hot* | tidak |
| A1 | ya | tidak | tidak | *one-hot* | tidak |
| A2 | ya | ya | ya | *one-hot* | tidak |
| A3 | ya | ya | ya | LDS berbasis count | tidak |
| A4 | ya | ya | ya | CM-LDS | tidak |
| A5 | ya | ya | ya | CM-LDS | ya |

Pasangan yang dibandingkan:

- A1 dengan A0: pengaruh segmentasi.
- A2 dengan A1: pengaruh penghitungan.
- A3 dengan A2: pengaruh pelunakan label berbasis count.
- A4 dengan A3: pengaruh modulasi morfologi.
- A5 dengan A4: pengaruh AMFM.

Pada A0, bobot segmentasi, penghitungan, dan morfologi diatur 0, jadi model hanya belajar mengklasifikasi.

Varian A6 (semua komponen aktif, label *one-hot*) dapat ditambahkan untuk memisahkan pengaruh AMFM dari pengaruh CM-LDS, yaitu dengan membandingkan A6 dengan A2 dan A5 dengan A6. Hasil A6 dilaporkan terpisah dari A0 sampai A5.

### 3.2.5 Skema Pelatihan

Setiap *fold* dilatih dalam dua fase (Tabel 3. 6). Pada fase pertama *encoder* dibekukan dan hanya bagian lain yang belajar, lalu pada fase kedua seluruh bobot dilatih dengan laju belajar yang lebih kecil.

Gambar 3. 6 memperlihatkan alur pelatihan dan pengujian. Untuk setiap varian dan setiap *fold* k, model dilatih pada empat *fold* lain, disimpan pada epoch terakhir, lalu dipakai memprediksi *fold* k yang baru dibuka satu kali. Langkah ini diulang sampai kelima *fold* pernah menjadi data uji, kemudian prediksinya digabung untuk menghitung metrik dan interval kepercayaan (3.2.6).

![Gambar 3. 6](Gambar_3_6_Alur_Pelatihan_Pengujian.png)

**Gambar 3. 6 Diagram alir pelatihan dan pengujian**

**Tabel 3. 6 Hiperparameter pelatihan**

| Parameter | Nilai |
|---|---|
| Resolusi masukan | 512 × 512 |
| Ukuran batch | 8 |
| Pengoptimal | SGD, momentum 0,9 |
| Fase 1 | 30 epoch, *encoder* dibekukan, laju belajar 1 × 10⁻³ |
| Fase 2 | 70 epoch, seluruh bobot dilatih, laju belajar 1 × 10⁻⁴ |
| Total epoch | 100 |
| Bobot awal | ResNet-50 pralatih ImageNet |
| Bobot *loss* (seg / cls / cnt / morf) | 1,0 / 1,0 / 0,5 / 0,1 |
| Bobot kelas | seimbang, n / (4 · n_k) |
| CM-LDS | σ = 3,0; λ = 0,5; σ_min = 1,5; σ_maks = 6,0; ε_min = 0,6 |
| Presisi numerik | *mixed precision* (AMP) pada GPU |
| *Seed* | 42 |
| Pemilihan *checkpoint* | epoch terakhir (tanpa *early stopping*) |

Pelatihan tidak memakai penjadwal laju belajar, *weight decay*, maupun rata-rata bergerak eksponensial (EMA).

Penyetelan hiperparameter hanya dilakukan pada pembagian dalam (*inner split*) dari data latih *fold* 0. Pembagian ini dikelompokkan per grup duplikat dan distratifikasi menurut label. Dengan begitu data uji tidak pernah dipakai untuk memilih konfigurasi, dan konfigurasi akhir sudah dikunci sebelum data uji dibuka. Setiap eksekusi juga menyimpan sidik jari konfigurasi (*fingerprint*), sehingga eksekusi lanjutan (*resume*) ditolak jika hiperparameternya berubah.

Satu *fold* memerlukan sekitar 80 sampai 90 menit pada GPU Tesla T4.

### 3.2.6 Protokol Evaluasi

**Pembagian data.** Evaluasi memakai validasi silang lima *fold*. Pada tiap putaran, satu *fold* menjadi data uji dan empat *fold* lain menjadi data latih. Tidak ada data validasi terpisah pada pelatihan akhir. Pembagian *fold* diambil dari *fold* uji resmi NNEW yang dibatasi pada 1.204 citra, lalu dikoreksi agar setiap grup duplikat (kembar persis maupun hampir kembar) berada di satu *fold* yang sama (3.1.2). Hasilnya, setiap citra diuji tepat satu kali, oleh model yang belum pernah melihatnya.

**Prediksi gabungan.** Prediksi dari kelima *fold* digabung (*out-of-fold pooled*), dan seluruh metrik dihitung sekali pada 1.204 citra. Cara ini dipilih karena lebih stabil untuk Level 3. Jika metrik dihitung per *fold* lalu dirata-ratakan, tiap *fold* hanya berisi 2 sampai 7 citra Level 3, dari total 19.

**Metrik.** Tabel 3. 7 menyajikan metrik yang dipakai.

**Tabel 3. 7 Metrik evaluasi**

| Aspek | Metrik |
|---|---|
| Klasifikasi | akurasi, *macro*-F1, κ Cohen, *quadratic weighted kappa* (QWK), akurasi ±1 kelas, MAE ordinal, *recall* per kelas |
| Segmentasi | Dice, IoU terhadap *mask* turunan lingkaran |
| Penghitungan | MAE jumlah lesi pada Level 0 sampai 2; proporsi citra Level 3 yang diprediksi di bawah 51 |

QWK [3] memberi bobot kuadrat pada selisih kelas, sehingga kesalahan antar-kelas yang berjauhan dihitung lebih berat. QWK juga dipakai untuk menilai *acne severity grading* pada ACNE04 [21].

MAE penghitungan hanya dihitung untuk Level 0 sampai 2 karena jumlah lesi Level 3 tersensor (3.1.1). Untuk Level 3, yang dilaporkan adalah proporsi prediksi di bawah batas bawah 51. Dice dan IoU diukur terhadap *mask* turunan lingkaran, jadi nilainya menunjukkan seberapa sejalan prediksi dengan sinyal bantu tersebut, bukan ketepatan segmentasi secara klinis.

**Ketidakpastian dan perbandingan antar-varian.** Interval kepercayaan 95% dihitung dengan *bootstrap* persentil [4], 2.000 kali pengambilan ulang. Pelaporan *confidence interval* seperti ini juga dipakai pada *medical image segmentation* [17]. Pengambilan ulang dilakukan per grup duplikat, bukan per citra, supaya citra yang saling berkerabat tidak dihitung sebagai sampel yang bebas. Perbedaan dua varian dinyatakan sebagai selisih metrik berpasangan beserta intervalnya, dihitung dari sampel *bootstrap* yang sama untuk kedua varian. Selisih dianggap bermakna bila intervalnya tidak memuat nol. Untuk *recall* Level 3 (19 citra) dipakai interval Wilson [14], karena *bootstrap* kurang andal pada sampel sekecil itu. *Wilson interval* memiliki *coverage* yang lebih baik daripada pendekatan normal pada sampel kecil, dan masih dipakai pada evaluasi model terkini [18], [19].

**Aturan data uji.** Data uji dibuka satu kali saja dengan perintah eksplisit. Setelah dibuka, konfigurasi tidak diubah lagi.

**Laporan citra berkonflik.** Metrik dilaporkan untuk seluruh 1.204 citra dan juga untuk himpunan tanpa citra yang ditandai `dup_label_conflict`, supaya terlihat seberapa besar konflik label pada duplikat memengaruhi hasil.

## 3.3 Perangkat Keras dan Lunak

Praproses (pembuatan mask, *letterbox*, deteksi duplikat, dan pembentukan paket data) dilakukan secara lokal pada komputer macOS. Pelatihan, pengujian, dan evaluasi gabungan dilakukan di Google Colab. Perangkat yang dipakai disajikan pada Tabel 3. 8.

**Tabel 3. 8 Perangkat keras dan lunak**

| Komponen | Spesifikasi |
|---|---|
| Praproses | komputer macOS (lokal) |
| Pelatihan dan evaluasi | Google Colab, GPU NVIDIA Tesla T4 |
| Bahasa | Python 3 |
| Kerangka pembelajaran mendalam | PyTorch 2.12.0 dan TorchVision 0.27.0 (lokal) |
| Pustaka citra dan numerik | OpenCV 4.13 (*headless*), Pillow 12.2, NumPy 2.4 |
| Presisi numerik | *mixed precision* (AMP) pada GPU |

---

## Catatan untuk penulis (hapus sebelum dimasukkan ke tesis)

**Hal yang harus Anda verifikasi sebelum bab ini dipakai:**

1. **Augmentasi mengikuti kode (sudah diputuskan).** Karena training sudah dijalankan dengan nilai di `train_cmlds.py`, Tabel 3. 4 memakai nilai tersebut. `configs/protocol.json` masih menulis skala 0,8–1,0; sebaiknya diperbarui agar tidak membingungkan pembimbing.
2. **Padding letterbox (sudah diputuskan).** Laporan training mencatat paket v1 dengan padding pantulan, dan Bab IV memakai itu. Paket `constant` (v2pad) belum dijalankan.
3. **Hinge pada skala log (sudah diselaraskan).** Rumus 3. 5 mengikuti kode, dan Rumus 2. 3 di Bab II sudah saya ubah ke bentuk yang sama.
4. **Tuning σ dan λ.** Notebook menyebut σ = 3,0 dan λ = 0,5 sebagai "tebakan awal". Lampiran Anda menyebut folder `exp01-lam0.5`. Kalimat "penyetelan hanya pada pembagian dalam fold 0" mengikuti aturan protokol; pastikan pada pelaksanaannya σ dan λ memang tidak dipilih memakai fold uji.
5. **Rumus 3. 4 (CM-LDS)** mengikuti kode (`σ′ = clip(σ(1 + λ(m − 0,5)), σ_min, σ_maks)`). Samakan dengan Rumus 2. 7 dan 2. 8 di Bab II.
6. **Rujukan silang ke Bab II.** Dice = Rumus 2. 14, hinge = Rumus 2. 3, skor morfologi = Rumus 2. 7, modulasi σ = Rumus 2. 8 (nomor sesuai dokumen BAB II terbaru). BCE tidak punya rumus di Bab II; tambahkan satu rumus bila penguji memintanya.
7. **Versi PyTorch di Tabel 3. 8** adalah versi di komputer lokal. Versi di Colab belum saya cek; ganti dengan hasil `torch.__version__` di Colab dan tuliskan model macOS (misalnya chip dan RAM) bila diminta penguji.
8. **Gambar 3. 5 (arsitektur)** sudah dibuat (`Gambar_3_5_Arsitektur_Model.png`).
9. **A6** ditulis sebagai varian opsional. Hapus paragrafnya bila A6 tidak jadi dijalankan.
10. **"80 sampai 90 menit per fold"** berasal dari catatan sebelumnya (Colab T4). Cek ke log training Anda.
11. **Tanda "tidak ada early stopping, tanpa weight decay, tanpa scheduler"** berasal dari pembacaan kode, bukan dari konfirmasi Anda.
12. Angka 589 citra dan statistik duplikat di 3.1 tetap perlu disamakan dengan `audit.md` (lihat catatan di berkas 3.1).
