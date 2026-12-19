# BAB V PENUTUP

## 5.1 Kesimpulan

Penelitian ini mengembangkan dan mengevaluasi kerangka kerja hibrida multi-task untuk klasifikasi keparahan jerawat pada ACNE04-v2 (1.204 citra, lima fold, *seed* 42). Kesimpulan berikut menjawab keempat rumusan masalah pada Bab I.

1. **Kerangka kerja hibrida berhasil dibangun.** Satu jaringan ResNet-50 dengan atensi spasial dan *decoder* *dilated* menghasilkan mask lesi, jumlah lesi, dan kelas Hayashi sekaligus (varian A2 sampai A5). Akurasi gabungan keenam varian berada di rentang 76,0% sampai 79,4%, dan akurasi ±1 mencapai 0,993 sampai 0,997, sehingga hampir semua kesalahan hanya meleset satu tingkat. Mask berasal dari lingkaran anotasi dengan Dice sekitar 0,45, jadi angka itu hanya menunjukkan kecocokan dengan sinyal bantu dan bukan kualitas segmentasi secara klinis.
2. **Segmentasi dan penghitungan lesi memberi kenaikan kecil.** Gabungan keduanya (A2 terhadap A0) menaikkan akurasi 2,7 poin [+0,5; +4,9], dan hanya selisih ini yang intervalnya tidak memuat nol pada rangkaian langkah ablasi. Sekitar 70% kenaikan itu sudah muncul pada penambahan segmentasi (A1), tetapi sumbangan tiap komponen belum bisa dipisahkan secara statistik. Selisih ini juga belum terbukti stabil karena hanya satu *seed* yang dijalankan dan variasi antar-fold mencapai sekitar 6 poin.
3. **Pelunakan label dan fusi AMFM tidak memberi peningkatan.** LDS-count (A3 terhadap A2) berselisih −0,4 poin [−2,3; +1,5] dan CM-LDS (A4 terhadap A3) berselisih −0,8 poin [−2,6; +0,8], keduanya dengan interval yang memuat nol. AMFM (A5) justru lebih rendah 3,4 poin daripada A2 [−5,8; −1,0]. CM-LDS baru diuji pada λ = 0,5, yaitu setelan yang menggeser target rata-rata hanya 0,023, sehingga hasil negatif ini tidak berarti gagasan pelunakan berbasis morfologi keliru.
4. **Evaluasi yang adil menuntut audit data lebih dulu.** Audit menemukan label Level 3 yang tersensor, citra duplikat antar-fold, dan label yang bertentangan. Penelitian ini menanganinya dengan menempatkan grup duplikat dalam satu fold, menandai citra bermasalah, dan melaporkan akurasi gabungan *out-of-fold* dengan interval *bootstrap* per grup. Dengan protokol seketat ini, akurasi lebih rendah sekitar 5 sampai 7 poin daripada angka literatur berbasis lima fold, tetapi kedua angka itu tidak dibandingkan langsung karena protokolnya berbeda. Pada Level 3, *recall* hanya 5 sampai 6 dari 19 citra pada semua varian.

Secara keseluruhan, pada konfigurasi yang diuji, hanya tugas bantu segmentasi dan penghitungan yang menunjukkan manfaat terukur, dan itu pun kecil. Sumbangan utama penelitian ini terletak pada protokol evaluasi yang transparan, estimasi ketidakpastian, dan pelaporan hasil negatif apa adanya. Hasil ini dibatasi oleh satu *seed*, satu dataset tanpa validasi eksternal atau klinis, mask turunan lingkaran, dan jumlah Level 3 yang sangat sedikit.

## 5.2 Saran

Berdasarkan hasil dan keterbatasan di atas, penulis menyarankan hal-hal berikut untuk penelitian lanjutan.

1. **Jalankan beberapa *seed*.** Ulangi A0 dan A2 dengan beberapa *seed* agar variasi acak pelatihan terukur. Bila selisih ingin diklaim bermakna, terapkan koreksi perbandingan ganda.
2. **Uji *padding* konstan.** *Padding* pantulan pada *letterbox* berkorelasi dengan kelas (21,5% pada Level 3 dan 11,1% pada Level 0), sehingga berpotensi menjadi jalan pintas bagi jaringan. Pengaruhnya perlu diukur dengan menjalankan paket data berpadding konstan.
3. **Telusuri nilai λ pada CM-LDS.** Uji λ yang lebih besar dengan memilihnya lewat validasi dalam pada tiap fold, bukan dari data uji, supaya kegagalan CM-LDS bisa dibedakan dari setelan yang terlalu konservatif.
4. **Gunakan anotasi piksel dari dokter.** Mask turunan lingkaran dan warna perlu diganti anotasi piksel agar kualitas segmentasi dapat dinilai dan manfaat tugas bantu bisa dipastikan.
5. **Perbesar dan lengkapi data Level 3.** Tambahkan citra Level 3 dengan jumlah lesi yang tidak tersensor, lalu validasi pada dataset eksternal dan secara klinis sebelum klaim dibawa ke penggunaan nyata.
6. **Tinjau manual pasangan hampir kembar.** Pengelompokan duplikat perlu diperiksa pada kasus batas agar tidak terlalu longgar atau terlalu ketat.
7. **Bandingkan pada protokol yang sama.** Jalankan metode terdahulu pada data dan fold yang sama dengan penelitian ini, sehingga perbandingan akurasi tidak lagi terhambat perbedaan protokol.
