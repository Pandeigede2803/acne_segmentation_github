# Laporan Training A3 vs A4 (exp01)

Eksperimen `exp01`: ResNet-50 + spatial attention + dilated decoder, klasifikasi keparahan jerawat Hayashi 4 kelas pada ACNE04-v2 (1.204 citra), 5-fold uji resmi NNEW, seed 42. Training dan evaluasi dijalankan di Google Colab (GPU, AMP aktif).

Sumber angka: `pooled_report.md`, `pooled_summary.csv`, dan `metrics.json`/`config.json` tiap run di folder `exp01` pada Google Drive. Grafik PNG, galeri salah tebak, `history.json`, dan `training.log` belum ditinjau untuk laporan ini.

## 1. Pertanyaan dan hasil singkat

| Pertanyaan | Jawaban |
|---|---|
| Berapa akurasi baseline (A3, LDS count)? | **79,0%** [76,6–81,3], QWK 0,765, akurasi ±1 99,6% |
| Apakah A4 (CM-LDS) lebih baik dari A3? | **Tidak terbukti.** Semua CI selisih memuat 0 |
| Apakah A4 diuji dengan setelan yang layak? | **Belum.** `lam = 0,5` memberi target yang hanya berbeda 0,023 dari A3 |
| Apakah Level 3 terdeteksi dengan baik? | Belum: 6/19 (A3) dan 5/19 (A4) |

## 2. Konfigurasi (identik untuk A3 dan A4, kecuali target label)

| Parameter | Nilai |
|---|---|
| Target label | A3 `lds_count`, A4 `cm_lds` |
| `sigma` / `sigma_min` / `sigma_max` / `lam` / `eps_min` | 3,0 / 1,5 / 6,0 / **0,5** / 0,6 |
| Ukuran citra, batch | 512, 8 |
| Fase 1 (encoder beku) | 30 epoch, LR 1e-3 |
| Fase 2 (semua dilatih) | 70 epoch, LR 1e-4 |
| Bobot loss seg / cls / count / morph / ord | 1,0 / 1,0 / 0,5 / 0,1 / 0,0 |
| Class weighting, sampler | balanced, none |
| Augmentasi online | flip 0,5; rotasi ±15°; skala 0,9–1,15; geser 5%; fotometrik 0,15 |
| Seleksi checkpoint | `last` (epoch terakhir), tanpa validasi (`val_fraction = 0`) |
| Fusion AMFM | `none` |
| Count masuk classifier | ya |
| AMP / pretrained | ya / ya |
| Paket data | `manifest_sha256 = d76c41c5…6897` (paket v1, padding pantulan) |
| Waktu per run | 5.200–5.450 detik (±87–91 menit) |

## 3. Hasil pooled (1.204 citra, prediksi out-of-fold, bootstrap per grup duplikat)

| Metrik | A3 | A4 | Selisih A4−A3 [CI 95%] |
|---|---|---|---|
| Akurasi | 0,790 [0,766–0,813] | 0,782 [0,756–0,804] | −0,008 [−0,026, +0,008] |
| Macro-F1 | 0,672 [0,605–0,727] | 0,666 [0,596–0,725] | −0,006 [−0,046, +0,029] |
| Kappa | 0,645 | 0,634 | – |
| QWK | 0,765 [0,733–0,793] | 0,758 [0,726–0,786] | −0,008 [−0,027, +0,010] |
| Akurasi ±1 | 0,996 | 0,995 | −0,001 [−0,003, 0,000] |
| MAE ordinal | 0,214 | 0,223 | – |
| Recall L0 | 0,846 | 0,858 | – |
| Recall L1 | 0,792 | 0,752 | – |
| Recall L2 | 0,631 | 0,697 | – |
| Recall L3 | 6/19 = 0,316 [Wilson 0,154–0,540] | 5/19 = 0,263 [Wilson 0,118–0,488] | −0,053 [−0,176, 0,000] |
| Dice / IoU | 0,453 / 0,307 | 0,453 / 0,306 | – |
| Count MAE (L0–L2) | 3,10 | 3,16 | – |
| L3 dengan prediksi count < 51 | 68,4% | 73,7% | – |

Tanpa 29 citra `dup_label_conflict` (n = 1.175): A3 akurasi 0,794, A4 0,784; kesimpulan sama.

### Confusion matrix pooled (baris = label asli)

| A3 | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| L0 | 412 | 75 | 0 | 0 |
| L1 | 96 | 456 | 24 | 0 |
| L2 | 0 | 40 | 77 | 5 |
| L3 | 0 | 5 | 8 | 6 |

| A4 | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| L0 | 418 | 68 | 1 | 0 |
| L1 | 110 | 433 | 33 | 0 |
| L2 | 0 | 35 | 85 | 2 |
| L3 | 0 | 5 | 9 | 5 |

## 4. Hasil per fold

| Fold | n uji | A3 akurasi | A4 akurasi | Selisih | A3 QWK | A4 QWK | A3 macro-F1 | A4 macro-F1 |
|---|---|---|---|---|---|---|---|---|
| 0 | 258 | 0,764 | 0,791 | +0,027 | 0,733 | 0,770 | 0,616 | 0,653 |
| 1 | 257 | 0,813 | 0,833 | +0,019 | 0,814 | 0,831 | 0,747 | 0,786 |
| 2 | 233 | 0,833 | 0,790 | −0,043 | 0,812 | 0,770 | 0,809 | 0,736 |
| 3 | 226 | 0,770 | 0,743 | −0,026 | 0,712 | 0,690 | 0,530 | 0,526 |
| 4 | 230 | 0,770 | 0,743 | −0,026 | 0,742 | 0,708 | 0,614 | 0,599 |

A4 unggul di 2 fold dan kalah di 3 fold, dengan selisih berbalik arah antar fold. Pola ini khas dua model yang secara statistik setara.

### Recall Level 3 per fold (benar/total)

| Fold | A3 | A4 |
|---|---|---|
| 0 | 1/4 | 1/4 |
| 1 | 2/4 | 2/4 |
| 2 | 2/2 | 1/2 |
| 3 | 0/2 | 0/2 |
| 4 | 1/7 | 1/7 |
| Total | 6/19 | 5/19 |

Perbedaan A3 dan A4 pada Level 3 hanya satu citra (fold 2).

## 5. Interpretasi

1. **Baseline kuat dan sah.** Akurasi pooled ~79% dan akurasi ±1 99,6% dicapai dengan protokol bersih: 1.204 citra, label dan count NNEW, duplikat dipaksa satu fold, tanpa augmentasi offline. Hampir semua kesalahan meleset hanya satu kelas.
2. **Novelty A4 belum terbukti, dan penyebabnya kemungkinan setelan.** Dengan `lam = 0,5`, analisis lokal (`scripts/analyze_morph_score.py`) menunjukkan target A4 hanya berbeda 0,023 (L1 rata-rata) dari A3, dengan 12% citra berubah lebih dari 0,05 dan argmax target berubah pada 0,0% citra. Pada `lam = 1,5`: 0,066, 48% citra, 0,2%. Hasil exp01 tidak menguji ide CM-LDS secara layak; hasil ini menunjukkan `lam = 0,5` tidak cukup.
3. **Pola kemungkinan (belum signifikan).** A4 menaikkan recall L2 (0,63 → 0,70) dan menurunkan recall L1 (0,79 → 0,75): kesalahan L1→L2 naik dari 24 ke 33. A4 tampak sedikit condong ke kelas lebih tinggi. CI per kelas tumpang tindih sehingga ini petunjuk, bukan temuan.
4. **Kesalahan dominan di batas L0↔L1** (A3: 75 + 96; A4: 68 + 110), yaitu batas ≤5 lesi.
5. **Level 3 lemah.** Hanya 19 citra L3 di seluruh data. Count head cenderung menaksir terlalu rendah (68–74% L3 diprediksi < 51 lesi). CI recall L3 sangat lebar, sehingga tidak ada kesimpulan kuat tentang L3.
6. **Segmentasi lemah (Dice ≈ 0,45).** Mask adalah pseudo-mask (weak supervision); Dice tidak boleh dijadikan klaim kekuatan.

## 6. Keterbatasan

- Satu seed (42): variasi acak training tidak diukur. Bootstrap hanya mengukur variasi sampel data.
- `lam` belum dituning pada validasi sebelum run final. Fold uji sudah terbuka sekali di exp01, sehingga setelan baru harus dipilih dari validasi (langkah 4), bukan dari hasil uji exp01.
- Checkpoint = epoch terakhir, tanpa validasi; tidak ada pemilihan model berbasis uji.
- Paket v1 memakai padding pantulan yang berkorelasi dengan kelas (rata-rata 21,5% padding pada L3). Pengaruhnya terhadap hasil belum diukur; paket `v2pad` disiapkan untuk pembanding tetapi belum dijalankan.
- Pasangan near-duplicate (dHash ≤ 2) belum ditinjau manual.
- `code_commit` tercatat `unknown` di `config.json`; versi kode dapat ditelusuri lewat `cmlds_code.zip` yang diunggah.
- Varian A0, A1, A2, A5 belum dijalankan, jadi kontribusi segmentasi, count, dan AMFM belum terukur.

## 7. Keputusan dan langkah berikut

| Opsi | Biaya | Hasil yang mungkin |
|---|---|---|
| **A. Ulang A4 saja dengan `lam = 1,5` (`EXPERIMENT = exp02_lam1.5`)** | 5 run × ±87 menit ≈ 7,3 jam | Jika CI selisih tidak memuat 0 dan positif → klaim CM-LDS dapat dipertahankan; jika tidak → kesimpulan A4 ≈ A3 menguat dengan setelan yang layak |
| B. Berhenti di exp01 | 0 | Klaim diturunkan: kerangka bersih + audit data + bukti bahwa pelunakan label berbasis morfologi (`lam = 0,5`) tidak menambah manfaat di atas LDS count |

Urutan yang disarankan untuk opsi A: (1) tuning singkat `lam = 1,5` pada split validasi dalam fold 0 (langkah 4, ±80 menit); (2) jika masuk akal, jalankan 5 fold A4 dengan `lam` terpilih; (3) bandingkan berpasangan terhadap A3 exp01 (fold dan seed sama, sehingga pasangan valid); (4) catat urutan eksperimen secara jujur di tesis.

## 8. Rujukan berkas

| Isi | Lokasi |
|---|---|
| Laporan pooled otomatis | Drive `…/exp01/reports/pooled_report.md`, `pooled_summary.csv`, `pooled_results.json` |
| Hasil per run | Drive `…/exp01/{A3,A4}/f{0-4}_s42/{config,metrics}.json`, `test_predictions.csv`, `history.json`, `training.log` |
| Grafik, confusion matrix, galeri salah tebak | Drive `…/exp01/visuals/` |
| Analisis skor morfologi | `cmlds_pipeline/scripts/analyze_morph_score.py` |
| Desain metode | `docs/metode_training_usulan.md`, `cmlds_pipeline/DOKUMENTASI.md` |
