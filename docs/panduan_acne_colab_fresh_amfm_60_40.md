# Panduan sederhana: `acne_colab_fresh_amfm_60_40.ipynb`

Notebook ini dipakai untuk **training dan testing model jerawat di Google Colab GPU**, bukan di Mac. Model menggabungkan segmentasi, klasifikasi empat tingkat jerawat (`levle0`–`levle3`), dan perkiraan jumlah lesi (*count head*). Notebook hanya punya tiga langkah: menyiapkan lokasi file, training, lalu testing. Pembuatan mask, split, dan augmentasi **tidak** dilakukan oleh notebook ini; semuanya harus sudah tersedia.

## 1. Siapkan data dan Colab

Di Google Drive, pastikan folder berikut sudah ada:

```text
MyDrive/acne_project/output/fresh_amfm_60_40_no_val_50e_01/
├── bootstrap_v2/
│   ├── preprocessed_images/
│   └── v2_masks/
├── split_60_40_no_val/
│   └── split_manifest.csv
└── augmentation_target300_cap7/
    ├── controlled_aug_manifest.csv
    └── aug_pairs/
```

`controlled_aug_manifest.csv` adalah daftar gambar untuk training dan testing; isinya menunjuk ke gambar dan mask pada folder di atas. File itu memuat kolom `split` (`train`/`test`), `label_index`, `nnew_count`, dan path gambar/mask. Pada paket yang disiapkan: **1008 baris train** (termasuk 312 gambar augmentasi) dan **464 baris test**. Sebelum augmentasi, hasil split adalah 696 train dan 464 test; jumlahnya tidak persis 60/40 karena pengelompokan duplikat. Tidak ada validation.

Buka [`acne_colab_fresh_amfm_60_40.ipynb`](../acne_colab_fresh_amfm_60_40.ipynb) di Colab. Pilih **Runtime → Change runtime type → T4 GPU** (atau GPU lain) sebelum training. Untuk memeriksa GPU tanpa memulai training, jalankan cell berikut:

```python
import torch
print("CUDA aktif:", torch.cuda.is_available())
```

Jika `False`, **jangan jalankan Step 2**. Periksa jenis runtime Colab dan sambungkan ulang. Notebook memakai `DEVICE = "auto"`, yang akan memilih CPU jika tidak ada GPU; notebook **tidak** menghentikan training CPU secara otomatis.

## 2. Step 1 — Lokasi file

Jalankan cell **Step 1**. Path default sudah diarahkan ke folder Drive di atas:

| Variabel | Artinya |
|---|---|
| `PROJECT_DIR` | Folder kode `scripts/`; jika belum ada, Step 1 mencoba clone repo. |
| `TRAIN_MANIFEST` | `controlled_aug_manifest.csv`, sumber train dan test. |
| `EVAL_MANIFEST` | `split_manifest.csv`, dipakai untuk laporan evaluasi. |
| `RUN_DIR` | Tempat menyimpan checkpoint, metrik, dan hasil testing. |
| `CHECKPOINT` | `None` berarti testing memakai `RUN_DIR/best_model.pt`. |

Step 1 memasang Drive bila perlu, memeriksa file, dan mencoba mengganti path lama `/Users/...` dalam CSV/JSON **di folder eksperimen Drive** menjadi path Drive. Itu *tidak* mengunduh file yang belum di-upload. Agar yakin, jalankan pemeriksaan ini setelah Step 1:

```python
import csv
from pathlib import Path

rows = list(csv.DictReader(TRAIN_MANIFEST.open()))
for key in ("preprocessed_path", "refined_mask"):
    missing = [r[key] for r in rows if not Path(r[key]).is_file()]
    print(key, "tidak ditemukan:", len(missing), "contoh:", missing[:2])
```

**Kedua angka harus 0.** Jika masih ada file yang hilang, berhenti: periksa isi folder Drive atau lokasi `TRAIN_MANIFEST`. Jangan mulai training dulu.

> **Penting:** Menjalankan ulang Step 1 mengatur `ALLOW_TRAINING` kembali ke `False`. Jika mengubah pengaturan di Step 1, jalankan cell itu ulang, lalu pastikan nilainya `True` sebelum Step 2.

## 3. Step 2 — Training

Di Step 1 ubah:

```python
ALLOW_TRAINING = True
```

Jalankan **ulang Step 1**, lalu jalankan **Step 2**. Secara default, training memakai gambar 512 × 512, batch 8, pretrained ResNet-50, 30 epoch pertama dengan encoder dibekukan, dan 20 epoch berikutnya dengan encoder dilatih. Tidak ada validation atau early stopping; checkpoint yang dipakai adalah epoch terakhir. Test **tidak** dievaluasi selama training.

Jika GPU Colab kehabisan memori (*CUDA out of memory*), ubah `BATCH_SIZE = 4` atau `2` di Step 1 dan gunakan **`RUN_DIR` baru yang kosong** untuk memulai run baru. Jangan menghapus checkpoint yang sudah ada. Kalau Step 2 menampilkan `RUN_DIR tidak kosong`, artinya folder itu sudah berisi file; pilih nama folder run baru. Notebook ini tidak menyediakan tombol resume langsung.

Setelah selesai, di `RUN_DIR` akan ada antara lain:

```text
training.log        ← teks progres dan error yang tersimpan selama proses berjalan
epoch_metrics.csv   ← satu baris metrik untuk setiap epoch yang selesai
history_partial.json← riwayat sementara setiap epoch yang selesai
best_model.pt       ← model dari epoch terakhir, digunakan untuk testing
last_checkpoint.pt  ← checkpoint yang menyimpan state training
metrics.json        ← pengaturan, riwayat, dan metrik training
```

**Pantau progres tanpa menunggu notebook terbuka:** buka `RUN_DIR/training.log` untuk melihat pesan epoch dan error. `epoch_metrics.csv` serta `history_partial.json` ditulis ulang oleh trainer **setelah setiap epoch selesai** (tidak bertambah per batch). Jika proses terhenti di tengah epoch, baris epoch itu belum ada; baris epoch sebelumnya tetap tersimpan. `metrics.json` baru dibuat setelah training selesai. `best_model.pt` juga baru ditulis saat training tanpa validation mencapai akhir. File log teks `training.log` ditambahkan oleh notebook/runner yang sudah diperbarui; pada notebook versi lama hanya dua file metrik per epoch yang tersedia.

**Jangan jalankan Step 3 sebelum `best_model.pt` ada.** Bila Step 2 gagal sebelum selesai, `best_model.pt` mungkin belum dibuat. Pesan `CalledProcessError` hanya menandakan proses berhenti; penyebab sebenarnya biasanya tertulis **di output beberapa baris sebelum traceback**.

## 4. Step 3 — Testing

Jalankan **Step 3** sesudah training berhasil. Cell ini membaca `RUN_DIR/best_model.pt` (atau path dari `CHECKPOINT` jika diisi), memprediksi gambar dengan `split=test`, lalu membuat laporan. Step 3 **tidak melatih model**.

Jika checkpoint berada di folder run lain, di Step 1 ubah `RUN_DIR` ke **folder yang benar-benar berisi `best_model.pt` dan `metrics.json`**, lalu jalankan Step 1 ulang. Alternatifnya isi `CHECKPOINT = Path(r"/content/drive/MyDrive/.../best_model.pt")`. Jangan mengarahkan testing ke folder yang belum selesai training.

Hasil testing tersimpan di:

```text
RUN_DIR/
├── test_inference/
│   └── testing_predictions.csv
└── test_report/
    ├── test_metrics.json
    ├── classification_report.csv
    ├── confusion_matrix.png
    └── final_research_report.md
```

Di layar akan ditampilkan **Macro F1**, **accuracy**, F1 setiap kelas, dan galat perkiraan jumlah lesi. Macro F1 adalah rata-rata F1 empat kelas (setiap kelas punya bobot sama); accuracy adalah persentase prediksi kelas yang benar.

## Jika muncul error

| Pesan | Arti / tindakan |
|---|---|
| `Set ALLOW_TRAINING = True` | Ubah ke `True` di Step 1, **jalankan Step 1 ulang**, kemudian Step 2. |
| `CUDA aktif: False` | Colab sedang tanpa GPU. Pilih runtime GPU sebelum Step 2. |
| `preprocessed_path/refined_mask tidak ditemukan` | Path manifest tidak cocok atau file gambar/mask belum ada di Drive. Lihat pemeriksaan di Step 1. |
| `RUN_DIR tidak kosong` | Folder output training sudah berisi file. Gunakan folder run baru; jangan timpa run lama. |
| `Checkpoint tidak ditemukan` | Training belum menghasilkan `best_model.pt`, atau `RUN_DIR` menunjuk ke folder yang salah. |
| `CalledProcessError` | Cari error asli di output proses **sebelum** traceback. |

**Ringkasnya:** pilih GPU → jalankan Step 1 → pastikan path hilang = 0 → set `ALLOW_TRAINING = True` dan jalankan ulang Step 1 → Step 2 sampai `best_model.pt` terbentuk → Step 3. Tidak ada training di Mac dalam panduan ini.
