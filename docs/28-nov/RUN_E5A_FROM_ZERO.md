# E5a From Zero — Tanpa Step 1–49

Panduan menjalankan **E5a 100 epoch** dari kondisi kosong: hanya butuh akun
Colab, Google Drive berisi dataset, dan repo GitHub. Tidak memakai variabel,
manifest, atau output dari Step 1–49.

Cell notebook: **Step 51 — From zero**.
Panduan konsep/metrik: `docs/28-nov/E5A_GUIDE.md`.

---

## 1. Apa yang dilakukan Step 51

1. Mount Google Drive.
2. Menyiapkan repo/scripts:
   - pakai `/content/acne_segmentation_github` kalau ada;
   - pakai repo di Drive kalau ada;
   - kalau tidak, `git clone` dari GitHub.
3. Mencari dataset di Drive/Colab:
   - `Acne04-v2_annotations.json`
   - `NNEW_trainval_0.txt` + `NNEW_test_0.txt`
   - folder `JPEGImages`
4. Membuat manifest v2 dari nol:
   - `bootstrap_v2_manifest.py`
   - membaca citra + anotasi + NNEW
   - menjalankan `refine_masks_color_v2.py` untuk 1.204 citra
   - menghasilkan `refined_manifest_v2.csv`
5. Menjalankan E5a:
   - Step 42 exact duplicate
   - Step 43B split 60/40
   - Step 45 controlled augmentation
   - Step 45b ringkasan data
   - Step 46 gate
   - Step 47 training 100 epoch + count head
   - Step 48 evaluasi test

Semua output di:

```
/content/drive/MyDrive/acne_project/output/e5a_from_zero_<timestamp>/
├── manifest_bootstrap/
│   └── refined_manifest_v2.csv
└── run/
    ├── step42_exact/
    ├── step43_split/
    ├── step45_controlled/
    ├── training_data_summary.json / .md
    ├── step46_gate/
    ├── training_run/
    ├── step48_infer/
    ├── step48_report/
    └── logs/
```

---

## 2. Yang harus ada di Drive

Minimal:

| File/folder | Contoh lokasi |
|---|---|
| `Acne04-v2_annotations.json` | `/content/drive/MyDrive/.../Acne04-v2_annotations.json` |
| `NNEW_trainval_0.txt`, `NNEW_test_0.txt` | `/content/acne_images/Classification/` |
| `JPEGImages/levle0_0.jpg`, dst. | `/content/acne_images/Classification/JPEGImages/` |

Step 51 mencari otomatis di:

```
/content/acne_images
/content
/content/drive/MyDrive/acne_project
/content/drive/MyDrive/dataset-acne
/content/drive/MyDrive
```

Kalau tidak ditemukan, set manual di bagian atas cell:

```python
DATASET_CLASSIFICATION_DIR = Path('/path/ke/Classification')
DATASET_IMAGE_DIR = Path('/path/ke/JPEGImages')
DATASET_ANNOTATIONS = Path('/path/ke/Acne04-v2_annotations.json')
```

---

## 3. Cara menjalankan

Buka Step 51. Pilih stage:

```python
FROM_ZERO_STAGE = 'full'   # 'setup' | 'manifest' | 'full'
```

| Stage | Yang dilakukan |
|---|---|
| `setup` | mount Drive, cek repo, cari dataset; berhenti |
| `manifest` | setup + bootstrap manifest 1.204 citra; berhenti |
| `full` | semuanya + training 100 epoch + evaluasi |

`RUN_ID` di cell Step 51 menentukan folder output persisten. Pakai ID yang
belum pernah digunakan untuk run baru. Untuk melanjutkan stage `manifest` ke
`full`, pertahankan `RUN_ID` yang sama. Jangan ganti ID di tengah run.

Disarankan:

1. `'setup'` — pastikan path dataset benar.
2. `'manifest'` — pastikan `refined_manifest_v2.csv` terbentuk.
3. `'full'` — training + evaluasi.

Kalau path sudah yakin, `'full'` langsung juga boleh.

---

## 4. Waktu dan beban

| Tahap | Perkiraan |
|---|---|
| Setup + cari dataset | cepat |
| Bootstrap manifest 1.204 citra | CPU, bisa 10–30+ menit |
| Step 42–46 | CPU, beberapa menit |
| Step 47 training 100 epoch | GPU, paling lama |
| Step 48 evaluasi | menit |

Bootstrap hanya dijalankan sekali. Kalau `refined_manifest_v2.csv` sudah ada,
Step 51 melewatinya.

---

## 5. Batasan yang harus dicatat

- **Near-duplicate dilewati.** Split hanya exact-duplicate grouping.
- **Audit visual Step 44 tidak dijalankan.** Step 46 menerima penanda
  `visual_audit_deferred.md`, bukan bukti audit. Catat sebagai batasan.
- **Level 3 kecil.** Test L3 sekitar 8 citra; CI lebar.
- **Bootstrap memakai split NNEW fold 0** hanya untuk membuat mask/manifest.
  Split training sebenarnya dibuat ulang oleh Step 43B (60/40).
- **Repo harus sudah berisi script terbaru.** Kalau clone dari GitHub, pastikan
  perubahan sudah di-push.

---

## 6. Verifikasi setelah training

```bash
python scripts/verify_run_artifacts.py \
  --run-dir <work_root>/run/training_run \
  --expected-epochs 100 \
  --backup-dir <backup>/training_run
```

Yang harus benar:

- `config.count_head == true`
- `epochs_completed == 100`
- `test_metrics == null`
- `checkpoint_selection == final_epoch_no_validation`
- `best_model.pt` dan `epoch_metrics.csv` ada
- hash sama dengan backup

`training_data_summary.md` memberi jumlah train/test per kelas, synthetic share,
dan `expected_updates`.

---

## 7. Troubleshooting

| Gejala | Penyebab | Solusi |
|---|---|---|
| `Acne04-v2_annotations.json tidak ditemukan` | Dataset belum di Drive/Colab | Set `DATASET_ANNOTATIONS` |
| `NNEW_trainval_0.txt tidak ditemukan` | Folder Classification salah | Set `DATASET_CLASSIFICATION_DIR` |
| `JPEGImages tidak ditemukan` | Gambar di folder lain | Set `DATASET_IMAGE_DIR` |
| `git clone` gagal | Repo privat / jaringan | Mount repo di Drive atau set `REPO_DIR` |
| `run_e5a_100ep_fresh.py tidak ada` | Script belum di-push | Push repo terbaru |
| Bootstrap gagal | Gambar tidak cocok dengan anotasi | Cek dimensi citra vs JSON |
| `cv2` tidak ada | Colab tanpa OpenCV | Cell mencoba `pip install opencv-python-headless` |
| Gate Step 46 belum PASS | Artefak tidak lengkap | Baca `run/step46_gate/pretraining_go_no_go.md` |

---

## 8. Perbedaan dengan Step 50

| | Step 50 | Step 51 |
|---|---|---|
| Asumsi manifest | Sudah ada | Dibuat dari nol |
| Asumsi Step 1–49 | Variabel/path dasar | Tidak ada |
| Bootstrap 1.204 citra | Tidak | Ya, sekali |
| Audit visual | Perlu file Step 44 | `DEFERRED` |
| Cocok untuk | Sesudah setup lama | Colab baru dari nol |
