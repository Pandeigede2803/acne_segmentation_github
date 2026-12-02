# cmlds_pipeline: proses baru (CM-LDS)

Folder ini berisi **semua proses baru** (preprocessing, augmentasi, training) untuk metode
*Count-and-Morphology-Aware LDS*. Run lama (`output/fresh_amfm_60_40_*`, `acne_colab_*.ipynb`)
**tidak diubah** dan tidak dipakai di sini kecuali sebagai sumber artefak (lihat "Sumber yang dipakai ulang").

Rujukan desain: `docs/rencana_perbaikan_novelty.md`, `docs/metode_training_usulan.md`,
`docs/ringkasan-jurnal-pembanding-utama.md`.

## Beda dari proses lama

| Aspek | Lama | Baru (folder ini) |
|---|---|---|
| Target count | `n_circles` (akurasi ke label hanya ~30%) | **`nnew_count`** (konsisten 100% dengan label) |
| Label | manifest campuran | **NNEW** resmi (L0 487, L1 576, L2 122, L3 19) |
| Split | 60/40 satu kali | **5 fold resmi NNEW**, duplikat persis satu fold |
| Augmentasi | offline (6 salinan/foto) + online | **hanya online**, citra+mask+lingkaran ikut ditransformasi |
| Loss label | MA-LDS label-centered | **CM-LDS** (count NNEW + morfologi GT) |
| Preprocessing | campuran | letterbox 512, **tanpa enhancement**, mask dari citra asli |

## Struktur

```
cmlds_pipeline/
├── README.md
├── configs/protocol.json     # protokol terkunci (dataset, fold, preprocessing, augmentasi)
├── scripts/                  # skrip baru: build package, training, evaluasi
├── notebooks/                # notebook Colab (hanya training)
├── tests/                    # tes skrip baru
├── data/                     # (gitignored) paket data lokal
│   ├── package/              #   manifest.csv, citra 512, mask, dataset_card.json, zip
│   └── reports/              #   laporan audit (duplikat, fold, mask fallback)
└── runs/                     # (gitignored) hasil training per fold/seed
```

## Alur kerja

1. **Lokal, sekali jalan:** rakit paket data → `data/package/` → zip → unggah ke Drive.
2. **Colab:** salin zip ke disk Colab, unzip, jalankan training (augmentasi online).
3. **Lokal:** evaluasi pooled out-of-fold, ablation, tabel hasil.

## Sumber yang dipakai ulang (read-only)

- `output/fresh_amfm_60_40_no_val_50e_01/bootstrap_v2/` : citra letterbox 512 tanpa enhancement, refined mask, circle mask.
- `../acne04v2/Acne04-v2_annotations.json` : lingkaran `(cx, cy, r)` 1.204 citra.
- `../acne04v2/klasifikasi/NNEW_*.txt` : label dan count resmi, fold resmi.
- `output/.../exact_duplicates/` : grup duplikat persis.

## Aturan

- Count NNEW **hanya** target training. Saat inferensi hanya prediksi `N̂` yang dipakai.
- Test fold dibuka sekali. Tuning hanya di split dalam (inner) dari trainval fold 0.
- Setiap run mencatat: commit kode, hash manifest, seed, fold.
- Jangan mengubah file di luar folder ini tanpa mencatatnya di sini.

## Status

- [x] Folder dan protokol (draft)
- [ ] Skrip rakit paket data (`scripts/build_package.py`)
- [ ] Audit: fold khusus (5 tumpang tindih, 2 tanpa fold), duplikat, % mask fallback
- [ ] Skrip training (count NNEW, CM-LDS, augmentasi online)
- [ ] Notebook Colab
- [ ] Eksperimen kecil A3 vs A4 pada satu fold
