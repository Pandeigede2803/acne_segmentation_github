# Rujukan BAB II (batas maksimal 5 tahun: 2021 ke atas, per Des 2026)

## Yang dipakai di naskah (urut abjad, gaya APA sementara)

| Rujukan | Tahun | Dipakai di | Status |
|---|---|---|---|
| Alzahrani, S., dkk. (2022). Attention mechanism guided deep regression model for acne severity grading. *Computers, 11*(3), 31. https://doi.org/10.3390/computers11030031 | 2022 | 2.1, 2.2.2 | Judul dari `docs/paper-pembanding.md`; nama depan penulis belum ada |
| Bowyer, S., Aitchison, L., & Ivanova, D. R. (2025). Position: Don't use the CLT in LLM evals with fewer than a few hundred datapoints. *Proceedings of the 42nd International Conference on Machine Learning (ICML), PMLR 267*, 81143–81184. | 2025 | 2.2.7 | Terverifikasi (PMLR). Domainnya evaluasi LLM, dipakai hanya untuk klaim statistik umum |
| Chen, Y.-Y., dkk. (2025). [judul perlu dilengkapi]. *Bioengineering, 12*(4), 342. PMC12024611. | 2025 | 2.1 | Judul belum ada |
| El Jurdi, R., Varoquaux, G., & Colliot, O. (2023). Confidence intervals for performance estimates in brain MRI segmentation. arXiv:2307.10926. | 2023 | 2.2.7 | **Preprint**, venue jurnal tidak terkonfirmasi. Judul awal v1: "Confidence intervals for performance estimates in 3D medical image segmentation" |
| Gao, N., dkk. (2025). [judul perlu dilengkapi]. *Scientific Reports, 15*. PMC11706930. | 2025 | 2.1 | Judul belum ada |
| Gazeau, dkk. (2024). AcneAI: A new acne severity assessment method using digital images and deep learning. *MICCAI 2024*, paper 2216. https://papers.miccai.org/miccai-2024/paper/2216_paper.pdf | 2024 | 2.1, 2.2.1 | DOI di `paper-pembanding.md`: 10.1007/978-3-031-72086-4_7 |
| Huang, Y., Lin, L., Cheng, P., Lyu, J., Tam, R., & Tang, X. (2023). Identifying the key components in ResNet-50 for diabetic retinopathy grading from fundus images: A systematic investigation. *Diagnostics, 13*(10), 1664. https://doi.org/10.3390/diagnostics13101664 | 2023 | 2.2.6 | Terverifikasi. Dipakai untuk QWK pada penilaian berjenjang |
| Kou, Z., Jia, Y., Wang, J., & Geng, X. (2023). Inaccurate label distribution learning. arXiv:2302.13000. | 2023 | 2.2.4 | **Preprint**; venue jurnal tidak terkonfirmasi |
| Lin, Y., dkk. (2022). [judul perlu dilengkapi]. *Computer Methods and Programs in Biomedicine, 221*. | 2022 | 2.1, 2.2.5 | Judul belum ada |
| Lin, Y., dkk. (2023). [judul perlu dilengkapi]. *Expert Systems with Applications, 228*. | 2023 | 2.1 | Judul belum ada |
| Prokhorov, K., & Kalinin, A. A. (2024). Improving acne image grading with label distribution smoothing. *IEEE ISBI 2024*. arXiv:2403.00268. https://doi.org/10.1109/ISBI56570.2024.10635668 | 2024 | 2.1, 2.2.1, 2.2.4 | Terverifikasi; juga memuat ambang Hayashi |
| Punn, N. S., & Agarwal, S. (2022). Modality specific U-Net variants for biomedical image segmentation: A survey. *Artificial Intelligence Review, 55*, 5845–5889. https://doi.org/10.1007/s10462-022-10152-1 | 2022 | 2.2.2 | DOI dan tahun terverifikasi; **volume dan halaman dari ingatan saya, cek ke situs penerbit** |
| Shahriar, M. M., Mridha, M. F., & Islam, M. R. (2026). LENS-GRF: Permutation-invariant lesion evidence network with gated residual fusion for acne severity grading and multi-rater clinical oracle analysis. arXiv:2610.00294. | 2026 | 2.1 | Dari Daftar Pustaka lama; **preprint** |
| Wightman, R., Touvron, H., & Jégou, H. (2021). ResNet strikes back: An improved training procedure in timm. arXiv:2110.00476 (NeurIPS 2021 Workshop). | 2021 | 2.2.2 | Terverifikasi |
| Wu, X., Wen, N., Liang, J., Lai, Y.-K., She, D., Cheng, M.-M., & Yang, J. (2019). Joint acne image grading and counting via label distribution learning. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*. | **2019** | 2.1, 2.2.1, 2.2.4 | **Pengecualian**, lihat di bawah |

## Rujukan lama yang dihapus dari BAB II

| Dihapus | Tahun | Diganti dengan |
|---|---|---|
| Hayashi dkk. | 2008 | Prokhorov & Kalinin (2024) untuk ambang 5/20/50 |
| He dkk. | 2016 | Wightman dkk. (2021) |
| Yu & Koltun | 2016 | Punn & Agarwal (2022), Alzahrani dkk. (2022) |
| Geng | 2016 | Kou dkk. (2023) |
| Cohen | 1968 | Huang dkk. (2023) |
| Efron & Tibshirani | 1993 | El Jurdi dkk. (2023) |
| Wilson | 1927 | Bowyer dkk. (2025) |

Hapus ketujuh entri ini dari Daftar Pustaka bila tidak dipakai di bab lain. Cek BAB III dan IV: `grep` di draf Anda untuk "Hayashi dkk.", "He dkk.", "Cohen", "Efron", "Wilson".

## Keputusan untuk Anda

1. **Wu dkk. (2019) tetap ada.** Ini publikasi asli dataset ACNE04, jadi tidak ada penggantinya. Dokumen Anda sendiri (`ringkasan-jurnal-pembanding-utama.md`) sudah menetapkannya sebagai "sumber dataset, bukan pembanding". Tanyakan ke pembimbing apakah pengecualian ini diterima. Kalau tidak, ganti dengan "ACNE04 (Gazeau dkk., 2024)", tetapi kehilangan atribusi ke pembuat dataset.
2. **Rujukan metode klasik sebenarnya sumber primernya.** Menyitir ResNet, kappa, bootstrap, dan Wilson lewat paper terbaru berarti Anda menyitir pemakai metode, bukan penemunya. Penguji bisa saja menanyakan itu. Kalau pembimbing keberatan, balik ke sumber asli untuk konsep dasar saja dan jelaskan sebagai pengecualian.
3. **Dua preprint** (El Jurdi dkk., Kou dkk.) plus Shahriar dkk. belum terbit di jurnal bereputasi. Kalau pembimbing mensyaratkan jurnal atau prosiding saja, carilah pengganti yang terbit.
