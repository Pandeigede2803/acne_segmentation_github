# Evaluasi pooled: all

Bootstrap per grup duplikat, 95% CI.

## A0 (seed 42) | fold: [0, 1, 2, 3, 4] | n=1204

| metrik | nilai [95% CI] |
|---|---|
| accuracy | 0.767 [0.742, 0.791] |
| macro_f1 | 0.658 [0.589, 0.716] |
| kappa | 0.615 [0.575, 0.654] |
| qwk | 0.758 [0.726, 0.786] |
| adjacent_accuracy | 0.997 [0.993, 0.999] |
| ordinal_mae | 0.237 [0.212, 0.262] |
| recall L0 | 0.869 [0.838, 0.898] |
| recall L1 | 0.696 [0.658, 0.734] |
| recall L2 | 0.770 [0.694, 0.844] |
| recall L3 | 0.263 [0.067, 0.474] |
| recall L3 (Wilson, 5/19) | 0.263 [0.118, 0.488] |
| Dice / IoU | 0.009 / 0.004 |
| Count MAE (L0-L2) | 7.49 |
| L3 dengan prediksi count < 51 | 1.000 |

Tanpa `dup_label_conflict` (n=1175): acc 0.769, macro-F1 0.658, QWK 0.758, recall L3 0.263

Confusion matrix (baris = asli):

| asli \ pred | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| L0 | 423 | 63 | 1 | 0 |
| L1 | 126 | 401 | 49 | 0 |
| L2 | 0 | 26 | 94 | 2 |
| L3 | 0 | 3 | 11 | 5 |

## A1 (seed 42) | fold: [0, 1, 2, 3, 4] | n=1204

| metrik | nilai [95% CI] |
|---|---|
| accuracy | 0.786 [0.761, 0.809] |
| macro_f1 | 0.681 [0.615, 0.740] |
| kappa | 0.646 [0.605, 0.684] |
| qwk | 0.771 [0.739, 0.799] |
| adjacent_accuracy | 0.995 [0.990, 0.998] |
| ordinal_mae | 0.219 [0.196, 0.245] |
| recall L0 | 0.856 [0.825, 0.886] |
| recall L1 | 0.743 [0.703, 0.779] |
| recall L2 | 0.779 [0.701, 0.848] |
| recall L3 | 0.316 [0.120, 0.542] |
| recall L3 (Wilson, 6/19) | 0.316 [0.154, 0.540] |
| Dice / IoU | 0.450 / 0.305 |
| Count MAE (L0-L2) | 7.48 |
| L3 dengan prediksi count < 51 | 1.000 |

Tanpa `dup_label_conflict` (n=1175): acc 0.788, macro-F1 0.682, QWK 0.771, recall L3 0.316

Confusion matrix (baris = asli):

| asli \ pred | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| L0 | 417 | 68 | 2 | 0 |
| L1 | 100 | 428 | 48 | 0 |
| L2 | 0 | 24 | 95 | 3 |
| L3 | 0 | 4 | 9 | 6 |

## A2 (seed 42) | fold: [0, 1, 2, 3, 4] | n=1204

| metrik | nilai [95% CI] |
|---|---|
| accuracy | 0.794 [0.769, 0.817] |
| macro_f1 | 0.673 [0.606, 0.732] |
| kappa | 0.657 [0.616, 0.694] |
| qwk | 0.779 [0.749, 0.806] |
| adjacent_accuracy | 0.997 [0.993, 0.999] |
| ordinal_mae | 0.209 [0.186, 0.235] |
| recall L0 | 0.834 [0.800, 0.865] |
| recall L1 | 0.783 [0.748, 0.815] |
| recall L2 | 0.770 [0.695, 0.839] |
| recall L3 | 0.263 [0.067, 0.474] |
| recall L3 (Wilson, 5/19) | 0.263 [0.118, 0.488] |
| Dice / IoU | 0.453 / 0.307 |
| Count MAE (L0-L2) | 2.86 |
| L3 dengan prediksi count < 51 | 0.737 |

Tanpa `dup_label_conflict` (n=1175): acc 0.797, macro-F1 0.674, QWK 0.780, recall L3 0.263

Confusion matrix (baris = asli):

| asli \ pred | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| L0 | 406 | 80 | 1 | 0 |
| L1 | 83 | 451 | 42 | 0 |
| L2 | 0 | 25 | 94 | 3 |
| L3 | 0 | 3 | 11 | 5 |

## A3 (seed 42) | fold: [0, 1, 2, 3, 4] | n=1204

| metrik | nilai [95% CI] |
|---|---|
| accuracy | 0.790 [0.766, 0.813] |
| macro_f1 | 0.672 [0.605, 0.727] |
| kappa | 0.645 [0.605, 0.682] |
| qwk | 0.765 [0.733, 0.793] |
| adjacent_accuracy | 0.996 [0.992, 0.999] |
| ordinal_mae | 0.214 [0.191, 0.239] |
| recall L0 | 0.846 [0.813, 0.876] |
| recall L1 | 0.792 [0.756, 0.824] |
| recall L2 | 0.631 [0.543, 0.712] |
| recall L3 | 0.316 [0.115, 0.529] |
| recall L3 (Wilson, 6/19) | 0.316 [0.154, 0.540] |
| Dice / IoU | 0.453 / 0.307 |
| Count MAE (L0-L2) | 3.10 |
| L3 dengan prediksi count < 51 | 0.684 |

Tanpa `dup_label_conflict` (n=1175): acc 0.794, macro-F1 0.674, QWK 0.768, recall L3 0.316

Confusion matrix (baris = asli):

| asli \ pred | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| L0 | 412 | 75 | 0 | 0 |
| L1 | 96 | 456 | 24 | 0 |
| L2 | 0 | 40 | 77 | 5 |
| L3 | 0 | 5 | 8 | 6 |

## A4 (seed 42) | fold: [0, 1, 2, 3, 4] | n=1204

| metrik | nilai [95% CI] |
|---|---|
| accuracy | 0.782 [0.756, 0.804] |
| macro_f1 | 0.666 [0.596, 0.725] |
| kappa | 0.634 [0.591, 0.672] |
| qwk | 0.758 [0.726, 0.786] |
| adjacent_accuracy | 0.995 [0.991, 0.998] |
| ordinal_mae | 0.223 [0.200, 0.250] |
| recall L0 | 0.858 [0.826, 0.887] |
| recall L1 | 0.752 [0.715, 0.786] |
| recall L2 | 0.697 [0.614, 0.773] |
| recall L3 | 0.263 [0.067, 0.474] |
| recall L3 (Wilson, 5/19) | 0.263 [0.118, 0.488] |
| Dice / IoU | 0.453 / 0.306 |
| Count MAE (L0-L2) | 3.16 |
| L3 dengan prediksi count < 51 | 0.737 |

Tanpa `dup_label_conflict` (n=1175): acc 0.784, macro-F1 0.665, QWK 0.757, recall L3 0.263

Confusion matrix (baris = asli):

| asli \ pred | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| L0 | 418 | 68 | 1 | 0 |
| L1 | 110 | 433 | 33 | 0 |
| L2 | 0 | 35 | 85 | 2 |
| L3 | 0 | 5 | 9 | 5 |

## A5 (seed 42) | fold: [0, 1, 2, 3, 4] | n=1204

| metrik | nilai [95% CI] |
|---|---|
| accuracy | 0.760 [0.735, 0.784] |
| macro_f1 | 0.653 [0.588, 0.710] |
| kappa | 0.604 [0.562, 0.643] |
| qwk | 0.745 [0.713, 0.775] |
| adjacent_accuracy | 0.993 [0.988, 0.998] |
| ordinal_mae | 0.247 [0.222, 0.273] |
| recall L0 | 0.899 [0.872, 0.924] |
| recall L1 | 0.665 [0.624, 0.703] |
| recall L2 | 0.721 [0.640, 0.796] |
| recall L3 | 0.316 [0.120, 0.542] |
| recall L3 (Wilson, 6/19) | 0.316 [0.154, 0.540] |
| Dice / IoU | 0.454 / 0.308 |
| Count MAE (L0-L2) | 3.25 |
| L3 dengan prediksi count < 51 | 0.684 |

Tanpa `dup_label_conflict` (n=1175): acc 0.765, macro-F1 0.656, QWK 0.748, recall L3 0.316

Confusion matrix (baris = asli):

| asli \ pred | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| L0 | 438 | 47 | 2 | 0 |
| L1 | 153 | 383 | 40 | 0 |
| L2 | 1 | 27 | 88 | 6 |
| L3 | 0 | 5 | 8 | 6 |

## A6 (seed 42) | fold: [0, 1, 2, 3, 4] | n=1204

| metrik | nilai [95% CI] |
|---|---|
| accuracy | 0.794 [0.771, 0.817] |
| macro_f1 | 0.688 [0.620, 0.745] |
| kappa | 0.660 [0.621, 0.698] |
| qwk | 0.780 [0.750, 0.809] |
| adjacent_accuracy | 0.995 [0.991, 0.998] |
| ordinal_mae | 0.211 [0.187, 0.235] |
| recall L0 | 0.867 [0.834, 0.896] |
| recall L1 | 0.747 [0.711, 0.782] |
| recall L2 | 0.803 [0.730, 0.867] |
| recall L3 | 0.316 [0.115, 0.529] |
| recall L3 (Wilson, 6/19) | 0.316 [0.154, 0.540] |
| Dice / IoU | 0.454 / 0.307 |
| Count MAE (L0-L2) | 2.96 |
| L3 dengan prediksi count < 51 | 0.579 |

Tanpa `dup_label_conflict` (n=1175): acc 0.797, macro-F1 0.688, QWK 0.780, recall L3 0.316

Confusion matrix (baris = asli):

| asli \ pred | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| L0 | 422 | 63 | 2 | 0 |
| L1 | 105 | 430 | 41 | 0 |
| L2 | 1 | 19 | 98 | 4 |
| L3 | 0 | 3 | 10 | 6 |

## Perbandingan berpasangan A1 - A0 (seed 42)

| metrik | selisih [95% CI] | CI tidak memuat 0 |
|---|---|---|
| accuracy | +0.019 [+0.000, +0.039] | tidak |
| macro_f1 | +0.024 [-0.005, +0.064] | tidak |
| qwk | +0.013 [-0.007, +0.032] | tidak |
| adjacent_accuracy | -0.002 [-0.004, +0.000] | tidak |
| recall_3 | +0.053 [+0.000, +0.182] | tidak |

## Perbandingan berpasangan A2 - A1 (seed 42)

| metrik | selisih [95% CI] | CI tidak memuat 0 |
|---|---|---|
| accuracy | +0.008 [-0.013, +0.030] | tidak |
| macro_f1 | -0.008 [-0.052, +0.031] | tidak |
| qwk | +0.008 [-0.015, +0.030] | tidak |
| adjacent_accuracy | +0.002 [-0.002, +0.005] | tidak |
| recall_3 | -0.053 [-0.182, +0.000] | tidak |

## Perbandingan berpasangan A2 - A0 (seed 42)

| metrik | selisih [95% CI] | CI tidak memuat 0 |
|---|---|---|
| accuracy | +0.027 [+0.005, +0.049] | ya |
| macro_f1 | +0.016 [-0.012, +0.046] | tidak |
| qwk | +0.021 [-0.003, +0.044] | tidak |
| adjacent_accuracy | +0.000 [-0.003, +0.003] | tidak |
| recall_3 | +0.000 [+0.000, +0.000] | tidak |

## Perbandingan berpasangan A3 - A2 (seed 42)

| metrik | selisih [95% CI] | CI tidak memuat 0 |
|---|---|---|
| accuracy | -0.004 [-0.023, +0.015] | tidak |
| macro_f1 | -0.002 [-0.037, +0.040] | tidak |
| qwk | -0.014 [-0.036, +0.007] | tidak |
| adjacent_accuracy | -0.001 [-0.004, +0.002] | tidak |
| recall_3 | +0.053 [+0.000, +0.176] | tidak |

## Perbandingan berpasangan A4 - A3 (seed 42)

| metrik | selisih [95% CI] | CI tidak memuat 0 |
|---|---|---|
| accuracy | -0.008 [-0.026, +0.008] | tidak |
| macro_f1 | -0.006 [-0.046, +0.029] | tidak |
| qwk | -0.008 [-0.027, +0.010] | tidak |
| adjacent_accuracy | -0.001 [-0.003, +0.000] | tidak |
| recall_3 | -0.053 [-0.176, +0.000] | tidak |

## Perbandingan berpasangan A5 - A4 (seed 42)

| metrik | selisih [95% CI] | CI tidak memuat 0 |
|---|---|---|
| accuracy | -0.022 [-0.043, +0.001] | tidak |
| macro_f1 | -0.012 [-0.048, +0.032] | tidak |
| qwk | -0.012 [-0.037, +0.011] | tidak |
| adjacent_accuracy | -0.002 [-0.005, +0.002] | tidak |
| recall_3 | +0.053 [+0.000, +0.182] | tidak |

## Perbandingan berpasangan A6 - A2 (seed 42)

| metrik | selisih [95% CI] | CI tidak memuat 0 |
|---|---|---|
| accuracy | +0.000 [-0.019, +0.020] | tidak |
| macro_f1 | +0.015 [-0.019, +0.057] | tidak |
| qwk | +0.001 [-0.020, +0.021] | tidak |
| adjacent_accuracy | -0.002 [-0.004, +0.000] | tidak |
| recall_3 | +0.053 [+0.000, +0.176] | tidak |

## Perbandingan berpasangan A5 - A6 (seed 42)

| metrik | selisih [95% CI] | CI tidak memuat 0 |
|---|---|---|
| accuracy | -0.034 [-0.054, -0.015] | ya |
| macro_f1 | -0.034 [-0.080, +0.010] | tidak |
| qwk | -0.035 [-0.056, -0.013] | ya |
| adjacent_accuracy | -0.002 [-0.005, +0.002] | tidak |
| recall_3 | +0.000 [-0.154, +0.154] | tidak |

## Perbandingan berpasangan A6 - A5 (seed 42)

| metrik | selisih [95% CI] | CI tidak memuat 0 |
|---|---|---|
| accuracy | +0.034 [+0.015, +0.054] | ya |
| macro_f1 | +0.034 [-0.010, +0.080] | tidak |
| qwk | +0.035 [+0.013, +0.056] | ya |
| adjacent_accuracy | +0.002 [-0.002, +0.005] | tidak |
| recall_3 | +0.000 [-0.154, +0.154] | tidak |

