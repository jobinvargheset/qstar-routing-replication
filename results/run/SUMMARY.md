# XQ-STAR rerun summary (2026-12-18 05:38)

Seeds finished: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

## Primary tests: QSTAR v2 protocol arm (Holm over 9; equivalence margins {'low_acc': 2.0, 'full_acc': 1.0} pp)

| id   | test                                                               | quantity   |   n |   mean_diff |   ci_lo |   ci_hi |      t |    p_t |   p_wilcoxon |     dz |   margin |   ci90_lo |   ci90_hi |   p_tost |   p_holm | significant_holm   |   p_tost_holm | reading                  |
|:-----|:-------------------------------------------------------------------|:-----------|----:|------------:|--------:|--------:|-------:|-------:|-------------:|-------:|---------:|----------:|----------:|---------:|---------:|:-------------------|--------------:|:-------------------------|
| P1   | low-confidence acc: KetGPT-160@100 vs QS-MLP8 fallback, tau=0.7    | low_acc    |  10 |      1.0913 | -0.8161 |  2.9988 | 1.2943 | 0.2278 |       0.375  | 0.4093 |        2 |   -0.4543 |    2.637  |   0.1546 |   0.6813 | False              |        0.6185 | inconclusive             |
| P2   | low-confidence acc: KetGPT-160@100 vs QS-MLP8 fallback, tau=0.8    | low_acc    |  10 |      1.3663 | -0.6113 |  3.3438 | 1.5629 | 0.1525 |       0.1602 | 0.4942 |        2 |   -0.2362 |    2.9688 |   0.2435 |   0.6813 | False              |        0.6823 | inconclusive             |
| P3   | low-confidence acc: KetGPT-160@100 vs QS-MLP8 fallback, tau=0.9    | low_acc    |  10 |      1.3759 | -0.4321 |  3.1838 | 1.7215 | 0.1193 |       0.084  | 0.5444 |        2 |   -0.0892 |    2.8409 |   0.2274 |   0.6813 | False              |        0.6823 | inconclusive             |
| P4   | full-system acc: KetGPT-160@100 vs QS-MLP8 fallback, tau=0.7       | full_acc   |  10 |      0.261  | -0.1611 |  0.6831 | 1.3989 | 0.1953 |       0.2754 | 0.4424 |        1 |   -0.081  |    0.603  |   0.0016 |   0.6813 | False              |        0.0099 | equivalent within margin |
| P5   | full-system acc: KetGPT-160@100 vs QS-MLP8 fallback, tau=0.8       | full_acc   |  10 |      0.486  | -0.1584 |  1.1304 | 1.706  | 0.1222 |       0.1602 | 0.5395 |        1 |   -0.0362 |    1.0082 |   0.0523 |   0.6813 | False              |        0.2617 | inconclusive             |
| P6   | full-system acc: KetGPT-160@100 vs QS-MLP8 fallback, tau=0.9       | full_acc   |  10 |      0.705  | -0.157  |  1.567  | 1.8502 | 0.0973 |       0.084  | 0.5851 |        1 |    0.0065 |    1.4035 |   0.2293 |   0.6813 | False              |        0.6823 | inconclusive             |
| P7   | low-confidence acc: KetGPT-valsel@100 vs QS-MLP8 fallback, tau=0.7 | low_acc    |  10 |      1.989  | -0.5511 |  4.5291 | 1.7714 | 0.1103 |       0.1934 | 0.5602 |      nan |  nan      |  nan      | nan      |   0.6813 | False              |      nan      | inconclusive             |
| P8   | low-confidence acc: KetGPT-valsel@100 vs QS-MLP8 fallback, tau=0.8 | low_acc    |  10 |      2.1235 | -0.1928 |  4.4397 | 2.0739 | 0.0679 |       0.1055 | 0.6558 |      nan |  nan      |  nan      | nan      |   0.5435 | False              |      nan      | inconclusive             |
| P9   | low-confidence acc: KetGPT-valsel@100 vs QS-MLP8 fallback, tau=0.9 | low_acc    |  10 |      1.9237 |  0.0108 |  3.8365 | 2.275  | 0.049  |       0.0488 | 0.7194 |      nan |  nan      |  nan      | nan      |   0.4407 | False              |      nan      | inconclusive             |

## QSTAR-protocol heads (test = 10,000 images; QSTAR v2 Table 1, 1,000 images, 5 seeds: QS-Linear 80.8, QS-MLP8 80.0, KetGPT-160 80.2, KetGPT-180 76.7)

| model      |   ('test_acc', 'mean') |   ('test_acc', 'std') |   ('test_acc_exact', 'mean') |   ('test_acc_exact', 'std') |   ('val_acc', 'mean') |   ('val_acc', 'std') |   ('best_epoch', 'mean') |   ('best_epoch', 'std') |
|:-----------|-----------------------:|----------------------:|-----------------------------:|----------------------------:|----------------------:|---------------------:|-------------------------:|------------------------:|
| KetGPT-160 |                  83.86 |                  0.7  |                        83.93 |                        0.74 |                 85.44 |                 1.51 |                      8.5 |                    1.43 |
| KetGPT-180 |                  82.46 |                  2.31 |                        82.62 |                        2.2  |                 83.75 |                 2.41 |                      9   |                    1.05 |
| QS-Linear  |                  84.45 |                  0.38 |                       nan    |                      nan    |                 85.37 |                 1.16 |                      9   |                    1.05 |
| QS-MLP8    |                  83.03 |                  1.03 |                       nan    |                      nan    |                 84.17 |                 1.32 |                      8   |                    2    |

## QSTAR-protocol routing (mean, SD over seeds)

|                                                |   ('routed_pct', 'mean') |   ('routed_pct', 'std') |   ('low_acc', 'mean') |   ('low_acc', 'std') |   ('full_acc', 'mean') |   ('full_acc', 'std') |
|:-----------------------------------------------|-------------------------:|------------------------:|----------------------:|---------------------:|-----------------------:|----------------------:|
| ('all10000', 'KetGPT-160-shottrain@100', 0.7)  |                    23.38 |                    2.14 |                 55.1  |                 2.46 |                  84.55 |                  0.38 |
| ('all10000', 'KetGPT-160-shottrain@100', 0.8)  |                    35.05 |                    4.15 |                 61.41 |                 3.66 |                  84.17 |                  0.54 |
| ('all10000', 'KetGPT-160-shottrain@100', 0.9)  |                    52.29 |                    5.22 |                 70.12 |                 3.23 |                  83.78 |                  0.79 |
| ('all10000', 'KetGPT-160@100', 0.7)            |                    23.38 |                    2.14 |                 54.75 |                 2.81 |                  84.46 |                  0.44 |
| ('all10000', 'KetGPT-160@100', 0.8)            |                    35.05 |                    4.15 |                 61.48 |                 3.28 |                  84.17 |                  0.57 |
| ('all10000', 'KetGPT-160@100', 0.9)            |                    52.29 |                    5.22 |                 70.45 |                 2.67 |                  83.92 |                  0.67 |
| ('all10000', 'KetGPT-160@exact', 0.7)          |                    23.38 |                    2.14 |                 54.81 |                 2.94 |                  84.48 |                  0.5  |
| ('all10000', 'KetGPT-160@exact', 0.8)          |                    35.05 |                    4.15 |                 61.6  |                 3.33 |                  84.21 |                  0.63 |
| ('all10000', 'KetGPT-160@exact', 0.9)          |                    52.29 |                    5.22 |                 70.59 |                 2.57 |                  83.99 |                  0.71 |
| ('all10000', 'KetGPT-180@100', 0.7)            |                    23.38 |                    2.14 |                 52.8  |                 4.39 |                  84.02 |                  0.8  |
| ('all10000', 'KetGPT-180@100', 0.8)            |                    35.05 |                    4.15 |                 58.9  |                 5.53 |                  83.32 |                  1.38 |
| ('all10000', 'KetGPT-180@100', 0.9)            |                    52.29 |                    5.22 |                 68.08 |                 4.25 |                  82.67 |                  2.14 |
| ('all10000', 'KetGPT-valsel@100', 0.7)         |                    23.38 |                    2.14 |                 55.64 |                 2.45 |                  84.67 |                  0.27 |
| ('all10000', 'KetGPT-valsel@100', 0.8)         |                    35.05 |                    4.15 |                 62.23 |                 3.17 |                  84.44 |                  0.37 |
| ('all10000', 'KetGPT-valsel@100', 0.9)         |                    52.29 |                    5.22 |                 71    |                 2.71 |                  84.22 |                  0.43 |
| ('all10000', 'QS-MLP8', 0.7)                   |                    23.38 |                    2.14 |                 53.65 |                 2.93 |                  84.2  |                  0.57 |
| ('all10000', 'QS-MLP8', 0.8)                   |                    35.05 |                    4.15 |                 60.11 |                 3.36 |                  83.68 |                  0.81 |
| ('all10000', 'QS-MLP8', 0.9)                   |                    52.29 |                    5.22 |                 69.08 |                 3.27 |                  83.22 |                  1.03 |
| ('first1000', 'KetGPT-160-shottrain@100', 0.7) |                    23.27 |                    2.37 |                 56.13 |                 3.05 |                  85.66 |                  0.63 |
| ('first1000', 'KetGPT-160-shottrain@100', 0.8) |                    35.48 |                    4.09 |                 63.52 |                 4.43 |                  85.25 |                  0.81 |
| ('first1000', 'KetGPT-160-shottrain@100', 0.9) |                    53.29 |                    5.38 |                 72.75 |                 3.52 |                  84.87 |                  1.14 |
| ('first1000', 'KetGPT-160@100', 0.7)           |                    23.27 |                    2.37 |                 55.48 |                 3.71 |                  85.47 |                  0.77 |
| ('first1000', 'KetGPT-160@100', 0.8)           |                    35.48 |                    4.09 |                 63.39 |                 3.67 |                  85.12 |                  1.09 |
| ('first1000', 'KetGPT-160@100', 0.9)           |                    53.29 |                    5.38 |                 72.84 |                 2.96 |                  84.86 |                  1.11 |
| ('first1000', 'KetGPT-160@exact', 0.7)         |                    23.27 |                    2.37 |                 56.23 |                 3.66 |                  85.64 |                  0.8  |
| ('first1000', 'KetGPT-160@exact', 0.8)         |                    35.48 |                    4.09 |                 63.93 |                 3.39 |                  85.31 |                  1.04 |
| ('first1000', 'KetGPT-160@exact', 0.9)         |                    53.29 |                    5.38 |                 73.3  |                 2.61 |                  85.09 |                  1.12 |
| ('first1000', 'KetGPT-180@100', 0.7)           |                    23.27 |                    2.37 |                 53.98 |                 3.69 |                  85.13 |                  0.87 |
| ('first1000', 'KetGPT-180@100', 0.8)           |                    35.48 |                    4.09 |                 61.05 |                 5.79 |                  84.34 |                  1.63 |
| ('first1000', 'KetGPT-180@100', 0.9)           |                    53.29 |                    5.38 |                 70.65 |                 4.37 |                  83.68 |                  2.44 |
| ('first1000', 'KetGPT-valsel@100', 0.7)        |                    23.27 |                    2.37 |                 56.09 |                 3.3  |                  85.6  |                  0.76 |
| ('first1000', 'KetGPT-valsel@100', 0.8)        |                    35.48 |                    4.09 |                 64.12 |                 3.07 |                  85.36 |                  0.99 |
| ('first1000', 'KetGPT-valsel@100', 0.9)        |                    53.29 |                    5.38 |                 73.34 |                 2.51 |                  85.12 |                  0.92 |
| ('first1000', 'QS-MLP8', 0.7)                  |                    23.27 |                    2.37 |                 55.88 |                 3.44 |                  85.55 |                  0.62 |
| ('first1000', 'QS-MLP8', 0.8)                  |                    35.48 |                    4.09 |                 62.91 |                 3.27 |                  84.92 |                  1.05 |
| ('first1000', 'QS-MLP8', 0.9)                  |                    53.29 |                    5.38 |                 71.97 |                 2.89 |                  84.38 |                  1.19 |

## KetGPT pool: validation-selected circuit per seed

|   seed |   ket_id |   val_acc |   test_acc |
|-------:|---------:|----------:|-----------:|
|      0 |      160 |   83.7333 |      84.08 |
|      1 |      160 |   86      |      83.98 |
|      2 |      160 |   88      |      84.44 |
|      3 |      160 |   84.6667 |      83.97 |
|      4 |      180 |   83.8667 |      83.22 |
|      5 |      160 |   86.1333 |      83.65 |
|      6 |      160 |   86      |      84.56 |
|      7 |      160 |   87.0667 |      84.2  |
|      8 |      160 |   84.4    |      84.41 |
|      9 |      180 |   86.8    |      85    |

Selection bias (test-selected minus validation-selected test accuracy): mean 0.00 pp

## Original-notebook arm (secondary; Holm over 11)

| test                                                                     |   n |   mean_diff |    ci_lo |    ci_hi |      t |    p_t |   p_wilcoxon |       dz |     sd_a |     sd_b |   sd_ratio |   p_holm | significant_holm   |
|:-------------------------------------------------------------------------|----:|------------:|---------:|---------:|-------:|-------:|-------------:|---------:|---------:|---------:|-----------:|---------:|:-------------------|
| low-confidence acc: AutoQ-main vs MLP-matched fallback, raw, tau=0.7     |  10 |      0.0632 |  -4.1502 |   4.2766 | 0.034  | 0.9737 |       1      |   0.0107 | nan      | nan      |   nan      |   1      | False              |
| low-confidence acc: AutoQ-main vs MLP-matched fallback, raw, tau=0.8     |  10 |      0.358  |  -4.2118 |   4.9277 | 0.1772 | 0.8633 |       1      |   0.056  | nan      | nan      |   nan      |   1      | False              |
| low-confidence acc: AutoQ-main vs MLP-matched fallback, raw, tau=0.9     |  10 |      0.7014 |  -3.7966 |   5.1994 | 0.3528 | 0.7324 |       0.9219 |   0.1116 | nan      | nan      |   nan      |   1      | False              |
| full-system acc: AutoQ-main vs MLP-matched fallback, raw, tau=0.7        |  10 |      0.038  |  -1.3112 |   1.3872 | 0.0637 | 0.9506 |       1      |   0.0201 | nan      | nan      |   nan      |   1      | False              |
| full-system acc: AutoQ-main vs MLP-matched fallback, raw, tau=0.8        |  10 |      0.108  |  -1.7745 |   1.9905 | 0.1298 | 0.8996 |       0.9219 |   0.041  | nan      | nan      |   nan      |   1      | False              |
| full-system acc: AutoQ-main vs MLP-matched fallback, raw, tau=0.9        |  10 |      0.302  |  -2.0966 |   2.7006 | 0.2848 | 0.7822 |       0.9219 |   0.0901 | nan      | nan      |   nan      |   1      | False              |
| full-system acc: calibrated vs raw routing, AutoQ-main fallback, tau=0.7 |  10 |      0.12   |  -0.0644 |   0.3044 | 1.4721 | 0.1751 |       0.2324 |   0.4655 | nan      | nan      |   nan      |   1      | False              |
| full-system acc: calibrated vs raw routing, AutoQ-main fallback, tau=0.8 |  10 |      0.16   |  -0.0029 |   0.3229 | 2.2221 | 0.0534 |       0.1055 |   0.7027 | nan      | nan      |   nan      |   0.5338 | False              |
| full-system acc: calibrated vs raw routing, AutoQ-main fallback, tau=0.9 |  10 |      0.178  |   0.0258 |   0.3302 | 2.6464 | 0.0266 |       0.0195 |   0.8369 | nan      | nan      |   nan      |   0.293  | False              |
| seed SD of test acc: fixed AutoQ-main vs Linear (Brown-Forsythe)         |  10 |      6.3389 | nan      | nan      | 1.7964 | 0.1968 |     nan      | nan      |  10.7833 |   4.4444 |     2.4263 |   1      | False              |
| seed SD of test acc: fixed AutoQ-compact vs Linear (Brown-Forsythe)      |  10 |      2.6266 | nan      | nan      | 1.6912 | 0.2099 |     nan      | nan      |   7.0711 |   4.4444 |     1.591  |   1      | False              |

## Test accuracy by model (over seeds)

| model           |   mean |   std |   min |   max |   count |
|:----------------|-------:|------:|------:|------:|--------:|
| MLP-16          |  82.44 |  0.89 | 80.92 | 83.76 |      10 |
| Linear          |  81.01 |  4.44 | 68.81 | 84.68 |      10 |
| MLP-matched     |  78.53 |  3.87 | 71.07 | 84.05 |      10 |
| AutoQ-compact-0 |  77.53 |  6.28 | 60.09 | 81.21 |      10 |
| AutoQ-compact-7 |  76.08 |  5.63 | 62.95 | 81.18 |      10 |
| AutoQ-compact-3 |  75.32 |  5.34 | 63.5  | 81.19 |      10 |
| AutoQ-compact-2 |  74.56 |  9.66 | 48.49 | 80.29 |      10 |
| AutoQ-compact-5 |  73.57 | 12    | 46.63 | 82.85 |      10 |
| AutoQ-main-0    |  73.3  |  7.17 | 59.76 | 80.59 |      10 |
| AutoQ-main-6    |  72.74 |  6.93 | 60.06 | 81.61 |      10 |
| AutoQ-compact-4 |  72.7  |  4.34 | 63.82 | 78.9  |      10 |
| AutoQ-main-7    |  71.64 |  7.79 | 60.1  | 81.7  |      10 |
| AutoQ-main-2    |  71.18 |  7.74 | 55.1  | 78.05 |      10 |
| AutoQ-compact-6 |  70.78 |  7.39 | 60.49 | 83.29 |      10 |
| AutoQ-compact-1 |  70.32 | 12.43 | 40.66 | 80.72 |      10 |
| AutoQ-main-1    |  69.57 | 11.95 | 43.89 | 80.26 |      10 |
| AutoQ-main-4    |  69.05 | 11.28 | 42.09 | 78.59 |      10 |
| AutoQ-main-5    |  66.42 | 15.49 | 31.97 | 81.05 |      10 |
| AutoQ-main-3    |  63.09 | 11.65 | 39.88 | 78.75 |      10 |
| QTL-q8-L2       |  52.36 | 13.37 | 30.35 | 70.62 |      10 |
| QTL-q6-L4       |  50.88 |  7.4  | 41.65 | 63.34 |      10 |
| QTL-q6-L2       |  48.8  | 11.92 | 32.28 | 67.57 |      10 |
| QTL-q8-L4       |  46.38 |  9.9  | 32.51 | 64.5  |      10 |
| QTL-q4-L4       |  41.36 | 12.07 | 22.85 | 56.96 |      10 |
| QTL-q8-L1       |  41.29 |  9.36 | 22.76 | 56.27 |      10 |
| QTL-q4-L2       |  40.42 |  9.91 | 21.97 | 55.29 |      10 |
| QTL-q6-L1       |  36.34 |  8.13 | 22.24 | 48.74 |      10 |
| QTL-q4-L1       |  34.73 | 11.75 | 19.03 | 53.17 |      10 |

## Fixed-topology heads

| model                    |   mean |   std |   min |   max |   count |
|:-------------------------|-------:|------:|------:|------:|--------:|
| Fixed-AutoQ-compact-ep10 |  79.16 |  5.19 | 68.02 | 83.75 |      10 |
| Fixed-AutoQ-compact-ep5  |  73.89 |  7.07 | 60.02 | 80.48 |      10 |
| Fixed-AutoQ-main-ep10    |  78.09 |  6.64 | 66.28 | 83.1  |      10 |
| Fixed-AutoQ-main-ep5     |  74.06 | 10.78 | 45.17 | 82.01 |      10 |

## Selection bias (test-selected minus val-selected test accuracy, pp)

| model             |   mean |   std |   max |
|:------------------|-------:|------:|------:|
| selection-compact |   0.18 |  0.3  |  0.81 |
| selection-main    |   0.12 |  0.38 |  1.19 |

## Routing (mean, SD over seeds)

|                                              |   ('routed_pct', 'mean') |   ('routed_pct', 'std') |   ('low_acc', 'mean') |   ('low_acc', 'std') |   ('full_acc', 'mean') |   ('full_acc', 'std') |
|:---------------------------------------------|-------------------------:|------------------------:|----------------------:|---------------------:|-----------------------:|----------------------:|
| ('entropy-matched', 'AutoQ-compact', 0.7)    |                    30.54 |                    8.9  |                 56.81 |                 7.26 |                  82.21 |                  0.58 |
| ('entropy-matched', 'AutoQ-compact', 0.8)    |                    41.07 |                    8.06 |                 61.43 |                 6.44 |                  82.11 |                  0.72 |
| ('entropy-matched', 'AutoQ-compact', 0.9)    |                    54.62 |                    7.33 |                 67.4  |                 5.15 |                  81.65 |                  1.01 |
| ('entropy-matched', 'AutoQ-main', 0.7)       |                    30.54 |                    8.9  |                 52.56 |                 6.58 |                  80.75 |                  1.81 |
| ('entropy-matched', 'AutoQ-main', 0.8)       |                    41.07 |                    8.06 |                 57.4  |                 5.99 |                  80.32 |                  1.9  |
| ('entropy-matched', 'AutoQ-main', 0.9)       |                    54.62 |                    7.33 |                 63.94 |                 4.84 |                  79.65 |                  2.08 |
| ('entropy-matched', 'MLP-matched', 0.7)      |                    30.54 |                    8.9  |                 52.48 |                 8.08 |                  80.71 |                  2.4  |
| ('entropy-matched', 'MLP-matched', 0.8)      |                    41.07 |                    8.06 |                 56.93 |                 8.14 |                  80.17 |                  2.65 |
| ('entropy-matched', 'MLP-matched', 0.9)      |                    54.62 |                    7.33 |                 63.18 |                 7.43 |                  79.32 |                  3.15 |
| ('softmax-calibrated', 'AutoQ-compact', 0.7) |                    27.84 |                    6.6  |                 55.8  |                 6.82 |                  82.6  |                  0.57 |
| ('softmax-calibrated', 'AutoQ-compact', 0.8) |                    38.04 |                    6.27 |                 60.16 |                 6.25 |                  82.21 |                  0.67 |
| ('softmax-calibrated', 'AutoQ-compact', 0.9) |                    51.03 |                    5.62 |                 65.86 |                 5.14 |                  81.7  |                  0.96 |
| ('softmax-calibrated', 'AutoQ-main', 0.7)    |                    27.84 |                    6.6  |                 51.28 |                 5.93 |                  81.21 |                  1.74 |
| ('softmax-calibrated', 'AutoQ-main', 0.8)    |                    38.04 |                    6.27 |                 55.96 |                 5.91 |                  80.51 |                  1.77 |
| ('softmax-calibrated', 'AutoQ-main', 0.9)    |                    51.03 |                    5.62 |                 62.32 |                 5.09 |                  79.82 |                  1.97 |
| ('softmax-calibrated', 'MLP-matched', 0.7)   |                    27.84 |                    6.6  |                 51.35 |                 8.01 |                  81.27 |                  2.14 |
| ('softmax-calibrated', 'MLP-matched', 0.8)   |                    38.04 |                    6.27 |                 55.89 |                 8.03 |                  80.55 |                  2.31 |
| ('softmax-calibrated', 'MLP-matched', 0.9)   |                    51.03 |                    5.62 |                 61.75 |                 7.94 |                  79.67 |                  2.76 |
| ('softmax-raw', 'AutoQ-compact', 0.7)        |                    30.54 |                    8.9  |                 56.71 |                 7.08 |                  82.57 |                  0.54 |
| ('softmax-raw', 'AutoQ-compact', 0.8)        |                    41.07 |                    8.06 |                 61.37 |                 6.47 |                  82.14 |                  0.71 |
| ('softmax-raw', 'AutoQ-compact', 0.9)        |                    54.62 |                    7.33 |                 67.34 |                 5.21 |                  81.64 |                  1.02 |
| ('softmax-raw', 'AutoQ-main', 0.7)           |                    30.54 |                    8.9  |                 52.35 |                 6.36 |                  81.09 |                  1.7  |
| ('softmax-raw', 'AutoQ-main', 0.8)           |                    41.07 |                    8.06 |                 57.29 |                 6.07 |                  80.34 |                  1.85 |
| ('softmax-raw', 'AutoQ-main', 0.9)           |                    54.62 |                    7.33 |                 63.9  |                 4.88 |                  79.64 |                  2.08 |
| ('softmax-raw', 'MLP-matched', 0.7)          |                    30.54 |                    8.9  |                 52.28 |                 7.99 |                  81.05 |                  2.39 |
| ('softmax-raw', 'MLP-matched', 0.8)          |                    41.07 |                    8.06 |                 56.94 |                 8.16 |                  80.24 |                  2.66 |
| ('softmax-raw', 'MLP-matched', 0.9)          |                    54.62 |                    7.33 |                 63.2  |                 7.47 |                  79.34 |                  3.15 |

## Calibration

|   seed |      T |   ece_raw |   ece_cal |   brier_raw |   brier_cal |   nll_raw |   nll_cal |
|-------:|-------:|----------:|----------:|------------:|------------:|----------:|----------:|
|      0 | 1.0296 |    0.0099 |    0.0147 |      0.0243 |      0.0243 |    0.4831 |    0.4836 |
|      1 | 1.0156 |    0.0104 |    0.0103 |      0.024  |      0.0241 |    0.4797 |    0.4798 |
|      2 | 0.8825 |    0.0118 |    0.0141 |      0.0217 |      0.0218 |    0.4231 |    0.4245 |
|      3 | 1.0048 |    0.0115 |    0.0126 |      0.0237 |      0.0237 |    0.4693 |    0.4693 |
|      4 | 0.9242 |    0.0191 |    0.0101 |      0.0271 |      0.027  |    0.547  |    0.5465 |
|      5 | 0.9187 |    0.0196 |    0.0114 |      0.0255 |      0.0254 |    0.5018 |    0.5009 |
|      6 | 0.9297 |    0.0401 |    0.026  |      0.028  |      0.0279 |    0.5594 |    0.5556 |
|      7 | 0.6482 |    0.0694 |    0.0308 |      0.0393 |      0.038  |    0.8358 |    0.7866 |
|      8 | 0.9121 |    0.0254 |    0.0155 |      0.0257 |      0.0255 |    0.5143 |    0.5128 |
|      9 | 0.8873 |    0.0152 |    0.0105 |      0.0252 |      0.0252 |    0.4966 |    0.4971 |

## McNemar per seed (shared test set)

|                                                                           |   n_seeds |   n_sig |    median_p |
|:--------------------------------------------------------------------------|----------:|--------:|------------:|
| ('AutoQ-compact-sel', 'Linear')                                           |        10 |      10 | 2.52707e-09 |
| ('AutoQ-main-sel', 'Linear')                                              |        10 |       9 | 1.85498e-15 |
| ('AutoQ-main-sel', 'MLP-16')                                              |        10 |      10 | 4.15464e-13 |
| ('qs|KetGPT-160@100', 'qs|QS-Linear')                                     |        10 |       3 | 0.249525    |
| ('qs|KetGPT-160@100', 'qs|QS-MLP8')                                       |        10 |       5 | 0.0375608   |
| ('qs|KetGPT-160@100|0.7', 'qs|QS-MLP8|0.7')                               |        10 |       4 | 0.10688     |
| ('qs|KetGPT-160@100|0.9', 'qs|QS-MLP8|0.9')                               |        10 |       5 | 0.120962    |
| ('route|softmax-raw|AutoQ-main|0.7', 'route|softmax-raw|MLP-matched|0.7') |        10 |       8 | 4.43513e-06 |
