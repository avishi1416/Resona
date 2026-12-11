# Results

From the Kaggle run (Tesla T4, 6.0 h). All numbers are UAR in % (unweighted average recall). Model selection and the filter threshold used the validation actors only; the CREMA-D test actors and RAVDESS were used only for the final numbers.

**Data recovery note.** The Kaggle session ended before `runs.csv` and the per-emotion data were saved. The 72 grid runs below were recovered from the notebook log by `resona/final_results.py` (UAR to 3 decimals). Per-emotion recall and confusion matrices of the grid runs were lost, so Table 3 (per-emotion recall change) and the RAVDESS same-energy confusion counts could not be produced. Table 1 comes from `results/baseline.csv` (a re-run of the baseline in a second session, identical to the logged run except the MLP, which differs by about 0.5 points).

## Table 1 - Baseline (100% data, seed 0)

| model | condition | val_uar | test_uar | rav_uar | epochs |
|---|---|---|---|---|---|
| mlp | aug | 43.2 | 42.3 | 30.8 | 32 |
| cnn | none | 52.5 | 56.0 | 35.6 | 16 |
| cnn | aug | 55.2 | 57.5 | 31.8 | 29 |
| crnn_lstm | aug | 63.9 | 66.1 | 29.0 | 34 |
| crnn_gru | aug | 65.7 | 67.6 | 33.2 | 35 |
| transformer | aug | 57.9 | 60.9 | 36.7 | 36 |

Top-2 models by validation UAR (used in Table 2): **crnn_gru**, **crnn_lstm**.

## Confidence filter

Threshold chosen on validation: **0.8** (CNN, 25% data, 15 epochs).

| threshold | kept at 25% | validation UAR |
|---|---|---|
| 0.6 | 41/656 | 48.2 |
| 0.7 | 13/656 | 48.3 |
| 0.8 | 2/656 | 48.9 |

GAN samples kept at that threshold, and accuracy of a real-vs-synthetic classifier (50% = indistinguishable, 100% = trivially spotted):

| fraction | kept | share kept | real-vs-fake accuracy |
|---|---|---|---|
| f25 | 2/656 | 0.3% | 100.0% |
| f50 | 112/1311 | 8.5% | 100.0% |
| f100 | 273/2622 | 10.4% | 100.0% |

## Table 2 - UAR mean ± std over 3 seeds

| model | fraction | condition | seeds | CREMA-D test UAR | RAVDESS UAR |
|---|---|---|---|---|---|
| crnn_gru | 0.25 | none | 3 | 57.0 ± 1.4 | 28.8 ± 2.3 |
| crnn_gru | 0.25 | aug | 3 | 60.0 ± 1.2 | 31.7 ± 1.9 |
| crnn_gru | 0.25 | aug+gan_all | 3 | 58.9 ± 1.4 | 31.8 ± 3.2 |
| crnn_gru | 0.25 | aug+gan_filtered | 3 | 57.0 ± 2.6 | 32.5 ± 1.5 |
| crnn_gru | 0.5 | none | 3 | 59.0 ± 1.7 | 28.5 ± 2.1 |
| crnn_gru | 0.5 | aug | 3 | 59.1 ± 3.7 | 33.2 ± 2.8 |
| crnn_gru | 0.5 | aug+gan_all | 3 | 61.1 ± 1.1 | 28.9 ± 1.0 |
| crnn_gru | 0.5 | aug+gan_filtered | 3 | 63.4 ± 0.3 | 29.5 ± 0.9 |
| crnn_gru | 1.0 | none | 3 | 65.3 ± 1.8 | 31.5 ± 0.8 |
| crnn_gru | 1.0 | aug | 3 | 67.0 ± 0.6 | 34.1 ± 1.9 |
| crnn_gru | 1.0 | aug+gan_all | 3 | 66.4 ± 1.7 | 28.3 ± 2.4 |
| crnn_gru | 1.0 | aug+gan_filtered | 3 | 67.8 ± 2.1 | 31.3 ± 2.1 |
| crnn_lstm | 0.25 | none | 3 | 54.7 ± 1.7 | 28.6 ± 2.1 |
| crnn_lstm | 0.25 | aug | 3 | 58.6 ± 0.9 | 33.0 ± 1.0 |
| crnn_lstm | 0.25 | aug+gan_all | 3 | 57.0 ± 0.3 | 27.6 ± 3.3 |
| crnn_lstm | 0.25 | aug+gan_filtered | 3 | 56.6 ± 0.3 | 33.3 ± 0.5 |
| crnn_lstm | 0.5 | none | 3 | 58.1 ± 1.2 | 29.7 ± 2.6 |
| crnn_lstm | 0.5 | aug | 3 | 60.1 ± 1.1 | 30.1 ± 4.3 |
| crnn_lstm | 0.5 | aug+gan_all | 3 | 59.9 ± 1.6 | 26.0 ± 2.8 |
| crnn_lstm | 0.5 | aug+gan_filtered | 3 | 59.2 ± 1.1 | 24.9 ± 3.6 |
| crnn_lstm | 1.0 | none | 3 | 63.7 ± 1.1 | 27.4 ± 1.9 |
| crnn_lstm | 1.0 | aug | 3 | 63.3 ± 1.9 | 30.0 ± 2.6 |
| crnn_lstm | 1.0 | aug+gan_all | 3 | 65.7 ± 1.1 | 23.3 ± 1.7 |
| crnn_lstm | 1.0 | aug+gan_filtered | 3 | 66.5 ± 2.7 | 28.0 ± 5.0 |

Average over both models, all fractions and seeds:

| condition | CREMA-D test | RAVDESS |
|---|---|---|
| none | 59.6 | 29.1 |
| aug | 61.3 | 32.0 |
| aug+gan_all | 61.5 | 27.7 |
| aug+gan_filtered | 61.8 | 29.9 |

## Hypothesis: filtered GAN beats unfiltered GAN by >= 1 UAR point, most clearly at 25%

| model | fraction | set | filtered − all (points) | >= +1 point? |
|---|---|---|---|---|
| crnn_gru | 25% | CREMA-D test | -1.9 | no |
| crnn_gru | 25% | RAVDESS | +0.7 | no |
| crnn_gru | 50% | CREMA-D test | +2.3 | yes |
| crnn_gru | 50% | RAVDESS | +0.6 | no |
| crnn_gru | 100% | CREMA-D test | +1.4 | yes |
| crnn_gru | 100% | RAVDESS | +3.0 | yes |
| crnn_lstm | 25% | CREMA-D test | -0.4 | no |
| crnn_lstm | 25% | RAVDESS | +5.7 | yes |
| crnn_lstm | 50% | CREMA-D test | -0.7 | no |
| crnn_lstm | 50% | RAVDESS | -1.1 | no |
| crnn_lstm | 100% | CREMA-D test | +0.9 | no |
| crnn_lstm | 100% | RAVDESS | +4.7 | yes |

## Findings

- **Standard augmentation helps.** Averaged over both models, fractions and seeds it adds about 1.7 UAR points on CREMA-D test and 2.9 on RAVDESS compared with no augmentation.
- **The hypothesis is not supported at 25% data.** The threshold chosen on validation (0.8) kept only 2 of 656 GAN samples at 25%, so `aug+gan_filtered` there is effectively `aug` alone. The validation UARs of the three thresholds (48.2 / 48.3 / 48.9) are within noise of each other.
- **It is partly supported with more data.** For CRNN-GRU, filtered beats unfiltered GAN data on CREMA-D test by +2.3 points at 50% and +1.4 at 100%, and CRNN-GRU with filtered GAN data at 100% is the best configuration overall (67.8 ± 2.1). For CRNN-LSTM the CREMA-D differences are below 1 point. Most differences are about the size of the seed standard deviation, so they are suggestive, not conclusive.
- **Filtering mainly protects cross-corpus performance.** Unfiltered GAN data lowers RAVDESS UAR (27.7 vs 32.0 for aug on average). Filtering removes most of that harm (29.9).
- **GAN quality is the bottleneck.** A real-vs-synthetic classifier was 100% accurate at every fraction, and the filter kept only 0.3-10% of samples. Better generators (e.g. diffusion models) are the obvious next step.
- **Cross-corpus drop.** UAR falls from about 60% on unseen CREMA-D actors to about 30% on RAVDESS (chance = 16.7%), showing strong domain shift between the two corpora. The baseline confusion matrix shows why: on RAVDESS the model predicts almost everything as happy or neutral (98% of neutral, but 79% of sad clips go to neutral and 61% of disgust too).

## Figures

### Baseline training curves

![Baseline training curves](results/figures/training_curves.png)

### Table 2 bar chart

![Table 2 bar chart](results/figures/table2_bars.png)

### Confusion matrices (crnn_gru baseline run)

![Confusion matrices (crnn_gru baseline run)](results/figures/confusion_best.png)
