# Experiments

This is a temporary placeholder until we implement the Weights and Biases experiment tracking that the professor has suggested in his book. The XGBoost sweep's per-target, per-seed
validation rows are in [reports/1.0_gene_sweep_results.csv](../reports/1.0_gene_sweep_results.csv).

## Baseline summary

Metric: ROC-AUC on the GSE96058 validation split. Values are mean ± sample
standard deviation over seeds 42, 43, and 44. `n` is the number of validation
examples with a label for that target.

| Model / input | ER (n=615) | PgR (n=587) | HER2 (n=631) | Ki67 (n=310) | Grade (n=642) |
|---|---:|---:|---:|---:|---:|
| XGBoost, all 16,056 retained genes | 0.9667 ± 0.0012 | 0.9283 ± 0.0021 | 0.9377 ± 0.0031 | 0.8303 ± 0.0038 | 0.8603 ± 0.0023 |
| XGBoost, Wilcoxon top 1,000 genes | 0.9653 ± 0.0015 | 0.9290 ± 0.0020 | 0.9420 ± 0.0026 | 0.8333 ± 0.0067 | 0.8550 ± 0.0036 |

The single-task MLP validation runs also have three seeds. These are the best
grid settings by mean validation ROC-AUC; per-seed rows and all tried settings
are retained in the linked CSVs.

| Target | Input and selected settings | Seeds 42 / 43 / 44 ROC-AUC | Mean ± SD |
|---|---|---|---:|
| ER | Wilcoxon top 1,000; lr 0.001, k_reg 0.001, grad clip 0.1 (shared template, 2026-12-15) | 0.9699 / 0.9779 / 0.9783 | 0.9754 ± 0.0048 |
| PgR | Wilcoxon top 1,000; lr 0.001, k_reg 0.001, grad clip 0.1 | 0.9035 / 0.8989 / 0.9071 | 0.9032 ± 0.0041 |
| HER2 | Wilcoxon top 1,000; lr 0.001, k_reg 0.001, grad clip 0.01 | 0.9420 / 0.9347 / 0.9393 | 0.9387 ± 0.0037 |
| Ki67 | Wilcoxon top 1,000; lr 0.001, k_reg 0.001, grad clip 0.1 | 0.8267 / 0.8365 / 0.8388 | 0.8340 ± 0.0064 |
| Grade | Kruskal-Wallis top 1,000; lr 0.001, k_reg 0.00001, grad clip 0.1 | 0.8501 / 0.8436 / 0.8449 | 0.8462 ± 0.0034 |

The MLP results are selected on validation and are not test metrics. See
[docs/checkpoint.md](../docs/checkpoint.md) for the comparison table.
the ER, PgR, HER2, Ki67 and Grade models use the 1,000/500/100/50/10 funnel with
0.1 dropout and He initialization. The complete validation grids are retained
in the linked CSVs. 

## XGBoost baseline run log

The baseline notebook uses one multi-output-tree booster for the five targets,
with a masked custom loss for missing labels. Shared settings: learning rate
0.05, max depth 4, subsample 0.8, column subsample 0.3, up to 1,000 rounds,
50-round early stopping on validation log loss. The rows below are all-gene
runs; the validation metric CSV contains the results for every sweep input.




| Date | Model / input | Seed | Validation ROC-AUC: ER, PgR, HER2, Ki67, Grade | Notes |
| --- | --- | --- | ---: | --- |
| 2026-11-16 | XGBoost multi-output tree; all 16,056 genes | 42 | 0.968, 0.929, 0.935, 0.832, 0.863 | 615, 587, 631, 310, 642 labeled validation examples respectively |
| 2026-11-16 | XGBoost multi-output tree; all 16,056 genes | 43 | 0.966, 0.930, 0.937, 0.826, 0.859 | Same validation split |
| 2026-11-16 | XGBoost multi-output tree; all 16,056 genes | 44 | 0.966, 0.926, 0.941, 0.833, 0.859 | Same validation split |
| 2026-11-16 | XGBoost multi-output tree; Wilcoxon top 1,000 genes | 42 | 0.965, 0.929, 0.939, 0.829, 0.856 | Same validation split |
| 2026-11-16 | XGBoost multi-output tree; Wilcoxon top 1,000 genes | 43 | 0.967, 0.927, 0.943, 0.830, 0.851 | Same validation split |
| 2026-11-16 | XGBoost multi-output tree; Wilcoxon top 1,000 genes | 44 | 0.964, 0.931, 0.944, 0.841, 0.858 | Same validation split |




## Single-task MLP baseline run log


| Date | Model and selected settings | Seed | ROC-AUC |
|---|---|---:|---:|
| 2026-11-24 | ER MLP, older 512→128 design (batch norm, AdamW, `pos_weight`; superseded 2026-12-15), Wilcoxon 1,000; lr 0.001, weight decay 0.0001, batch 64, clip 5.0 | 42 | 0.9816 |
| 2026-11-24 | Same ER setting (superseded) | 43 | 0.9823 |
| 2026-11-24 | Same ER setting (superseded) | 44 | 0.9822 |
| 2026-12-15 | ER MLP, shared MD-AD template, Wilcoxon 1,000; lr 0.001, k_reg 0.001, grad clip 0.1 | 42 | 0.9699 |
| 2026-12-15 | Same ER setting | 43 | 0.9779 |
| 2026-12-15 | Same ER setting | 44 | 0.9783 |
| 2026-11-24 | PgR MLP, Wilcoxon 1,000; lr 0.001, k_reg 0.001, grad clip 0.1 | 42 | 0.9035 |
| 2026-11-24 | Same PgR setting | 43 | 0.8989 |
| 2026-11-24 | Same PgR setting | 44 | 0.9071 |
| 2026-11-24 | HER2 MLP, Wilcoxon 1,000; lr 0.001, k_reg 0.001, grad clip 0.01 | 42 | 0.9420 |
| 2026-11-24 | Same HER2 setting | 43 | 0.9347 |
| 2026-11-24 | Same HER2 setting | 44 | 0.9393 |
| 2026-11-24 | Ki67 MLP, Wilcoxon 1,000; lr 0.001, k_reg 0.001, grad clip 0.1 | 42 | 0.8267 |
| 2026-11-24 | Same Ki67 setting | 43 | 0.8365 |
| 2026-11-24 | Same Ki67 setting | 44 | 0.8388 |
| 2026-11-24 | Grade MLP, Kruskal-Wallis 1,000; lr 0.001, k_reg 0.00001, grad clip 0.1 | 42 | 0.8501 |
| 2026-11-24 | Same grade setting | 43 | 0.8436 |
| 2026-11-24 | Same grade setting | 44 | 0.8449 |





## Embedding experiments (notebooks 3.0 and 3.1)

ROC-AUC on GSE81538 (n=405). The autoencoder row is the saved `ae64` model (seed
42); the supervised row is the fine-tuned model retrained with seed 42.

| Model / input | ER | PgR | HER2 | Ki67 | Grade | Mean |
|---|---:|---:|---:|---:|---:|---:|
| PCA-64 + logistic regression | 0.978 | 0.946 | 0.946 | 0.910 | 0.896 | 0.935 |
| Denoising autoencoder + logistic regression | 0.981 | 0.948 | 0.941 | 0.903 | 0.898 | 0.934 |
| Supervised autoencoder, fine-tuned | 0.978 | 0.952 | 0.947 | 0.894 | 0.905 | 0.935 |


### Embedding run log

| Date | Model and settings | Seed | Validation ROC-AUC: ER, PgR, HER2, Ki67, Grade | Notes |
|---|---|---:|---:|---|
| 2026-11-30 | Denoising AE + logistic regression; 5,000 genes, hidden 256, z 64, mask 0.2, wd 0.01, dropout 0 | 42 | 0.971, 0.923, 0.924, 0.815, 0.843 | Best epoch 87; val R² 0.572; saved as `ae64` |
| 2026-11-30 | Same AE setting | 43 | 0.969, 0.921, 0.902, 0.815, 0.843 | Best epoch 90; val R² 0.571 |
| 2026-11-30 | Same AE setting | 44 | 0.975, 0.918, 0.903, 0.824, 0.851 | Best epoch 135; val R² 0.572 |
| 2026-12-01 | Supervised AE; init `ae64`, lr 0.0001, rec weight 0.1, stop on val AUC | 42 | 0.970, 0.909, 0.917, 0.828, 0.851 | Best epoch 42 |
| 2026-12-01 | Same supervised setting | 43 | 0.973, 0.912, 0.916, 0.830, 0.848 | Best epoch 50 |
| 2026-12-01 | Same supervised setting | 44 | 0.973, 0.916, 0.920, 0.833, 0.845 | Best epoch 38 |
## Tabpfn Run log

| Date | Run by | Model / input | Seed | Validation ROC-AUC: ER, PgR, HER2, Ki67, Grade | Device, time | Notes |
|---|---|---|---:|---:|---|---|
| 2026-12-07 | Brandon | wide-v2-5k; Wilcoxon top 1,000 | 42 | 0.9734, 0.9332, 0.9511, 0.8372, 0.8563 | MacBook Air, CPU; ~6.5 min per fit (Ki67 ~2.5 min) | Earlier script version: ROC-AUC only; saved as `reports/3.0_tabpfn_wide-v2-5k_wilcoxon1000_val.csv` |
| 2026-12-07 | Brandon | Same | 43 | 0.9734, 0.9332, 0.9512, 0.8377, 0.8424 | Same | Same file |
| 2026-12-07 | Brandon | Same | 44 | 0.9684, 0.9320, 0.9501, 0.8398, 0.8481 | Same; last fit finished 23:44 | Same file |
| 2026-12-08 | Brandon | wide-v2-5k; Wilcoxon top 1,000, `_sw` | 42 | 0.9744, 0.9288, 0.9524, 0.8350, 0.8555 | Windows, RTX 2070 SUPER (8 GB); ~19 s per fit | Input ablation; `reports/4.0_tabpfn_wide-v2-5k_wilcoxon1000_sw_val.csv` (with per-tumor predictions and threshold metrics) |
| 2026-12-08 | Brandon | Same | 43 | 0.9743, 0.9286, 0.9524, 0.8346, 0.8535 | Same | Same file |
| 2026-12-08 | Brandon | Same | 44 | 0.9680, 0.9298, 0.9513, 0.8379, 0.8533 | Same; run 12:24-12:31 | Same file |