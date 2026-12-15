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
| Held-out test | Brandon | wide-v2-5k; Wilcoxon top 1,000 (GSE81538, `n=405`) | 42 | 0.9780, 0.9619, 0.9699, 0.9102, 0.8778 | Frozen weights; context = GSE96058 train | Saved as `reports/4.0_tabpfn_wide-v2-5k_wilcoxon1000_test.csv` (mean 5-target ROC-AUC `0.9396`) |
| Held-out test | Brandon | Same | 43 | 0.9781, 0.9619, 0.9700, 0.9101, 0.8717 | Same | Mean `0.9384` |
| Held-out test | Brandon | Same | 44 | 0.9783, 0.9672, 0.9666, 0.9118, 0.8752 | Same | Mean `0.9398` (3-seed mean `0.9393 ± 0.0008`; `TabPFN-Wide v2` ablation not yet run, requires `--group tabpfn`) |

## Multi-Task MLP (`sweep_mtl.py`, `held_out_test_mtl.py`, `survival_analysis_mtl.py`)

Full factorial sweep over 6 feature sets (`all`, `all_sw`, `wilcoxon1000`, `wilcoxon1000_sw`, `pca500`, `pca500_sw`), 2 Grade heads (`ordinal` CORAL, `softmax`), `pam50` in `{False, True}`, `dropout` in `{0.1, 0.3}`, and `lr` in `{0.0001, 0.001}` across seeds `42, 43, 44` (`288` validation fits; `reports/mtl_sweep_results.csv`, `reports/mtl_sweep_summary.csv`).

| Stage | Setting | Input | Seeds | Mean 5-target ROC-AUC ± SD | Mean Balanced Acc ± SD | Notes |
|---|---|---|---:|---:|---:|---|
| Validation | `wilcoxon1000_ordinal_do0.1_lr0.001` | `wilcoxon1000` | 3 | 0.8943 ± 0.0013 | 0.8123 ± 0.0036 | Top val setting (`all_test_comparison` MTL finalist) |
| Validation | `all_sw_ordinal_do0.3_lr0.001` | `all_sw` | 3 | 0.8939 ± 0.0018 | 0.8045 ± 0.0106 | Top `all_sw` setting |
| Validation | `wilcoxon1000_softmax_do0.1_lr0.0001` | `wilcoxon1000` | 3 | 0.8936 ± 0.0009 | 0.8328 ± 0.0025 | Avoids Grade-2 ordinal collapse |
| Validation | `all_softmax_do0.3_lr0.001` | `all` | 3 | 0.8934 ± 0.0037 | 0.8159 ± 0.0067 | Top `all` setting (strongest test performer) |
| Held-out test | `all_softmax_do0.3_lr0.001` | `all` | 3 | **0.9201 ± 0.0041** | **0.8287 ± 0.0044** | Macro-F1 `0.8247 ± 0.0048`; ER `0.9827`, Grade `0.8881` |
| Held-out test | `all_sw_ordinal_do0.3_lr0.001` | `all_sw` | 3 | 0.9119 ± 0.0045 | 0.8023 ± 0.0039 | Macro-F1 `0.7794 ± 0.0185` |
| Held-out test | `wilcoxon1000_ordinal_do0.1_lr0.001` | `wilcoxon1000` | 3 | 0.9100 ± 0.0042 | 0.8141 ± 0.0043 | Grade macro-F1 `0.4117` from CORAL Grade-2 collapse |

- **Clinical disagreement survival (`survival_analysis_mtl.py`, 5-fold cross-fit on GSE96058 OS):** Hormone-positive endocrine-only disagreement unadjusted HR = `2.73` (`p = 9.9e-5`) for `wilcoxon1000_ordinal` and `2.78` (`p = 7.0e-4`) for `all_softmax`; Grade disagreement (`all`, `n = 2,028`) HR = `1.96` (`p = 3.1e-5`) and `2.14` (`p = 2.0e-5`), respectively (`reports/mtl_survival_results_*.csv`).
- **Representation probes, IG sanity checks, Grade-2 collapse debugging, and PR-AUC / shift ablations:** logged in detail in [reports/experiments.md](../reports/experiments.md).

## Variational Autoencoder (`sweep_vae.py`, `held_out_test_vae.py`, `latent_analysis_vae.py`)

Evaluated across `6` gene representations (`all`, `pca500`, `var1000`, `var5000`, `wilcoxon1000`, `wilcoxon5000`), latent dimensions `z in {32, 64}`, `beta in {0.1, 1.0}`, and seeds `42, 43, 44` (`336` fits = `1,140` target rows in `reports/vae_sweep_results.csv`, including `12` deterministic PCA `Arm C` controls). Held-out test (`reports/vae_test_results.csv`) evaluates all 18 finalists + matching PCA controls on GSE81538 (`n = 405`).

| Arm | Selected `wilcoxon1000` Config | Val Mean ROC-AUC ± SD | Test Mean ROC-AUC | Test Balanced Acc | Test Macro-F1 | Notes |
|---|---|---:|---:|---:|---:|---|
| `Arm C` (PCA control) | `pca_z32` / `pca_z64` | `0.8996` / `0.9061` | — | — | — | `VAE-A wilcoxon1000` trails `PCA-32` by `-0.0136` ROC-AUC on test |
| `Arm A` (unsupervised VAE + probe) | `z=32, beta=1.0` | `0.8899 ± 0.0009` | **0.9234** | **0.8089** | 0.7817 | Beats `Arm B` (`+0.0233`), `Arm Blinear` (`+0.0295`), & `MTL wilcoxon1000` (`+0.0134`, 95% CI excludes 0) |
| `Arm B` (supervised `mtl-mlp` head + probe) | `z=32, beta=1.0` | `0.8935 ± 0.0007` | 0.9002 | 0.8011 | **0.8085** | Peaks across inputs on `var5000` (`0.9225` test ROC-AUC) |
| `Arm Blinear` (supervised `linear` heads + probe) | `z=64, beta=1.0` | `0.8928 ± 0.0023` | 0.8940 | 0.7871 | 0.8005 | Added after initial test run to isolate head nonlinearity (`docs/vae_experiment_plan.md`) |

- **Cohort separability (`reports/vae_cohort_separability_summary.csv`):** Latent linear probes distinguish cohorts at `0.919–0.937` AUC on `wilcoxon1000` (PCA-64: `0.990`), vs `0.659–0.708` on `var1000` and `0.717–0.778` on `var5000`. See [reports/experiments.md](../reports/experiments.md) for full details.