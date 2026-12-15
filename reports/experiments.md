# Experiments

Add one row per run worth comparing, including failures. Add new rows at the bottom. Record metrics on validation data unless you note otherwise.

| Date | Who | Commit | Model and key settings | Data version | Seed | Metrics | Notes |
|---|---|---|---|---|---|---|---|
| 2026-11-16 | Collaborators / Team | — | XGBoost (`all` 16,056 genes & `wilcoxon_1000`, `lr=0.05`, `max_depth=4`) | GSE96058 (`n_train=2618`, `n_val=655`) | 42, 43, 44 | Mean val ROC-AUC `0.9047` (`all`), `0.9049` (`wilcoxon_1000`); test `0.939` (`wilcoxon_1000`) | See `reports/1.0_gene_sweep_results.csv`, `reports/1.0_test_results_finalists.csv` |
| 2026-11-24 / 2026-12-15 | Brandon Ram | `5388fc4` | Single-task MLPs (`wilcoxon_1000` / Grade Kruskal-Wallis 1,000, shared MD-AD funnel `1000/500/100/50/1` + `lr=0.001`) | GSE96058 & GSE81538 | 42, 43, 44 | Mean val ROC-AUC `0.8995`; test ROC-AUC `0.919` (`ER` updated 2026-12-15: val `0.9754 ± 0.0048`, test `0.976 ± 0.002`) | Replaced earlier custom ER model with shared MD-AD template; see `reports/2.0_mlp_*` |
| 2026-11-30 / 2026-12-01 | Collaborators / Team | `a90306c` | Denoising AE (`hidden=256`, `z=64`, `mask=0.2`), Supervised AE (`init=ae64`, `rec=0.1`, `lr=0.0001`), PCA-64 (`var5000`) | GSE96058 & GSE81538 (`n_test=405`) | 42 (test), 42–44 (val) | Test ROC-AUC mean: PCA-64 `0.935`, AE + probe `0.934`, Supervised AE `0.935` | 1-seed test metrics only (`3.0_ae_linear_probe.csv`, `3.1_sae_finetuned_test_metrics.csv`) |
| 2026-12-07 | Collaborators / Team | `cd7c467` | Multi-Task MLP (`train_mtl.py`, `sweep_mtl.py`, `held_out_test_mtl.py`, `survival_analysis_mtl.py`, `gene_analysis_mtl.py`): 96-config sweep across 6 inputs (`all`, `all_sw`, `wilcoxon1000`, `wilcoxon1000_sw`, `pca500`, `pca500_sw`) | GSE96058 (`n_train=2618`, `n_val=655`) & GSE81538 (`n_test=405`) | 42, 43, 44 | Top val ROC-AUC: `0.8943` (`wilcoxon1000_ordinal_do0.1_lr0.001`); Top test ROC-AUC: `0.9201` (`all_softmax_do0.3_lr0.001`) | `mtl_sweep_results.csv`, `mtl_test_results.csv`, `mtl_survival_results_*.csv` |
| 2026-12-07 / 2026-12-08 | Brandon Ram | `4aad389` | TabPFN-Wide (`wide-v2-5k`, `wilcoxon1000` val & test, `wilcoxon1000_sw` val; frozen weights, per-target context) | GSE96058 & GSE81538 (`n_test=405`) | 42, 43, 44 | Val ROC-AUC `0.9085` (`wilcoxon1000`), `0.9086` (`wilcoxon1000_sw`); test `0.9393` (`wilcoxon1000`) | `4.0_tabpfn_wide-v2-5k_wilcoxon1000_{val,test}.csv`, `*_sw_val.csv`; `v2` ablation not yet run (requires `--group tabpfn`) |
| 2026-12-13 / 2026-12-15 | Angel Torres & Team | — | Confirmatory MTL Deliverables (`probe_mtl.py`, `sanity_checks_mtl.py`, `gene_analysis_mtl.py --mode val/test`, `compare_test_all_models.py`, `comparison_plots.py`) | GSE96058 & GSE81538 (`n_test=405`) | 42, 43, 44 | Mean test ROC-AUC `0.939` (XGBoost & TabPFN-Wide), `0.923` (`VAE + probe`), `0.919` (Single-task MLP), `0.910` (MTL `wilcoxon1000`) | 2,000-resample paired bootstrap (`all_test_comparison.csv`, `test_comparison_table.md`) |
| 2026-12-14 | Collaborators / Team | `07733ad` | VAE (`train_vae.py`, `sweep_vae.py`, `held_out_test_vae.py`, `latent_analysis_vae.py`): Arms A (unsupervised), B (supervised MTL-MLP), Blinear (supervised linear), C (PCA-32/64) across 6 inputs (`all`, `pca500`, `var1000`, `var5000`, `wilcoxon1000`, `wilcoxon5000`) | GSE96058 (`n_train=2618`, `n_val=655`) & GSE81538 (`n_test=405`) | 42, 43, 44 (PCA: 1 run) | Val PCA-64 `wilcoxon1000` `0.9061`; Test ROC-AUC (`wilcoxon1000`): Arm A `0.923`, Arm B `0.900`, Arm Blinear `0.894` | `vae_sweep_results.csv`, `vae_test_results.csv`, `vae_cohort_separability_summary.csv` |

---

## Multi-Task MLP (`train_mtl.py`, `sweep_mtl.py`, `held_out_test_mtl.py`, `survival_analysis_mtl.py`)

- **Validation sweep (`sweep_mtl.py`):** 96 configurations x 3 seeds (`42, 43, 44`) = 288 runs across 6 inputs (`all`, `all_sw`, `wilcoxon1000`, `wilcoxon1000_sw`, `pca500`, `pca500_sw`), 2 Grade heads (`ordinal` CORAL vs `softmax`), `pam50` in `{False, True}`, `dropout` in `{0.1, 0.3}`, and `lr` in `{1e-4, 1e-3}` (`reports/mtl_sweep_results.csv`, `reports/mtl_sweep_summary.csv`).
- **Top validation configurations (mean 5-target ROC-AUC ± SD over 3 seeds):**
  - `wilcoxon1000_ordinal_do0.1_lr0.001`: `0.8943 ± 0.0013` (balanced acc `0.8123 ± 0.0036`) — selected as primary validation finalist matching gene sets with XGBoost & Single-task MLP.
  - `all_sw_ordinal_do0.3_lr0.001`: `0.8939 ± 0.0018` (balanced acc `0.8045 ± 0.0106`).
  - `wilcoxon1000_softmax_do0.1_lr0.0001`: `0.8936 ± 0.0009` (balanced acc `0.8328 ± 0.0025`).
  - `all_softmax_do0.3_lr0.001`: `0.8934 ± 0.0037` (balanced acc `0.8159 ± 0.0067`).
- **Held-out GSE81538 test evaluation (`held_out_test_mtl.py`, `n = 405`; `reports/mtl_test_results.csv`):**
  - `all_softmax_do0.3_lr0.001`: mean ROC-AUC `0.9201 ± 0.0041`, balanced accuracy `0.8287 ± 0.0044`, macro-F1 `0.8247 ± 0.0048` (ER `0.9827`, PgR `0.9332`, HER2 `0.9161`, Ki67 `0.8804`, Grade `0.8881`).
  - `all_sw_ordinal_do0.3_lr0.001`: mean ROC-AUC `0.9119 ± 0.0045`, balanced accuracy `0.8023 ± 0.0039`, macro-F1 `0.7794 ± 0.0185`.
  - `wilcoxon1000_ordinal_do0.1_lr0.001`: mean ROC-AUC `0.9100 ± 0.0042`, balanced accuracy `0.8141 ± 0.0043`, macro-F1 `0.7692 ± 0.0017` (note Grade-2 collapse from CORAL threshold crossing pulls Grade macro-F1 to `0.412`).
- **Clinical disagreement survival analysis (`survival_analysis_mtl.py`, 5-fold cross-fit on GSE96058 overall survival):**
  - Hormone-positive endocrine-only disagreement (model ER/PgR negative despite IHC positive): `wilcoxon1000_ordinal` `n = 1,453` (`150` events, `77` discordant / `17` events), unadjusted HR = `2.73` (`95% CI [1.65, 4.52]`, `p = 9.9e-5`, log-rank `p = 4.9e-5`), adjusted HR = `1.64` (`p = 0.070`); `all_softmax` HR = `2.78` (`95% CI [1.54, 5.03]`, `p = 7.0e-4`, log-rank `p = 4.0e-4`).
  - Grade disagreement (model Grade 3 on pathology Grade 1–2): `wilcoxon1000` (`all` `n = 2,028`) HR = `1.96` (`p = 3.1e-5`); `all_softmax` HR = `2.14` (`p = 2.0e-5`, adjusted HR = `1.70`, `p = 0.013`).

## Confirmatory MTL Deliverables (`probe_mtl.py`, `sanity_checks_mtl.py`, `gene_analysis_mtl.py`, `compare_test_all_models.py`)

All validation runs evaluate the fixed GSE96058 split (`n_train = 2,618`, `n_val = 655`, seeds `42, 43, 44`); held-out runs evaluate GSE81538 (`n_test = 405`). `pca500` and `pca500_sw` remain frozen on GSE96058 train/val and withheld from held-out test evaluation.

### 1. Representation Linear Probes (`make probe_mtl`)
- Command: `uv run python breast_cancer_mlp/modeling/probe_mtl.py`
- Trains any missing 3-seed validation checkpoints (`wilcoxon1000_sw_softmax_pam50_do0.3_lr0.001`, `pca500_ordinal_pam50_do0.3_lr0.001`, `pca500_sw_ordinal_pam50_do0.3_lr0.001`), then fits training-only `StandardScaler` + L2 `LogisticRegression` (`C = 1.0`) probes on frozen 100-d shared-trunk representations `z` (`reports/mtl_probe_results.csv`, `reports/mtl_probe_summary.csv`, `reports/figures/mtl_probe_comparison.png`).

| Input | Top Validation Setting | 5-Target Probe ROC-AUC | 5-Target MTL ROC-AUC | Probe PR-AUC | Grade Probe Macro-F1 (vs MTL) | PAM50 Probe ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `all` | `all_softmax_do0.3_lr0.001` | 0.8858 | 0.8900 | 0.8629 | 0.6527 (vs 0.6319) | 0.9507 (unsupervised) |
| `all_sw` | `all_sw_ordinal_do0.3_lr0.001` | 0.8834 | 0.8917 | 0.8661 | 0.6571 (vs 0.4887) | 0.9600 (unsupervised) |
| `wilcoxon1000` | `wilcoxon1000_ordinal_do0.1_lr0.001` | 0.8866 | 0.8897 | 0.8682 | 0.6760 (vs 0.3972) | 0.9686 (unsupervised) |
| `wilcoxon1000_sw` | `wilcoxon1000_sw_softmax_pam50_do0.3_lr0.001` | 0.8858 | 0.8908 | 0.8629 | 0.6496 (vs 0.6323) | 0.9801 (MTL 0.9741) |
| `pca500` | `pca500_ordinal_pam50_do0.3_lr0.001` | 0.8849 | 0.8893 | 0.8684 | 0.6733 (vs 0.4066) | 0.9680 (MTL 0.9537) |
| `pca500_sw` | `pca500_sw_ordinal_pam50_do0.3_lr0.001` | 0.8870 | 0.8917 | 0.8690 | 0.6749 (vs 0.4955) | 0.9686 (MTL 0.9565) |

### 2. Interpretability Sanity Checks (`make sanity_checks_mtl`)
- Command: `uv run python breast_cancer_mlp/modeling/sanity_checks_mtl.py`
- Outputs: `reports/mtl_sanity_weight_randomization.csv`, `reports/mtl_sanity_deletion_test.csv`, `reports/mtl_sanity_summary.csv`, `reports/figures/mtl_sanity_checks.png`.
- Weight randomization: across all 6 top inputs x 5 targets, `spearman_signed_mean` collapses to `-0.0278` to `+0.0280`, and non-PCA `spearman_abs_mean` collapses to `-0.0290` to `+0.0219` (fixed-PCA models `pca500`/`pca500_sw` retain `spearman_abs_mean` `0.2152`–`0.2809` from static PC variance structure while signed IG correlation remains near zero).
- Top-k IG gene deletion (1%, 5%, 10% vs 10 random deletions on `n_val = 655`): top-5% `|delta_logit|` exceeds random by `1.88x`–`5.36x`, with selective HER2 validation AUC drops up to `0.0780` (`wilcoxon1000`), `0.0690` (`wilcoxon1000_sw`), `0.0637` (`pca500_sw`), `0.0528` (`pca500`), `0.0339` (`all_sw`), and `0.0258` (`all`) vs `<= 0.0025` mean random AUC drop.

### 3. Grade-2 Collapse Debugging, PCA Shift & Cutoff Analysis (`make gene_analysis_mtl_val`, `make gene_analysis_mtl_test`)
- Validation: `uv run python breast_cancer_mlp/modeling/gene_analysis_mtl.py --mode val`
- Held-out test: `uv run python breast_cancer_mlp/modeling/gene_analysis_mtl.py --mode test --confirm-freeze`
- Confirms CORAL threshold inversion (`b0 - b1 < 2 ln 2` = `1.3863`) drives Grade-2 collapse in ordinal models, while `all_softmax_do0.3_lr0.001` achieves `val` Grade macro-F1 `0.6446` (`ER` residual correlation with cohort PC distance `r = 0.1579`, canonical val ranks: `ESR1` rank 3, `PGR` rank 1, `ERBB2` rank 2, `MKI67` rank 4) and preserves `_sw` IG driver ordering (`ig_spearman_base_vs_sw` `0.8270`–`0.8907` on val).

---

## Variational Autoencoder (`train_vae.py`, `sweep_vae.py`, `held_out_test_vae.py`, `latent_analysis_vae.py`)

- **Validation sweep (`sweep_vae.py`):** 1,140 target-level rows (`336` fits: `6` inputs `all`, `pca500`, `var1000`, `var5000`, `wilcoxon1000`, `wilcoxon5000` x `3` VAE arms [`A` unsupervised, `B` supervised MTL-MLP heads, `Blinear` supervised linear heads] x `latent in {32, 64}` x `beta in {0.1, 1.0}` x `3` seeds `42, 43, 44`, plus `12` deterministic `Arm C` PCA-32/64 linear-probe controls) in `reports/vae_sweep_results.csv` and `reports/vae_sweep_summary.csv`.
  - Best validation controls (`Arm C` PCA-64): `wilcoxon1000` `0.9061`, `wilcoxon5000` `0.9009`, `var5000` `0.8996`.
  - Top validation VAE cells: `wilcoxon5000 Blinear z=32 beta=1.0` (`0.8945 ± 0.0036`), `wilcoxon1000 B z=32 beta=1.0` (`0.8935 ± 0.0007`), `wilcoxon1000 Blinear z=64 beta=1.0` (`0.8928 ± 0.0023`); unsupervised `Arm A` top `wilcoxon1000 z=32 beta=1.0` (`0.8899 ± 0.0009`).
- **Held-out GSE81538 test evaluation (`held_out_test_vae.py`, `n = 405`; `reports/vae_test_results.csv`, `reports/vae_test_differences.csv`):**
  - 18 finalists (`3` arms x `6` inputs, `3` seeds each) + matching PCA controls (`Arm C`).
  - On `wilcoxon1000` (compared in `test_comparison_table.md`):
    - **Arm A (`VAE + probe`, `z=32, beta=1.0`):** ROC-AUC `0.9234` (`95% CI [0.909, 0.937]`), balanced acc `0.8089`, macro-F1 `0.7817`. Outperforms `MTL MLP wilcoxon1000` (`+0.0134`, `95% CI [+0.0036, +0.0239]`), `Arm B` (`+0.0233`, `[+0.0122, +0.0356]`), and `Arm Blinear` (`+0.0295`, `[+0.0176, +0.0429]`), while trailing `PCA-32 wilcoxon1000` (`-0.0136`, `[-0.0189, -0.0085]`) and `XGBoost` (`-0.0158`, `[-0.0221, -0.0096]`).
    - **Arm B (`Supervised VAE (mtl-mlp head) + probe`, `z=32, beta=1.0`):** ROC-AUC `0.9002`, balanced acc `0.8011`, macro-F1 `0.8085`.
    - **Arm Blinear (`Supervised VAE (linear heads) + probe`, `z=64, beta=1.0`):** ROC-AUC `0.8940`, balanced acc `0.7871`, macro-F1 `0.8005`.
  - Across all 6 inputs, unsupervised `VAE-A` reached its highest mean test ROC-AUC on `wilcoxon1000` (`0.9234`) and `var5000` (`0.9217`); `VAE-B` peaked on `var5000` (`0.9225`).
- **Cohort separability (`latent_analysis_vae.py`, `reports/vae_cohort_separability_summary.csv`):**
  - Logistic regression distinguishing GSE96058 vs GSE81538 in latent `z`: high cohort shift encoding on selected gene sets (`wilcoxon1000` `cohort_auc` `0.919–0.937` for VAEs, `0.990` for PCA-64; `all` `0.920–0.970`) vs substantially lower cohort separability on unsupervised variance genes (`var1000` `0.659–0.708`; `var5000` `0.717–0.778`).

---

## Held-Out Test Comparison Summary (`compare_test_all_models.py`, 2,000-Resample Paired Bootstrap)

All bootstrapped models below use 3 seeds (`42, 43, 44`) on `wilcoxon1000` and GSE81538 (`n = 405`); separate AE models (`var5000`) saved 1-seed point estimates only.

| Model | Input | Seeds | Mean ROC-AUC [95% CI] | Mean PR-AUC [95% CI] | Mean Balanced Acc [95% CI] | Mean Macro-F1 [95% CI] |
|---|---|---:|---|---|---|---|
| TabPFN-Wide (`wide-v2-5k`) | `wilcoxon1000` | 3 | **0.939** [0.925, 0.951] | 0.898 [0.882, 0.915] | 0.790 [0.770, 0.809] | 0.795 [0.774, 0.815] |
| XGBoost | `wilcoxon1000` | 3 | **0.939** [0.926, 0.950] | **0.900** [0.884, 0.916] | 0.781 [0.761, 0.800] | 0.784 [0.763, 0.804] |
| VAE + probe (Arm A) | `wilcoxon1000` | 3 | 0.923 [0.909, 0.937] | 0.876 [0.858, 0.895] | 0.809 [0.790, 0.826] | 0.782 [0.761, 0.800] |
| Single-task MLP (shared MD-AD) | `wilcoxon1000` | 3 | 0.919 [0.904, 0.934] | 0.874 [0.856, 0.892] | 0.764 [0.745, 0.782] | 0.770 [0.750, 0.787] |
| MTL MLP (`wilcoxon1000_ordinal`) | `wilcoxon1000` | 3 | 0.910 [0.893, 0.925] | 0.873 [0.853, 0.892] | 0.814 [0.795, 0.831] | 0.769 [0.750, 0.787] |
| Supervised VAE (`mtl-mlp` head, Arm B) | `wilcoxon1000` | 3 | 0.900 [0.883, 0.915] | 0.854 [0.832, 0.875] | 0.801 [0.781, 0.819] | 0.808 [0.788, 0.826] |
| Supervised VAE (`linear` heads, Arm Blinear) | `wilcoxon1000` | 3 | 0.894 [0.877, 0.910] | 0.852 [0.831, 0.873] | 0.787 [0.767, 0.807] | 0.800 [0.781, 0.819] |
| PCA-64 + probe | `var5000` | 1 | 0.935 (no CI) | — | **0.839** (no CI) | **0.817** (no CI) |
| Supervised AE (fine-tuned) | `var5000` | 1 | 0.935 (no CI) | — | 0.830 (no CI) | 0.816 (no CI) |
| AE + probe | `var5000` | 1 | 0.934 (no CI) | — | 0.836 (no CI) | 0.810 (no CI) |
