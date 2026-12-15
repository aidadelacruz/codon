# Predicting Five Breast-Cancer Biomarkers from SCAN-B Bulk RNA-Seq: A Controlled Comparison of XGBoost, Multi-Task and Single-Task MLPs, Autoencoders, VAEs, and TabPFN-Wide

**Authors:** Aida de la Cruz (`@aidadelacruz`), Angel Torres (`@Awesome-Angel715`), Matin Nazamy (`@MNazamy`), Brandon Ram (`@brandonaram12`)
**Date:** December 15, 2026
**Repository:** [https://github.com/ccny-csci1910/codon](https://github.com/ccny-csci1910/codon) (tag `final`)

---

## Abstract

Breast-cancer treatment depends on biomarkers whose histopathological assessment is imperfectly reproducible — in this cohort pathologists agreed 97.3% of the time for ER but only 74.8% for grade — so we asked which model classes best predict ER, PgR, HER2, Ki67 and histologic grade from bulk tumor RNA-seq, a question relevant to groups building transcriptomic decision support alongside pathology. Using SCAN-B data, we trained on 2,618 GSE96058 tumors, validated on 655, and held out 405 GSE81538 tumors carrying three-pathologist consensus labels. We compared XGBoost, single-task and multi-task MLPs, a pretrained tabular transformer (TabPFN-Wide), and denoising, supervised and variational autoencoders read out by linear probes, across three seeds with 2,000-resample paired bootstrap intervals. XGBoost and TabPFN-Wide tied at 0.939 mean test ROC-AUC [0.926–0.950], ahead of the multi-task MLP at 0.910 [0.893–0.925]; a 64-dimensional PCA projection with a logistic probe reached 0.935. No model degraded under cohort shift: all improved by 0.016–0.034 over validation, the gradient-trained networks least. Integrated Gradients recovered ESR1, PGR, ERBB2 and MKI67, passed weight-randomization and deletion checks, and model–pathology disagreement predicted worse survival (HR 2.73 [1.65–4.52]). Performance appears bounded by sample size and label reliability rather than architecture.

---

## 1. Introduction

Breast cancer is classified by a set of biomarkers that guide prognosis and treatment. Hormone receptor (HR) status records what type of receptors are present on the surface of breast cancer cells. The types of receptors include estrogen and progesterone receptors (ER, PgR). HER2 status records whether a tumor overproduces the HER2/neu protein, which is a protein on the surface of cells that help control normal cell growth and repair. Ki67 is a cell-cycle protein whose expression is strongly linked to tumour cell proliferation and growth and is reported as the percentage of Ki-67-positive tumor cells. Histologic grade summarizes how abnormal the tumor looks under the microscope. Outcomes differ sharply by receptor subtype. In U.S. SEER data, HR+/HER2− disease accounts for about 70% of female breast cancers, and its 5-year relative survival is 95.8%. Survival is 92.2% for HR+/HER2+, 87.0% for HR−/HER2+, and only 78.7% for HR−/HER2− (triple-negative) disease (SEER NIH [12]). Once the cancer has spread to distant sites, five-year relative survival for distant-stage breast cancer ranged from about 15% for triple-negative disease to considerably higher for HR-positive subtypes. Because these markers drive treatment decisions, misclassifying them has real consequences.

However, classification using histopathology is subjective. The initial researchers and owners of this data found that within this cohort, three pathologists agreed on average 97.3%, 95.5% and 96.6% of the time for ER, PgR and HER2, but only 86.8% for Ki67 and 74.8% for Nottingham histologic grade (Brueffer et al., 2018 [1]). Thus, developing methods that do not entirely rely on histopathology for diagnosis is important. mRNA can serve as an additional tool alongside histopathology to best classify a patient's breast cancer subtype. Improved classification better informs treatment, and thus improves survival rates.

Our data comes from the Sweden Cancerome Analysis Network Breast (SCAN-B) study, a population-based study in which tumors from patients with early breast cancer were RNA-sequenced (Brueffer et al., 2018 [1]). We use two public gene-expression datasets from that study, both hosted on NCBI's Gene Expression Omnibus (GEO) and processed through the same pipeline (expression values are $\log_2(\text{FPKM} + 0.1)$). GSE96058 contains 3,273 tumors labeled by routine clinical pathology. Its labels are ER, PgR, HER2 and Ki67 status, Nottingham histologic grade and PAM50 subtype, and some of them are missing. It also records age, tumor size, lymph-node status, treatment and overall survival. After removing its 136 replicate samples, we split it 80/20 into training and validation sets, stratified on the labels. GSE81538 is a separate cohort of 405 tumors. Here, each label is a consensus of three independent pathologists, and we hold it out entirely as our test set.

Our project asks the question: what types of inputs and models (from simplest neural network to generative autoencoders) best predict breast cancer tumor subtype and grade? We explore the answer to the above question by running the following experiments and asking the following questions:

1. **Baseline XGBoost multi-output tree:**
   - How does a classical ML model compare to deep learning models?
2. **Five single-task MLPs vs. a multi-task MLP:**
   - Does a multi-task MLP (five heads trained jointly on one shared trunk) outperform five single-task MLPs (each containing one head)?
3. **Pretrained transformer (`TabPFN-Wide`):**
   - Does a pretrained tabular transformer outperform simpler or more complex models?
4. **Three families of autoencoders (denoising, supervised, and variational):**
   - How do changes in the representation of the latent space affect outcome?
   - How do unsupervised + probe vs. supervised variants compare?
   - How do both encoders compare with the same PCA + probe (logistic regression)?
   - How does the variational autoencoder compare using the multi-task MLP head as the training supervision vs. a simpler linear head?
5. **Varying input matrices:**
   - Size: 1,000 vs. all genes (~16k)?
   - Normalization techniques: across tumor samples vs. per-tumor sample-wise?
   - Ranking: by variance vs. by Wilcoxon?

---

## 2. Related Work

**Brueffer et al. (2018) [1]** trained single-gene and multigene RNA-seq classifiers across the same five conventional breast cancer biomarkers (ER, PgR, HER2, Ki67, and Nottingham histologic grade) on SCAN-B cohorts and benchmarked them against three-pathologist consensus scoring. They reported Cohen's kappa values of ER 0.730/0.606, PgR 0.588/0.568, HER2 0.749/0.667, Ki67 0.516/0.370, and multigene grade 0.418, finding substantially lower inter-pathologist and classifier agreement on Ki67 and histologic grade than on hormone receptors. Whereas their classifiers used rule-based and shallow linear/single-gene predictors evaluated mainly for clinical concordance and survival stratification, our project benchmarks tuned gradient-boosted trees alongside three distinct deep learning architectures under one frozen split and evaluates threshold calibration shift on held-out consensus labels.

**Chen et al. (2023) [2]** applied a convolutional neural network to RNA-seq profiles reshaped for triple-negative breast cancer (TNBC) status classification on SCAN-B GSE81538 and TCGA. They achieved 0.973 accuracy and 0.983 AUC on GSE81538 and 0.962 AUC on TCGA. Their work focused on a single binary TNBC endpoint without an independent routine-pathology training cohort; by contrast, we train all models strictly on routine clinical labels in GSE96058 across five biomarkers simultaneously and hold GSE81538 completely out as an external distribution-shift test set.

**Qiu et al. (2026) [3]** proposed a multi-task graph Transformer with domain adaptation, self-supervision, and generative augmentation for breast cancer biomarker and intrinsic PAM50 subtype classification on SCAN-B and external cohorts. They reported ER, PgR, and HER2 AUCs of 0.960, 0.943, and 0.918 and subtype F1 of 0.872 (vs. 0.842 single-task), with cross-cohort F1 falling to 0.738 prior to domain-adversarial adaptation. Their study relies on prior-knowledge gene graphs and adversarial cohort alignment across receptor/subtype tasks; in contrast, we evaluate permutation-invariant MLPs, unsupervised vs. semi-supervised VAEs, and frozen in-context transformers across all five conventional biomarkers (including missingness-heavy Ki67 and 3-class grade) without adapting to target-cohort unlabeled data.

**Zhang et al. (2026) [4]** compared XGBoost, MLPs (GEX-nils), sparse networks, and an FT-Transformer-style architecture for predicting sentinel-node metastasis and recurrence from sample-normalized (`StandardScaler` per tumor) SCAN-B RNA-seq expression. They observed modest expression-only metastasis discrimination (AUC 0.689 vs. 0.596 clinical and 0.693 combined) and found no Transformer advantage over simpler baselines on recurrence. We adapt their masked-logit multi-task training details and sample-wise normalization (`_sw`) ablation to the five conventional IHC/histologic biomarkers while pairing cross-cohort testing with Integrated Gradients, linear probes, and parameter-randomization sanity checks.

**Beebe-Wang et al. (2021) [5]** introduced MD-AD, a multi-task perceptron with a shared `[500, 100]` trunk, `[50, 10]` task-specific branches, and `NaN`-masked losses (`ignorenans_mse`) to jointly predict multiple Alzheimer's neuropathology phenotypes from brain gene expression. MD-AD reduced prediction error by 7–25% relative to single-task MLPs by leveraging cross-task statistical sharing across incomplete labels. We adapt the MD-AD trunk/branch architecture directly to our baseline single-task MLPs and `MultiTaskMLP`, and systematically test whether its multi-task advantage holds for SCAN-B breast cancer biomarkers relative to XGBoost, VAEs, and pretrained tabular foundation models.

**Hollmann et al. (2025) [6] and Kolberg et al. (2025) [7]** introduced TabPFN v2 and **TabPFN-Wide** (`wide-v2-5k`), a 12-layer (~7M-parameter) tabular foundation transformer pre-trained via in-context learning on synthetic wide feature tables (up to 5,000 columns with one token per feature for label attention) and benchmarked on high-dimensional omics datasets including TCGA breast cancer. Rather than training task-specific weights on tumor cohorts, TabPFN-Wide makes one-pass predictions conditioned on the labeled training context after fitting quantile transforms on the context alone. Our project directly tests whether zero-gradient in-context inference on 1,000 selected genes matches or outperforms supervised deep and tree models on external breast cancer pathology labels.

**What our project shows that prior work does not:** Evaluated under one frozen patient-disjoint split (`RANDOM_SEED = 42`), unified paired 2,000-resample bootstrapping, and strict validation-first model selection, our benchmark demonstrates that pretrained in-context inference (`TabPFN-Wide`, ROC-AUC `0.939`) ties `XGBoost` (`0.939`) and outperforms multi-task MLPs (`0.910`) on ranking, whereas multi-task representation sharing and unsupervised bottlenecks govern operating-point balanced accuracy (`0.814–0.839` vs. `0.781–0.790`), supervised VAE objectives overfit source-cohort labels relative to unsupervised VAEs (`0.900` vs. `0.923`), and apparent cross-cohort "drops" isolate specifically to `0.5`-thresholded `Ki67` specificity and `ER`-low/`Grade-2` calibration rather than expression separability.

---

## 3. Data

All data acquisition, replicate removal, label harmonization, gene filtering, and feature preparation are script-automated in `breast_cancer_mlp/dataset.py`, `metadata.py`, `split.py`, and `features.py` (executed via `make data && make split && make features`).

- **Source and license:** We use two public RNA-seq breast cancer cohorts from the Sweden Cancerome Analysis Network – Breast (**SCAN-B**) study hosted on NCBI Gene Expression Omnibus (GEO) [10]: **GSE96058** (`https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058`, downloaded `2026-11-15`: `GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz` [591,676,211 bytes], `GSE96058-GPL11154_series_matrix.txt.gz` [218,719 bytes], and `GSE96058-GPL18573_series_matrix.txt.gz` [42,307 bytes]) and **GSE81538** (`https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81538`, downloaded `2026-11-10`: `GSE81538_gene_expression_405_transformed.csv.gz` [54,838,076 bytes] and `GSE81538_series_matrix.txt.gz` [33,594 bytes]), totaling **646,808,907 bytes (~616.8 MiB)**. Exact FTP URLs and checksum/timestamp provenance are documented in `data/README.md`, and `make data` re-downloads any missing file. NCBI GEO imposes no separate redistribution restriction on GEO files, though no separate open-data license is attached and GEO's disclaimer notes submitter IP terms apply; raw data files are excluded from Git.
- **Size and format:** Both datasets provide transformed expression matrices in $\log_2(\text{FPKM} + 0.1)$ transposed to tumors $\times$ genes alongside clinical series-matrix metadata (`load_combined()` in `metadata.py`). Removing `136` technical replicate samples (`F*repl`) leaves **`3,273` unique GSE96058 tumors** and **`405` GSE81538 tumors** (`3,678` total) sharing **`18,213` overlapping genes** (out of 30,865 in GSE96058 and 18,802 in GSE81538). Filtering on the training split retains **`16,056` expressed genes**. Targets comprise four binary immunohistochemistry/proliferation biomarkers (`er`, `pgr`, `her2`, `ki67` coded `0/1`), three-class Nottingham histologic grade (`grade` coded `1/2/3`), and optional `pam50` intrinsic subtype (`Basal`, `Her2`, `LumA`, `LumB`, `Normal`).
- **Label statistics:** **Table 1** summarizes class counts, missingness, and class imbalance across the training, validation, and held-out test splits; **Figure 1** and **Figure 2** visualize class balance and missing-label patterns across splits. In GSE96058, `Ki67` is missing in `52.6%` of tumors (`1,723 / 3,273`) while receptor status is strongly imbalanced (`ER+` ~`11.75:1`, `PgR+` ~`6.62:1`, `HER2-` ~`6.50:1`); held-out GSE81538 has zero missing labels across all five primary biomarkers and more balanced minority prevalence (`ER` `3.94:1`, `Ki67` `1.33:1`).

| Biomarker | Train (`n = 2,618`, GSE96058) | Validation (`n = 655`, GSE96058) | Held-out Test (`n = 405`, GSE81538) | Imbalance (Maj:Min) |
| --- | --- | --- | --- | --- |
| **ER** (`0` / `1` / `NA`) | `194` / `2,264` / `160` | `47` / `568` / `40` | `82` / `323` / `0` | Train `11.67:1`, Test `3.94:1` |
| **PgR** (`0` / `1` / `NA`) | `311` / `2,042` / `265` | `75` / `512` / `68` | `117` / `288` / `0` | Train `6.57:1`, Test `2.46:1` |
| **HER2** (`0` / `1` / `NA`) | `2,183` / `337` / `98` | `548` / `83` / `24` | `319` / `86` / `0` | Train `6.48:1`, Test `3.71:1` |
| **Ki67** (`0` / `1` / `NA`) | `514` / `726` / `1,378` | `129` / `181` / `345` | `231` / `174` / `0` | Train `1.41:1`, Test `1.33:1` |
| **Grade** (`1` / `2` / `3` / `NA`) | `396` / `1,228` / `946` / `48` | `100` / `304` / `238` / `13` | `48` / `167` / `190` / `0` | Train `3.10:1` (2 vs 1), Test `3.96:1` (3 vs 1) |
| **PAM50** (`LumA`/`LumB`/`Basal`/`Her2`/`Normal`) | `1323`/`580`/`266`/`263`/`186` (`0 NA`) | `334`/`149`/`73`/`64`/`35` (`0 NA`) | `156`/`105`/`57`/`65`/`22` (`0 NA`) | Auxiliary subtype target (`0 NA`) |

**Table 1.** Harmonized class counts, missing labels (`NA`), and majority-to-minority ratios across splits from `data/processed/features/labels.csv`.

![Target class distribution across train, validation, and test splits](figures/1.0_target_distribution.png)

**Figure 1.** Class count distribution across GSE96058 training (`n = 2,618`), validation (`n = 655`), and GSE81538 test (`n = 405`) splits (`reports/figures/1.0_target_distribution.png`).

![Missing target values across data splits](figures/1.0_target_missing_by_split.png)

**Figure 2.** Missing target label counts by split (`reports/figures/1.0_target_missing_by_split.png`), highlighting `52.6%` missingness for `Ki67` in GSE96058 vs. complete consensus labeling in GSE81538.

- **Exploration:** Exploratory inspection (`notebooks/1.0-mn-initial-data-exploration.ipynb`, `1.1-mn-cohort-comparison.ipynb`, `split.py`) identified four critical quality and leakage hazards: (1) `136` technical replicate rows in GSE96058 (`...repl`) that must be stripped before splitting; (2) heterogeneous label schemas (`er_status`/`pgr_status`/`her2_status`/`ki67_status` binary and `nhg` `"G1"–"G3"` in GSE96058 vs. consensus scores `0–3` and continuous `%` Ki67 in GSE81538); (3) embedded baseline prediction columns (`*_prediction_mgc`, `*_prediction_sgc`) and individual pathologist readings (`*reading*`, `her2_clinical_status`) in series matrices, which `load_clinical()` explicitly drops alongside `is_replicate` and `tumor_id`; and (4) systematic cross-cohort expression shift in training-fit PCA space (**Figure 3**, `reports/figures/cohort_pca_shift.png`), where `GSE81538` shifts visibly downward along `PC2` (`mean_pc2` around `-34`, compared with centered `GSE96058`).

![Cohort expression shift in training-fit gene PCA space](figures/cohort_pca_shift.png)

**Figure 3.** Projection of GSE96058 (`n = 3,273`) and held-out GSE81538 (`n = 405`) onto the first two principal components fit strictly on training tumors (`PC1`: `10.1%` variance, `PC2`: `8.7%` variance; `reports/figures/cohort_pca_shift.png`).

- **Splits:** Defined once in `breast_cancer_mlp/split.py` (`RANDOM_SEED = 42`) and materialized to `data/splits/split_assignments.csv`: all `3,273` deduplicated `GSE96058` tumors are partitioned 80/20 into **`2,618` training** and **`655` validation** tumors via multi-label stratification (`stratum_keys` prioritized over `["er", "her2", "ki67", "pgr", "grade"]` with `NA` encoded as an explicit stratum and minimum stratum size `10`), while all **`405` `GSE81538` tumors** form the single held-out **test** split. Deduplication guarantees each tumor ID appears on only one side of any split (`make split`).
- **Held-out setting for distribution shift:** `GSE81538` (`n = 405`) serves simultaneously as the external test set and cohort-shift benchmark. It differs from `GSE96058` along three axes documented in [1] and `split.py`: (1) tissue preservation (`fresh-frozen` vs. `RNAlater` in `GSE96058`), (2) instrument/cohort period, and (3) labeling protocol — three-pathologist consensus scoring (`er_consensus > 0` positive, `pgr_consensus > 0` positive, `ki67_consensus > 20%` high, `nhg_consensus in {1, 2, 3}`) rather than single-site routine clinical pathology calls. It was touched only after model architectures, hyperparameters, inputs, and default thresholds (`0.5` binary, `argmax` grade) were frozen on validation.
- **Preprocessing:** Every dataset-wide statistic was fit strictly on the `2,618` training tumors and applied identically to validation and test (`split.py`, `features.py`):
  1. **Expression-floor filter:** Retained `16,056` of `18,213` shared genes exceeding $\log_2(0.1) + 0.01 = -3.31$ in $\ge 50\%$ of training tumors.
  2. **Supervised feature selection (`wilcoxon1000`, `wilcoxon5000`):** Using only observed training labels per target (`rank_genes()`), ranked genes by absolute Mann–Whitney effect size $|\text{AUC} - 0.5|$ on binary targets and Kruskal–Wallis statistic on `grade`, interleaved round-robin across the five targets to select the top `1,000` and `5,000` unique genes. (The `2.0` single-task Grade MLP used Kruskal–Wallis top `1,000` specifically for Grade.)
  3. **Unsupervised feature selection (`var1000`, `var5000`):** Top `1,000` and `5,000` genes by training-split variance of $\log_2(\text{FPKM} + 0.1)$ (before gene-wise z-scoring; `var5000` matches notebooks `3.0`/`3.1`).
  4. **Per-tumor normalization (`_sw` variants):** Row-wise standardization $x_i \leftarrow (x_i - \text{mean}(x_i)) / \text{std}(x_i)$ per tumor across its own genes (`sample_normalize()`, matching Zhang et al. [4]), which depends only on the single sample and cannot leak split statistics.
  5. **Per-gene standardization & PCA (`pca500`, `pca500_sw`):** Feature-wise `StandardScaler` fit on training tumors (for gene-matrix inputs), or `StandardScaler` followed by `PCA(n_components=500, random_state=42)` (`features.py`). Missing labels are masked per target in losses rather than imputed.

---

## 4. Methods

### 4.1 Baselines

- **Non-deep baseline (`XGBoost`, `train.py` & `notebooks/1.0-model-xgboost.ipynb`):** One multi-output histogram gradient-boosted tree model (`tree_method="hist"`, `multi_strategy="multi_output_tree"`, `num_target=7`: 4 binary logits + 3 grade logits) trained with a custom second-order objective summing masked binary logistic loss and masked grade softmax cross-entropy (gradients and hessians set to `0.0` where label `== -1`). Shared training hyperparameters: `learning_rate=0.05`, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.3`, `num_boost_round=1000`, `early_stopping_rounds=50` on mean validation log-loss, across seeds `42, 43, 44` on `wilcoxon_1000` (primary gene-matched finalist) and `all_16056` (secondary comparison).
- **Simple neural baseline (`Single-task MLP`, `notebooks/2.0-br-mlp-*.ipynb`):** Five separate per-target feedforward networks built on one shared MD-AD funnel template (`1,000 -> 500 -> 100 -> 50 -> 1` binary logit or `3` Grade logits, ReLU activations, dropout `0.1`, He uniform initialization, manual L2 weight decay `k_reg`, Adam optimizer with `batch_size=20`, gradient-norm clipping, patience `20`, no `pos_weight`, trained on observed labels only for that biomarker). On `2026-12-15` (commit `5388fc4`, `docs/decisions.md`), ER was migrated from an earlier custom BatchNorm/`pos_weight` model onto this shared template so all five single-task MLPs form one controlled baseline on `wilcoxon_1000` (Kruskal–Wallis `1,000` for Grade).
- **Deterministic latent baselines (`PCA-64 + probe`, `AE + probe`, `Supervised AE`, `notebooks/3.0` & `3.1`):** Three additional single-seed (`seed=42` test) representation baselines on `var5000`: (i) 64-component training PCA + L2 logistic regression (`PCA-64 + probe`), (ii) deterministic denoising autoencoder (`var5000 -> 256 -> z=64 -> 256 -> var5000`, input mask `0.2`, `dropout=0`, `wd=0.01`, `lr=1e-3`, MSE reconstruction) + L2 linear probe (`ae64`), and (iii) fine-tuned supervised AE initialized from `ae64` with five single linear heads, masked inverse-prevalence loss, `rec_weight=0.1`, `lr=1e-4`, stopped on validation 5-target mean AUC (`3.1_sae_finetuned_test_metrics.csv`).

### 4.2 Deep Model 1: Multi-Task Perceptron (`MultiTaskMLP`)

- **Architecture (`breast_cancer_mlp/modeling/mtl.py`):** Adapted from MD-AD [5], a shared fully-connected ReLU + Dropout trunk (`500 -> 100` for `wilcoxon1000`/`pca500`; `256 -> 100` for `all` 16,056 genes to cap first-layer parameters) feeds five independent `(50 -> 10)` nonlinear branches (`er`, `pgr`, `her2`, `ki67` binary logits; `grade` output head), plus an optional auxiliary `pam50` 5-class head [3]. Because `grade` is ordinal, we systematically compare a 3-class `softmax` output against a 2-logit **CORAL** cumulative ordinal head [9] predicting $P(\text{grade} > 1)$ and $P(\text{grade} > 2)$ via shared weights and ordered biases ($b_0 \ge b_1$ parameterized structurally only through class weights in standard loss, whose violation drives Grade-2 collapse analyzed in §6.5).
- **Why it suits the data & training:** Joint trunk training allows abundant ER/PgR/HER2 labels (`2,353–2,520` training samples) to regularize representations for label-sparse `Ki67` (`1,240` training labels) and correlated `grade`. Models minimize `MultiTaskLoss` — unweighted mean of per-target masked losses ignoring `NaN` (plus `0.5 * CrossEntropy(label_smoothing=0.05)` when `pam50=True`) — with training-only inverse-prevalence `pos_weight = n_neg / n_pos` and balanced multi-class weights `n / (K * count_k)`. Trained with AdamW (`weight_decay=1e-4` on weight matrices only, `0.0` on biases [4], `batch_size=128`, up to `300` epochs), early-stopped (`patience=20`) on 5-target mean validation ROC-AUC across seeds `42, 43, 44` (`train_mtl.py`).

### 4.3 Deep Model 2: Variational Autoencoder (`VAE` + Linear Probes)

- **Difference in kind from `MultiTaskMLP`:** Whereas `MultiTaskMLP` learns deterministic discriminative features tuned end-to-end toward supervision, the VAE learns a stochastic generative latent space $q_\phi(z \mid x) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$ regularized toward $\mathcal{N}(0, I)$ to reconstruct full gene expression profiles, with biomarker classification performed exclusively post-hoc by a linear `LogisticRegression` probe on $\mu$ (`docs/vae_experiment_plan.md`).
- **Architecture and training (`vae.py`, `train_vae.py`):** The encoder reuses the exact same `mlp_block` dimensions (`500 -> 100` or `256 -> 100` for `all`, `dropout=0.3`) into parallel `mu` and `logvar` (clamped to `[-10, 10]`) linear layers (`latent` $\in \{32, 64\}$); a deterministic-dropout (`dropout=0.0`) symmetric decoder mirrors the trunk back to `n_inputs`. Loss is $\mathcal{L} = \frac{1}{2}\sum_j (\hat{x}_j - x_j)^2 + w_{\text{kl}}\,\beta\,\mathrm{KL}(q(z|x)\,\|\,\mathcal{N}(0, I)) + \lambda\,n_{\text{inputs}}\,\mathcal{L}_{\text{task}}(\mu)$, where $w_{\text{kl}}$ ramps linearly from `0` to `1` over a 50-epoch KL warmup before early-stopping `patience=20` activates (`max_epochs=300`, `AdamW`, `lr=1e-3`, `weight_decay=1e-5`, `grad_clip=5.0`, `batch_size=128`). Three VAE arms and one linear control share identical training-fit probes (`StandardScaler` + L2 `LogisticRegression`, $C \in \{0.01, 0.1, 1.0, 10.0\}$ chosen per target on validation):
  - **Arm A (`VAE + probe`, $\lambda = 0$):** Pure unsupervised VAE stopped on validation $\text{recon} + \beta\cdot\mathrm{KL}$.
  - **Arm B (`Supervised VAE (mtl-mlp head) + probe`, $\lambda = 1$):** Adds `MultiTaskMLP` `(50, 10)` `softmax` heads reading $\mu$ (heads used only for joint loss and validation-AUC early stopping, *not* test prediction).
  - **Arm Blinear (`Supervised VAE (linear heads) + probe`, $\lambda = 1$):** Replaces `(50, 10)` heads with single linear layers on $\mu$ (`heads=()`, added after first test run per `docs/vae_experiment_plan.md` Deviations to isolate head nonlinearity).
  - **Arm C (`PCA control`):** Deterministic `PCA(n_components=latent)` fit on training split with identical linear probes.

### 4.4 Deep Model 3: TabPFN-Wide (`wide-v2-5k`)

- **Difference in kind:** TabPFN-Wide (`wide-v2-5k`, [7]) is a pretrained 12-layer (~7M-parameter) in-context learning transformer built for high-dimensional omics tables. No gradient descent occurs on SCAN-B data; weights remain completely frozen, and labeled `GSE96058` training tumors serve as the prompt/context sequence in one forward pass per biomarker (`tabpfn_wide.py`).
- **Inference & seed protocol:** Each biomarker runs an independent model (`n_estimators=1`, `features_per_group=1` so every gene receives one token, enabling gene-sample attention) using only training tumors with observed labels for that biomarker (`2,458` ER, `2,353` PgR, `2,520` HER2, `1,240` Ki67, `2,570` Grade; zero imputation). TabPFN's internal per-gene quantile transformer is fit strictly on the training context, so no validation or test statistics leak in. Seeds `42, 43, 44` pass `random_state` to TabPFN preprocessing and therefore quantify inference randomization variance rather than weight initialization spread (`docs/decisions.md`).

### 4.5 Model Selection and Tuning

All tuning used GSE96058 validation (`n = 655`) exclusively, ranked by 3-seed mean 5-target ROC-AUC (`evaluate_biomarkers()`). **Table 2** summarizes every search grid, selection rule, and frozen configuration promoted to GSE81538.

| Model Family | Search Space & Method | Validation Metric | Selected Finalist Config(s) on GSE96058 Val |
| --- | --- | --- | --- |
| **XGBoost** (`1.0-model-xgboost`) | `ranking in {wilcoxon, variance} x n_genes in {100,500,1000,2000,5000,10000}` + `all` (`16,056`), 3 seeds (`1.0_gene_sweep_results.csv`) | Mean 5-target val ROC-AUC (`n_genes x ranking`) | `wilcoxon_1000` (`0.9049 ± 0.0023`); also tracked `all_16056` (`0.9047`) |
| **Single-task MLP** (`2.0-br-mlp-*`) | Per-target grid `grad_clip in {0.01, 0.1} x k_reg in {1e-5, 1e-3} x lr in {1e-4, 1e-3}` (`8` configs x 3 seeds per target = `120` runs) | Per-target 3-seed mean val ROC-AUC | `lr=1e-3` all 5; `k_reg=1e-3` (ER, PgR, HER2, Ki67) / `1e-5` (Grade); `clip=0.1` (`0.01` HER2); mean val AUC `0.8995 ± 0.0019` |
| **AE / SAE / PCA-64** (`3.0` / `3.1`) | AE grid (`latent`, `hidden`, `mask`, `wd`, `n_genes`; top-3 repeated 3 seeds); SAE grid (`rec in {0, 0.1, 1} x hidden x z x dropout`, plus `stop=auc`, `lr=1e-4`, `init=ae64`) | AE: 6-target linear probe ROC-AUC; SAE: 5-target val ROC-AUC | `PCA-64` (`0.9083` 6-target); `ae64` (`hidden=256, z=64, mask=0.2, wd=0.01`); SAE (`init=ae64, rec=0.1, lr=1e-4, stop=auc`: `0.8960 ± 0.0012`) |
| **MTL MLP** (`sweep_mtl.py`) | Factorial grid: `features (6) x grade_head (2) x pam50 (2) x dropout (2) x lr (2)` = `96` configs x 3 seeds (`288` runs) | 5-target 3-seed mean val ROC-AUC | Primary (`wilcoxon_1000`-matched): `wilcoxon1000_ordinal_do0.1_lr0.001` (`0.8943 ± 0.0013`); full-gene finalist: `all_softmax_do0.3_lr0.001` (`0.8934 ± 0.0037`); `all_sw_ordinal_do0.3_lr0.001` (`0.8939 ± 0.0018`) |
| **VAE + probe** (`sweep_vae.py`) | `features (6) x latent {32,64} x beta {0.1,1.0} x arm {A,B,Blinear}` x 3 seeds = `324` VAE runs + `12` deterministic `Arm C` PCA runs | Mean 5-target probe val ROC-AUC per `(arm, features)` | 18 finalists + matched `Arm C`; `wilcoxon1000`: Arm A `z=32, beta=1.0` (`0.8899`), Arm B `z=32, beta=1.0` (`0.8935`), Arm Blinear `z=64, beta=1.0` (`0.8928`) |
| **TabPFN-Wide** (`tabpfn_wide.py`) | Validated `wilcoxon1000` (`0.9085 ± 0.0016`) vs `wilcoxon1000_sw` (`0.9086 ± 0.0006`), `wide-v2-5k`, `3` seeds (`decisions.md`) | 5-target 3-seed mean val ROC-AUC | Frozen `wide-v2-5k` on `wilcoxon1000` (plain, matches gene set with XGBoost & MLPs; `v2` checkpoint comparison unrun) |

**Table 2.** Validation hyperparameter search spaces, selection criteria, and frozen finalists promoted to GSE81538.

---

## 5. Experiments and Results

### 5.1 Evaluation Protocol

Every model is scored with the exact target-level definitions in `compare_test_all_models.py` (`evaluate_biomarkers()`): binary targets (`ER`, `PgR`, `HER2`, `Ki67`) use ROC-AUC, average precision (`PR-AUC`), and thresholded balanced accuracy, macro-F1, sensitivity, and specificity at cutoff `0.5`; three-class `Grade` uses macro one-vs-rest ROC-AUC/PR-AUC and `argmax` hard classification (so Grade sensitivity equals balanced accuracy, and Grade specificity equals mean one-vs-rest specificity). The primary summary score is the unweighted mean across the five targets. Validation results report mean ± sample SD across seeds `42, 43, 44`; held-out GSE81538 test results (`n = 405`) quantify tumor-sampling uncertainty via **2,000 paired percentile bootstrap resamples** (`compare_test_all_models.py`), averaging metrics over seeds inside each bootstrap draw on identical resampled tumor indices so paired differences ($\Delta$, 95% CI excluding 0) isolate true model gaps rather than overlapping per-model error bars. Separate AE/SAE/PCA-64 models (`3.0`/`3.1`) saved 1-seed (`seed=42`) summary metrics without per-tumor predictions and therefore appear as point estimates without CIs or paired tests.

### 5.2 Main Results

**Table 3** presents the complete held-out GSE81538 benchmark (`n = 405`) alongside **Figure 4** (`model_comparison_test_auc.png`), **Figure 5** (`model_comparison_test_vs_xgboost.png`), **Figure 6** (`all_test_comparison.png`), and **Figure 7** (`mtl_pr_curves.png`). All predictions strictly reproduce saved per-model test CSVs (`compare_test_all_models.py` assertion tolerance `<= 5e-4`).

| Model | Input | Seeds | ROC-AUC [95% CI] | PR-AUC [95% CI] | Balanced Acc [95% CI] | Macro-F1 [95% CI] | Sensitivity [95% CI] | Specificity [95% CI] |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| **TabPFN-Wide** (`wide-v2-5k`) | `wilcoxon1000` | 3 | **0.939** [0.925, 0.951] | 0.898 [0.882, 0.915] | 0.790 [0.770, 0.809] | 0.795 [0.774, 0.815] | 0.861 [0.840, 0.881] | 0.770 [0.741, 0.800] |
| **XGBoost** | `wilcoxon1000` | 3 | **0.939** [0.926, 0.950] | **0.900** [0.884, 0.916] | 0.781 [0.761, 0.800] | 0.784 [0.763, 0.804] | 0.865 [0.846, 0.884] | 0.750 [0.719, 0.781] |
| **PCA-64 + probe** | `var5000` | 1 | 0.935 (no CI) | — | **0.839** (no CI) | **0.817** (no CI) | 0.879 (no CI) | — |
| **Supervised AE** (fine-tuned) | `var5000` | 1 | 0.935 (no CI) | — | 0.830 (no CI) | 0.816 (no CI) | 0.855 (no CI) | — |
| **AE + probe** | `var5000` | 1 | 0.934 (no CI) | — | 0.836 (no CI) | 0.810 (no CI) | **0.883** (no CI) | — |
| **VAE + probe** (Arm A) | `wilcoxon1000` | 3 | 0.923 [0.909, 0.937] | 0.876 [0.858, 0.895] | 0.809 [0.790, 0.826] | 0.782 [0.761, 0.800] | 0.866 [0.848, 0.884] | 0.791 [0.768, 0.814] |
| **MTL MLP** (`all_softmax`) *ref* | `all` (`16,056`) | 3 | 0.920 [0.905, 0.934] | 0.882 [0.863, 0.900] | 0.829 [0.811, 0.846] | 0.825 [0.807, 0.841] | 0.841 [0.821, 0.863] | **0.854** [0.832, 0.876] |
| **Single-task MLP** (MD-AD) | `wilcoxon1000` | 3 | 0.919 [0.904, 0.934] | 0.874 [0.856, 0.892] | 0.764 [0.745, 0.782] | 0.770 [0.750, 0.787] | 0.854 [0.833, 0.874] | 0.720 [0.692, 0.746] |
| **MTL MLP** (`wilcoxon1000_ordinal`) | `wilcoxon1000` | 3 | 0.910 [0.893, 0.925] | 0.873 [0.853, 0.892] | 0.814 [0.795, 0.831] | 0.769 [0.750, 0.787] | 0.827 [0.805, 0.848] | 0.834 [0.808, 0.858] |
| **Supervised VAE** (`mtl-mlp`, Arm B) | `wilcoxon1000` | 3 | 0.900 [0.883, 0.915] | 0.854 [0.832, 0.875] | 0.801 [0.781, 0.819] | 0.808 [0.788, 0.826] | 0.825 [0.801, 0.847] | 0.822 [0.795, 0.847] |
| **Supervised VAE** (`linear`, Arm Blinear) | `wilcoxon1000` | 3 | 0.894 [0.877, 0.910] | 0.852 [0.831, 0.873] | 0.787 [0.767, 0.807] | 0.800 [0.781, 0.819] | 0.821 [0.796, 0.843] | 0.801 [0.773, 0.828] |

**Table 3.** Held-out test performance (GSE81538, `n = 405`, 5-biomarker mean) from `reports/all_test_comparison.csv`, `reports/test_comparison_table.md`, and `reports/mtl_test_input_metrics.csv`. Note: `MTL all_softmax` (`16,056` genes) is included as the full-gene MTL reference (`3`-seed SD `0.004` on ROC-AUC in `mtl_test_summary.csv`; ensemble OVR Grade `1/2/3` and binary PR-AUC range `0.615–0.996` in **Figure 7**); `—` for separate `var5000` models denotes unlogged PR-AUC and Grade specificity in notebooks `3.0`/`3.1`.

![Held-out test ROC-AUC dot plot across core comparators](figures/model_comparison_test_auc.png)

**Figure 4.** Held-out GSE81538 ROC-AUC (`n = 405`) by biomarker and 5-target mean across Wilcoxon-1,000 comparators with 95% paired bootstrap CIs (`reports/figures/model_comparison_test_auc.png`).

![Paired bootstrap ROC-AUC differences minus XGBoost](figures/model_comparison_test_vs_xgboost.png)

**Figure 5.** Paired bootstrap ROC-AUC differences ($\text{Model} - \text{XGBoost}$) on identical test resamples; filled markers denote 95% CIs excluding `0` (`reports/figures/model_comparison_test_vs_xgboost.png`).

![Held-out test comparison bar chart across all 10 model variants](figures/all_test_comparison.png)

**Figure 6.** Per-biomarker test performance across all five metrics for all 10 compared models (`reports/figures/all_test_comparison.png`).

![Held-out test Precision-Recall curves across binary biomarkers and Grade OVR](figures/mtl_pr_curves.png)

**Figure 7.** Held-out test Precision-Recall curves (3-seed probability ensembles) for binary biomarkers and Grade `1/2/3` one-vs-rest (`reports/figures/mtl_pr_curves.png`).

**Which differences exceed the uncertainty (paired 2,000-resample bootstrap on `wilcoxon1000`):**

- **Top tier (`TabPFN-Wide` vs. `XGBoost`):** Completely indistinguishable within test-set uncertainty (`0.939` vs. `0.939`, paired ROC-AUC difference `+0.000`, 95% CI `[-0.004, +0.004]`), with balanced accuracy (`+0.009`) and PR-AUC (`-0.002`) differences also close across receptors while both lead on HER2 (`0.969`, `0.968`), PgR (`0.964`, `0.962`), and Ki67 (`0.911`, `0.909`). Neither deep model family beats gradient boosting on 5-target mean ROC-AUC: tabular decision trees and in-context self-attention remain stronger on axis-aligned single-gene cutoffs (`ERBB2`, `PGR`, `MKI67`) at moderate (`n = 1,240–2,618`) sample sizes than dense MLPs.
- **Significant ROC-AUC gaps vs. XGBoost (`95% CI` excludes `0`):** XGBoost outperforms unsupervised `VAE + probe` (`+0.016 [+0.010, +0.022]`), `Single-task MLP` (`+0.020 [+0.013, +0.027]`), `MTL MLP wilcoxon1000` (`+0.029 [+0.020, +0.039]`), `Supervised VAE Arm B` (`+0.039 [+0.029, +0.050]`), and `Supervised VAE Arm Blinear` (`+0.045 [+0.034, +0.057]`). `VAE + probe (Arm A)` significantly outperforms `MTL MLP wilcoxon1000` (`+0.013 [+0.004, +0.024]`), `Arm B` (`+0.023 [+0.012, +0.036]`), and `Arm Blinear` (`+0.029 [+0.018, +0.043]`). By contrast, `Single-task MLP` vs. `VAE + probe` crosses zero (`-0.004 [-0.010, +0.002]`), as does `Arm B` vs. `Arm Blinear` (`+0.006 [-0.000, +0.013]`).
- **Inverted ranking at the `0.5` operating point:** At threshold `0.5`, `MTL MLP wilcoxon1000` leads all bootstrapped models in **balanced accuracy (`0.814 [0.795, 0.831]`)** and **specificity (`0.834 [0.808, 0.858]`)** — beating XGBoost (`0.781` balanced accuracy, `0.750` specificity) and Single-task MLP (`0.764` / `0.720`) because training-split `pos_weight` calibration prevents defaulting imbalanced receptors/Ki67 toward majority predictions. Similarly, on `var5000`, `PCA-64 + probe` (`0.935` ROC-AUC, `0.839` balanced accuracy, `0.817` macro-F1), `AE + probe`, and `Supervised AE` match or exceed deep neural architectures (`seed=42`, no CI).

### 5.3 Training Curves

**Figure 8**, **Figure 9**, **Figure 10**, and **Figure 11** illustrate optimization behavior across the single-task MLP and autoencoder/VAE families (note: per-epoch MTL and VAE `history.csv` files were logged locally during sweeps in `models/{mtl,vae}/`, while standalone summary training-curve PNGs were saved for notebooks `2.0`, `3.0`, and `3.1`):

- **Single-task MLPs (`Figure 8`):** Reproducible across all five targets (`2.0_mlp_*_learning_curves.png`), cross-entropy drops rapidly in epochs `1–6` with occasional mini-batch validation spikes (e.g., `er` seeds 42/43/44 peaking at epochs `14`, `7`, and `11` under small batch size `20` and gradient clip `0.1`), after which validation loss plateaus or slowly climbs while `best_epoch` checkpointing prevents overfitting.
- **MTL MLP convergence (`mtl_sweep_results.csv`):** With `lr = 1e-3`, finalists converge quickly without overtraining (`wilcoxon1000_ordinal_do0.1_lr0.001` best epochs `11, 20, 17`, mean `16.0`; `all_softmax_do0.3_lr0.001` best epochs `16, 15, 34`, mean `21.7`; `all_sw_ordinal` mean `36.0`), whereas `lr = 1e-4` extends convergence smoothly (`wilcoxon1000_softmax_do0.1_lr0.0001` best epochs `55, 55, 56`, mean `55.3`).
- **Autoencoder and VAE convergence (`Figures 9–11` & `vae_sweep_results.csv`):** Unsupervised reconstruction models converge smoothly without overfitting (**Figure 9**, `ae64` best epochs `87, 90, 135`, val $R^2 \approx 0.571–0.572$; `VAE-A wilcoxon1000` best epochs `107, 94, 104`, val $R^2 = 0.627–0.630$ after the 50-epoch KL warmup). By contrast, supervised bottleneck training from random weights (**Figure 10**, `lr = 1e-3`) immediately drives training biomarker loss near `0` while validation task loss climbs monotonically after epoch `1` (`best_epoch = 0–1`). Lowering learning rate to `1e-4` and initializing from `ae64` (**Figure 11**) stabilizes adaptation until epoch `~42–50`, and in `VAE-B`/`VAE-Blinear` the 50-epoch KL warmup holds regularization active through epochs `50–72` (`best_epoch` `50–72` on `wilcoxon1000`, val $R^2 = 0.495–0.520$).

![Single-task ER MLP learning curves across three seeds](figures/2.0_mlp_er_learning_curves.png)

**Figure 8.** Single-task ER MLP training and validation cross-entropy loss across seeds `42, 43, 44` (`reports/figures/2.0_mlp_er_learning_curves.png`; dashed lines mark early-stopped `best_epoch` `14, 7, 11`).

![Unsupervised denoising autoencoder reconstruction learning curve](figures/3.0_ae_learning_curves.png)

**Figure 9.** Unsupervised denoising autoencoder (`ae64`, `var5000`) MSE reconstruction loss on training vs. validation splits (`reports/figures/3.0_ae_learning_curves.png`, `best_epoch = 87`).

![Supervised autoencoder from random initialization showing immediate task overfitting](figures/3.1_sae_learning_curves.png)

**Figure 10.** Supervised autoencoder trained from random initialization (`lr = 0.001`), showing immediate divergence of validation biomarker loss after epoch `1` (`reports/figures/3.1_sae_learning_curves.png`).

![Fine-tuned supervised autoencoder initialized from ae64](figures/3.1_sae_finetune_learning_curves.png)

**Figure 11.** Fine-tuned supervised autoencoder initialized from `ae64` with `lr = 0.0001` and `rec_weight = 0.1` (`reports/figures/3.1_sae_finetune_learning_curves.png`), stabilizing validation loss through epoch `42`.

### 5.4 Ablation

We ran controlled one-factor-at-a-time ablations within each deep model family on GSE96058 validation (and corresponding VAE test finalists), holding all other settings fixed (**Table 4**, **Figure 12**, **Figure 13**):

| Model Family | Varied Factor | Compared Levels (holding context fixed) | Validation 5-Target ROC-AUC ± SD | Key Effect / Finding |
| --- | --- | --- | --- | --- |
| **MTL MLP** (`mtl_ablations.csv`) | **Input representation** | `all` vs. `wilcoxon1000` vs. `pca500` (`softmax, do=0.3, lr=1e-3`) | `0.8934 ± 0.0037` vs. `0.8920 ± 0.0003` vs. **`0.8881 ± 0.0005`** | `all` and `wilcoxon1000` tie within seed noise; `pca500` trails (`-0.0053`) |
| **MTL MLP** (`mtl_ablations.csv`) | **Sample-wise norm (`_sw`)** | Plain per-gene z-score vs. `_sw` (`all, softmax, do=0.3, lr=1e-3`) | `0.8934 ± 0.0037` vs. `0.8905 ± 0.0022` (96-grid marginal `+0.0007`) | Slightly hurts `all softmax` (`-0.0028`); near zero across full grid |
| **MTL MLP** (`mtl_ablations.csv`) | **Grade output head** | `ordinal` (CORAL) vs. `softmax` (matched 96-config grid, `48` pairs) | `0.8895 ± 0.0028` vs. `0.8888 ± 0.0025` (**Grade F1 `0.4049` vs. `0.6520`**) | Negligible ROC-AUC gap, but `softmax` resolves CORAL Grade-2 collapse (`+0.247` Grade F1) |
| **MTL MLP** | **Auxiliary `PAM50` head** | `pam50=False` vs. `pam50=True` (`all, softmax, do=0.3, lr=1e-3`) | `0.8934 ± 0.0037` vs. `0.8896 ± 0.0018` | Auxiliary subtype supervision slightly hurts (`-0.0037`); trunk already linearly encodes PAM50 |
| **VAE + probe** (`vae_sweep_summary.csv` & `vae_test_results.csv`) | **Supervision arm (`lambda`)** | `Arm A (unsupervised)` vs. `Arm B (MTL head)` vs. `Arm Blinear` on `wilcoxon1000` | Val: `0.8899` vs. `0.8935` vs. `0.8928` → **Test: `0.9234` vs. `0.9002` vs. `0.8940`** | Supervision slightly lifts validation AUC (`+0.004`), then degrades held-out test AUC (`-0.023` / `-0.029`, CI excludes `0`) |
| **VAE + probe** | **Input selection vs. PCA (`Arm C`)** | `wilcoxon1000` vs. `var5000` vs. `all` vs. `pca500` (`Arm A`); vs. `PCA-32/64` | Test `Arm A`: `0.9234` (`wilcoxon1000`), `0.9217` (`var5000`), `0.9186` (`all`), `0.9129` (`pca500`) | Variance `5,000` matches supervised `wilcoxon1000` on `Arm A`, and boosts `Arm B` (`0.9225` vs. `0.9002`); `PCA-32` (`wilcoxon1000`) beats `VAE-A` by `+0.0136` |
| **Separate AE/SAE** (`3.1_sae_experiments.csv`) | **Pretraining & `rec_weight`** | Random init (`lr=1e-3`, `rec=0.1`) vs. `rec=0` vs. `init=ae64, rec=0.1, lr=1e-4` | Val AUC `0.8943` (random `stop=auc`) / `0.8846` (`rec=0`) vs. `0.8960 ± 0.0012` (`init=ae64`) | Unsupervised `ae64` pretraining + reconstruction regularizer improves val AUC and prevents immediate overfitting |
| **TabPFN-Wide** (`decisions.md`) | **Sample-wise norm (`_sw`)** | `wilcoxon1000` vs. `wilcoxon1000_sw` (`wide-v2-5k`, 3 seeds) | `0.9085 ± 0.0016` vs. `0.9086 ± 0.0006` | Indistinguishable inside seed inference spread (`Δ = +0.0001`) |

**Table 4.** Controlled one-factor ablations across Multi-Task MLP, VAE/SAE, and TabPFN-Wide (`reports/mtl_ablations.csv`, `reports/vae_sweep_summary.csv`, `reports/3.1_sae_experiments.csv`, `reports/4.0_tabpfn_*_val.csv`). Note: for TabPFN-Wide, whole-transcriptome `all` (`16,056`) was omitted due to ~20 GB activation budget and `wide-v2-5k` vs. base `v2` checkpoint comparison remains unrun (`--group tabpfn`).

![Controlled MultiTaskMLP validation ablations across factorial sweep](figures/mtl_ablations.png)

**Figure 12.** Controlled Multi-Task MLP one-factor validation ablations (`all` vs. `wilcoxon1000` vs. `pca500`, `± _sw`) and matched 96-config marginal design effects (`reports/figures/mtl_ablations.png`).

![VAE finalists vs PCA controls and MTL MLP across six inputs on held-out test](figures/vae_test_overview.png)

**Figure 13.** Held-out GSE81538 test ROC-AUC and balanced accuracy across all six inputs for VAE Arm A, Arm B, Arm Blinear, matching PCA controls (`Arm C`), and the `MTL wilcoxon1000` CI band (`reports/figures/vae_test_overview.png`).

### 5.5 Distribution Shift

**Table 5** and **Figure 14** compare GSE96058 validation (`n = 655`) directly against held-out GSE81538 (`n = 405`) for every bootstrapped model family, complemented by VAE latent t-SNE embeddings in **Figure 15** and **Figure 16** (`vae_tsne_wilcoxon1000.png`, `vae_tsne_var5000.png`).

| Model | Val ROC-AUC | Test ROC-AUC | Shift (ROC-AUC) | Val Bal Acc | Test Bal Acc | Shift (Bal Acc) | Ki67 Shift (AUC / Bal Acc) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **TabPFN-Wide** (`wilcoxon1000`) | 0.9085 | 0.9393 | **+0.0307** | 0.7947 | 0.7898 | `-0.0049` | `+0.0724` / `-0.0662` |
| **XGBoost** (`wilcoxon_1000`) | 0.9049 | 0.9393 | **+0.0343** | 0.7923 | 0.7808 | `-0.0115` | `+0.0757` / `-0.0690` |
| **VAE + probe** (`Arm A, wilcoxon1000`) | 0.8899 | 0.9234 | **+0.0335** | 0.8208 | 0.8089 | `-0.0119` | `+0.0707` / `-0.0715` |
| **MTL** (`all_softmax_do0.3_lr0.001`) | 0.8934 | 0.9201 | **+0.0268** | 0.8159 | **0.8287** | **+0.0128** | `+0.0492` / `+0.0034` |
| **Single-task MLP** (`wilcoxon_1000`) | 0.8995 | 0.9195 | +0.0200 | 0.7839 | 0.7639 | `-0.0201` | `+0.0343` / `-0.0704` |
| **MTL** (`all_sw_ordinal_do0.3_lr0.001`) | 0.8939 | 0.9119 | +0.0180 | 0.8045 | 0.8023 | `-0.0021` | — |
| **MTL** (`wilcoxon1000_ordinal_do0.1_lr0.001`) | 0.8943 | 0.9100 | +0.0157 | 0.8123 | 0.8141 | +0.0018 | `-0.0005` / `-0.0094` |
| **Supervised VAE** (`Arm B, wilcoxon1000`) | 0.8935 | 0.9002 | +0.0066 | 0.8100 | 0.8011 | `-0.0089` | **`-0.0200`** / `-0.0373` |
| **Supervised VAE** (`Arm Blinear, wilcoxon1000`) | 0.8928 | 0.8940 | +0.0012 | 0.8072 | 0.7871 | `-0.0201` | `-0.0021` / `-0.0271` |

**Table 5.** Cohort distribution shift from GSE96058 validation (`n = 655`) to GSE81538 held-out test (`n = 405`) from `reports/mtl_val_vs_test_shift.csv`.

![Validation vs held-out test shift in mean ROC-AUC and balanced accuracy](figures/mtl_val_vs_test_shift.png)

**Figure 14.** GSE96058 validation vs. GSE81538 held-out test 5-target mean ROC-AUC and balanced accuracy across models (`reports/figures/mtl_val_vs_test_shift.png`).

- **Why ROC-AUC rises across cohorts while operating-point accuracy drops:** Contrary to a uniform degradation under shift, **rank discrimination (ROC-AUC) improves `+0.016` to `+0.034` on GSE81538** for XGBoost, TabPFN-Wide, `VAE-A`, `MTL all_softmax`, and Single-task MLP — led by `Ki67` (`+0.071` to `+0.076` for XGBoost, TabPFN, `VAE-A`) and `PgR` (`+0.030` to `+0.036`) — because GSE81538's three-pathologist consensus labels (`>20%` Ki67, `>0` PgR) carry lower annotation noise than routine clinical pathology in GSE96058 (§3). The telling exception is **Supervised VAE Arms B/Blinear**, which gain nearly nothing (`+0.0066` / `+0.0012`) and drop on `Ki67` (`-0.0200` on Arm B), revealing that joint KL + supervised task regularization overfits cohort-specific GSE96058 labeling structure rather than cleaner biological axes.
- **Balanced accuracy and specificity drop at fixed `0.5` cutoffs:** Under cohort/protocol shift (`RNAlater` -> `fresh-frozen`, routine -> consensus prevalence/cutoffs), uncalibrated `0.5` probability cutoffs lose `-0.005` to `-0.020` mean balanced accuracy across TabPFN-Wide, XGBoost, `VAE-A/B/Blinear`, and Single-task MLP (`Single-task MLP -0.0201`, `XGBoost -0.0115`), driven cleanly by **Ki67 specificity collapse** (balanced accuracy drops `-0.066` to `-0.072`; test Ki67 specificity falls to `0.400–0.433` for XGBoost/TabPFN/Single-task MLP/`VAE-A` because models trained on higher routine Ki67+ rates over-call GSE81538 `11–20%` cases, see §6.5) and `ER` specificity/balanced-accuracy drops (`-0.034` to `-0.058`) under reduced `ER+` prevalence (`80%` vs `92%` in GSE96058).
- **Latent cohort separability (`latent_analysis_vae.py`, Figures 15–16):** Five-fold cross-validated logistic regression predicting cohort (`GSE96058` vs. `GSE81538`) from embeddings achieves near-ceiling separation on supervised-gene `wilcoxon1000` (`0.919–0.937` cohort AUC for VAEs, `0.990` for PCA-64; **Figure 15**), whereas variance-selected inputs (`var1000` `0.659–0.708`, `var5000` `0.717–0.778`; **Figure 16**) visibly mix cohorts inside biological PAM50 and ER clusters — explaining why `VAE-B` reaches `0.9225` test ROC-AUC on `var5000` vs. `0.9002` on `wilcoxon1000`.

![t-SNE of wilcoxon1000 VAE and PCA latent spaces](figures/vae_tsne_wilcoxon1000.png)

**Figure 15.** Latent t-SNE (`wilcoxon1000`) colored by cohort (`GSE96058` vs. `GSE81538`), PAM50 subtype, and ER status (`reports/figures/vae_tsne_wilcoxon1000.png`), showing high cohort separability (`0.92–0.99`).

![t-SNE of var5000 VAE and PCA latent spaces showing cohort mixing](figures/vae_tsne_var5000.png)

**Figure 16.** Latent t-SNE (`var5000`, `reports/figures/vae_tsne_var5000.png`), showing reduced VAE cohort separability (`0.72–0.78`) while preserving biological subtype and ER separation.

---

## 6. Interpretability and Error Analysis

### 6.1 Expectations

Expectations were pre-registered in `docs/interpretability_plan.md` (**commit `7db2e63`**, dated `2026-12-01`, prior to any confirmatory MTL runs). We hypothesized that models would rely on distributed expression while ranking canonical clinical drivers highly (`ESR1`, `GATA3`, `FOXA1` for ER; `PGR`, `ESR1` for PgR; `ERBB2`, `GRB7`, `STARD3`, `PGAP3` on the `17q12` HER2 amplicon for HER2; `MKI67`, `TOP2A`, `BIRC5` and cell-cycle programs for Ki67 and Grade), that mapping `pca500` back through linear PCA projections and adding `_sw` normalization would recover the same markers, and that potential shortcuts would surface through cohort/preservation PCs or cutoff sensitivity. Following the plan, interpretability settings were debugged on `GSE96058` validation first before a single frozen evaluation on `GSE81538` (`--mode test --confirm-freeze`); explanatory attribution methods are documented explicitly by family (Integrated Gradients + linear probes + sanity checks completed for `MultiTaskMLP`; TreeSHAP completed for `XGBoost`; `TabPFN-Wide` permutation importance / label attention and `VAE` IG were pre-specified in `docs/interpretability_plan.md` / `vae_experiment_plan.md` and remain unexecuted in code as noted below).

### 6.2 Input-Level Explanations

For differentiable `MultiTaskMLP` (`gene_analysis_mtl.py`), we applied **Integrated Gradients (IG)** [8] (50 Riemann steps from the training-set mean-expression baseline to each tumor's profile, mapping `pca500` through frozen `StandardScaler` + `PCA` back into `16,056`-gene space). IG satisfies the completeness axiom accurately on both cohorts (`median |sum(IG) - Δlogit|`: `0.009–0.023` on validation, `0.009–0.025` on test). For `XGBoost`, exact `TreeSHAP` was computed across `wilcoxon_1000` (**Table 6**, **Figure 17**, `1.0_shap_top_genes_wilcoxon_1000.png`).

| Target | Pre-registered Marker (`7db2e63`) | MTL `all_softmax` Rank (Val / Test, out of `16,056`) | `_sw` IG Rank / Base-vs-`_sw` $\rho$ (Test) | XGBoost Top SHAP Driver & Direction (`wilcoxon_1000`) |
| --- | --- | --- | --- | --- |
| **ER** | `ESR1` (`GATA3`, `FOXA1`) | **#3** val (`GATA3 #41, FOXA1 #56`) / **#219** test (`#2` exploratory all-cohort) | `#145` / $\rho = 0.735$ (`0.855` val) | `PGR` (#1, `+0.93`), `ESR1` (#2, `+0.90`), `CBX2` (#3, `-0.84`) |
| **PgR** | `PGR` (`ESR1`) | **#1** val (`ESR1 #11`) / **#4** test (`ESR1 #68`) | `#4` / $\rho = 0.742$ (`0.827` val) | `PGR` (#1, `+0.93`), `ESR1` (#2, `+0.91`), `SUSD3` (#3, `+0.92`) |
| **HER2** | `ERBB2`, `GRB7`, `STARD3`, `PGAP3` | **#2, #3, #4, #5** val / **#2, #3, #4, #5** test | `#4` / $\rho = 0.855$ (`0.887` val) | `ERBB2` (#1, `+0.92`), `STARD3` (#2, `+0.90`), `GRB7` (#3, `+0.91`), `PGAP3` (#4, `+0.91`) |
| **Ki67** | `MKI67` (`TOP2A`, `BIRC5`) | **#4** val (`#82, #233`) / **#31** test (`#160, #331`) | `#26` / $\rho = 0.884$ (`0.891` val) | `MYBL2` (#1, `+0.88`), `PGR` (#2, `-0.89`), `CBX2` (#3, `+0.87`), `TROAP` (#4, `+0.69`) |
| **Grade** | `MKI67` (`TOP2A`, `BIRC5`) | **#14** val (`#83, #232`) / **#28** test (`#74, #221`) | `#37` / $\rho = 0.846$ (`0.867` val) | `MYBL2` (#1, `+0.90`), `CBX2` (#2, `+0.87`), `PGR` (#3, `-0.90`), `ESR1` (#4, `-0.90`) |

**Table 6.** Input-level marker ranks for `MultiTaskMLP` IG (`all_softmax_do0.3_lr0.001`, `reports/mtl_confirmatory_marker_ranks_{val,test}_all.csv`, `mtl_sw_comparison_*.csv`) and `XGBoost` SHAP (`reports/1.0_shap_importance_wilcoxon_1000.csv`).

- **Biological coherence and `_sw` consistency:** Both `MultiTaskMLP` IG and `XGBoost` SHAP prioritize the expected biological pathways without relying on single-gene memorization — GSEA (`reports/mtl_gsea_results_all.csv`) recovers `Hallmark Estrogen Response Early/Late`, `G2-M Checkpoint`, and `E2F Targets` at `FDR q = 0.000`, and `ERBB2/GRB7/STARD3/PGAP3` occupy ranks `#2–5` on both validation and held-out test. Adding sample-wise normalization (`_sw`) preserves attribution rankings across cohorts ($\rho_{\text{Spearman}} = 0.827–0.891$ on validation, $0.735–0.884$ on test), though **ER shows the clearest cross-cohort attribution displacement**: on GSE81538 test tumors, `ESR1` drops from rank `#3` (val) to `#219` (test) because cohort-shift and translation/splicing genes (`RPS17L`, `SPIN2A`, `SNRPN`, `PGAM4`, §6.5) acquire large `|IG|` on shifted test examples.
- **Clinical disagreement survival validation (`survival_analysis_mtl.py`):** Linking IG-based predictions to 5-fold cross-fitted GSE96058 overall survival (`n = 1,453` endocrine-only patients), patients whom the model calls ER/PgR-negative despite ER/PgR-positive clinical pathology suffer significantly worse overall survival (`wilcoxon1000`: unadjusted $\text{HR} = 2.73$, 95% CI `[1.65, 4.52]`, $p = 9.9 \times 10^{-5}$; `all_softmax`: $\text{HR} = 2.78$, 95% CI `[1.54, 5.03]`, $p = 7.0 \times 10^{-4}$), and discordant Grade-3 predictions carry $\text{HR} = 2.14$ ($p = 2.0 \times 10^{-5}$, adjusted $\text{HR} = 1.70$, $p = 0.013$), confirming genuine transcriptomic signal behind model-pathology disagreements.

![Top XGBoost genes by mean absolute SHAP value on test set](figures/1.0_shap_top_genes_wilcoxon_1000.png)

**Figure 17.** Top 15 predictive genes per biomarker ranked by mean `|TreeSHAP|` on held-out GSE81538 for XGBoost (`wilcoxon_1000`, `reports/figures/1.0_shap_top_genes_wilcoxon_1000.png`).

### 6.3 Representation-Level Analysis

We extracted the frozen 100-dimensional shared-trunk embeddings `z` from all six top validation `MultiTaskMLP` models across seeds `42, 43, 44` (`probe_mtl.py`) and fit training-only `StandardScaler` + L2 `LogisticRegression` ($C = 1.0$) probes (**Table 7**, **Figure 18**).

| MTL Model & Top Validation Setting | 5-Target Probe AUC (vs. MTL AUC) | Probe PR-AUC | Grade Probe Macro-F1 (vs. MTL) | PAM50 Probe AUC (vs. MTL) |
| --- | --- | --- | --- | --- |
| `all` (`all_softmax_do0.3_lr0.001`) | 0.8858 (vs. 0.8900) | 0.8629 | 0.6527 (vs. 0.6319) | **0.9507** (*unsupervised*) |
| `all_sw` (`all_sw_ordinal_do0.3_lr0.001`) | 0.8834 (vs. 0.8917) | 0.8661 | **0.6571** (vs. 0.4887) | **0.9600** (*unsupervised*) |
| `wilcoxon1000` (`wilcoxon1000_ordinal_do0.1_lr0.001`) | 0.8866 (vs. 0.8897) | 0.8682 | **0.6760** (vs. 0.3972) | **0.9686** (*unsupervised*) |
| `wilcoxon1000_sw` (`..._softmax_pam50_do0.3_lr0.001`) | 0.8858 (vs. 0.8908) | 0.8629 | 0.6496 (vs. 0.6323) | **0.9801** (vs. 0.9741) |
| `pca500` (`pca500_ordinal_pam50_do0.3_lr0.001`) | 0.8849 (vs. 0.8893) | 0.8684 | **0.6733** (vs. 0.4066) | **0.9680** (vs. 0.9537) |
| `pca500_sw` (`pca500_sw_ordinal_pam50_do0.3_lr0.001`) | **0.8870** (vs. 0.8917) | **0.8690** | **0.6749** (vs. 0.4955) | **0.9686** (vs. 0.9565) |

**Table 7.** Validation linear probe recoverability on frozen 100-d `MultiTaskMLP` shared-trunk representations `z` (`reports/mtl_probe_summary.csv`).

![Linear probes vs nonlinear MTL heads on validation across six representations](figures/mtl_probe_comparison.png)

**Figure 18.** Validation ROC-AUC of training-fit linear probes on `z` vs. full nonlinear `MultiTaskMLP` heads across all six input representations (`reports/figures/mtl_probe_comparison.png`).

- **Key representation findings:** (1) Linear probes recover almost the entire nonlinear MTL ranking (`0.8834–0.8870` vs. `0.8893–0.8917`), indicating `MultiTaskMLP` organizes biomarkers almost linearly inside `z`; (2) even without a PAM50 training head (`all`, `all_sw`, `wilcoxon1000`), `z` linearly encodes PAM50 subtypes at `0.9507–0.9686` ROC-AUC; (3) linear probes immediately **rescue Grade-2 collapse** in `ordinal` models (`wilcoxon1000` Grade macro-F1 jumps from `0.3972` to `0.6760`), proving Grade-2 representations exist intact inside `z` and fail strictly at the ordinal head; and (4) parallel cohort-separability linear probes on VAE embeddings (`§5.5`) confirm that variance-filtered inputs purge cohort shift (`0.659–0.778` cohort AUC) while keeping biological subtypes separated (**Figure 16**).

### 6.4 Sanity Checks

Using `sanity_checks_mtl.py` on `GSE96058` validation (`n = 655`, `3` seeds across all `6` top inputs), we ran both pre-registered falsification tests (**Table 8**, **Figure 19**):

| Input (`n = 655` Val) | Randomization Signed IG $\rho$ Range | Randomization `|IG|` $\rho$ Range | Top-5% vs. Random $|\Delta \text{logit}|$ Ratio | Max Selective HER2 Top-5% AUC Drop (vs. Rand) |
| --- | --- | --- | --- | --- |
| `all` (`softmax`) | `-0.0089` to `+0.0074` | `-0.0001` to `+0.0176` | `3.12x – 4.61x` | `0.0258` (vs. `0.0001`) |
| `all_sw` (`ordinal`) | `-0.0102` to `+0.0083` | `+0.0020` to `+0.0183` | `2.99x – 5.13x` | `0.0339` (vs. `0.0007`) |
| `wilcoxon1000` (`ordinal`) | `-0.0262` to `+0.0155` | `-0.0290` to `+0.0177` | `1.88x – 3.74x` | **`0.0780`** (vs. `0.0005`) |
| `wilcoxon1000_sw` (`softmax`) | `-0.0236` to `-0.0011` | `+0.0040` to `+0.0219` | `2.19x – 4.14x` | `0.0690` (vs. `0.0009`) |
| `pca500` (`ordinal`) | `-0.0226` to `+0.0268` | `+0.2205` to `+0.2809` *(PCA norm)* | `2.93x – 5.36x` | `0.0528` (vs. `-0.0001`) |
| `pca500_sw` (`ordinal`) | `-0.0278` to `+0.0280` | `+0.2152` to `+0.2795` *(PCA norm)* | `2.97x – 4.64x` | `0.0637` (vs. `0.0006`) |

**Table 8.** Integrated Gradients weight-randomization and top-k gene deletion sanity checks (`reports/mtl_sanity_summary.csv`).

![Integrated Gradients weight randomization and top-k gene deletion sanity checks](figures/mtl_sanity_checks.png)

**Figure 19.** IG weight-randomization correlations/top-5% overlap (left) and top `1% / 5% / 10%` IG gene deletion ROC-AUC drops vs. 10 size-matched random deletions (right) (`reports/figures/mtl_sanity_checks.png`).

- **Did explanations pass?** Yes. Re-initializing all learned weights destroys signed attribution alignment ($\rho_{\text{signed}} \in [-0.0278, +0.0280]$ across all 30 model-target pairs; non-PCA `|IG|` $\rho \in [-0.0290, +0.0219]$, while `pca500` models retain `0.215–0.281` `|IG|` correlation purely from the static frozen PCA loading geometry while signed correlations still collapse to zero). Masking the top 1%, 5%, and 10% IG-ranked genes back to their training mean causes `1.88x–5.36x` larger logit shifts than size-matched random deletions and selective AUC drops on sparse-driver targets like `HER2` (`0.0780` on `wilcoxon1000` at top 5% vs. `0.0005` random), whereas highly co-expressed axes (`ER`, `Ki67`) drop less due to redundant partner substitution (`GATA3`, `FOXA1`, `TOP2A`, `BIRC5`) as anticipated in `docs/interpretability_plan.md`.

### 6.5 Errors

Combining **Figure 20** (`mtl_grade_confusion_matrices.png`), **Figure 21** (`mtl_error_analysis_test_all.png`), and **Table 9** (`mtl_cutoff_error_analysis_test_all.csv`, `mtl_error_summary_test_all.csv`) exposes three concrete mechanisms explaining virtually every failure and linking directly to the distribution-shift behavior in §5.5:

1. **CORAL Ordinal Threshold Inversion (`Grade-2 Collapse`):** Across every `wilcoxon1000_ordinal` seed (`42, 43, 44`) and `all_sw_ordinal` seeds `42, 44`, `MultiTaskMLP` predicts **`0` Grade-2 tumors** (`0%` Grade-2 recall on test in **Figure 20**; Grade macro-F1 `0.412`). Inspection of the CORAL layer biases (`mtl_grade_collapse_val_check.csv`) confirms the exact algebraic cause: because the independent `MultiTaskLoss` heads leave $b_0 \ge b_1$ unconstrained, $b_0 - b_1$ falls below $2\ln 2 = 1.3863$ (`0.65–0.89` for `wilcoxon1000_ordinal`), making $P(y = 2) = \sigma(z + b_0) - \sigma(z + b_1)$ mathematically smaller than $\max(P(y=1), P(y=3))$ for every input `z`. As the linear probe in §6.3 predicted (`0.676` Grade macro-F1), switching to `softmax` (`all_softmax`) restores Grade-2 predictions (`65.3%` test Grade-2 recall, `0.676` test macro-F1). Notably, even healthy models (`XGBoost`, `TabPFN-Wide`, `Single-task MLP`) misclassify `71–86%` of sparse `Grade 1` (`n = 48`) into `Grade 2`, whereas extreme `Grade 1 <-> 3` errors remain rare (`<= 2` of `405` tumors for `MTL all_softmax`).
2. **Cohort PC-Space Shift & Uncalibrated Head Thresholds on `ER` (`all_softmax` Test Errors):** Out of `21` total ER errors (`5.2%`) on GSE81538, `17` are False Negatives (`4` FP) clustered far into negative `PC2` cohort shift (`mean_pc2 = -65.6`, `mean_pc_dist = 70.2` vs. `-18.8` / `51.8` for True Positives; ER residual correlation with PC distance $r = +0.113$). Crucially, on those `17` ER FNs, the linear trunk probe (`mean_probe_prob = 0.722` vs. `mean_mtl_prob = 0.248`) **recovers `76.5%` (13/17)** correctly! Meanwhile, ER errors concentrate almost exclusively on weak-positive IHC scores (`75.0%` [6/8] error rate on score `= 1`, `63.6%` [7/11] on score `= 2` vs. `1.3%` [4/304] on score `= 3`), matching the displacement of `ESR1` IG attribution (`#3` -> `#219`) by shifted housekeeping/splicing transcripts (`RPS17L`, `SPIN2A`, `SNRPN`, `PGAM4`, `mtl_error_drivers_test_all.csv`) and confirming that ER discrimination survives inside trunk `z` while the `0.5` nonlinear head boundary drifts under `RNAlater -> fresh-frozen` shift.
3. **Cutoff-Boundary Sensitivity Drives `Ki67` Specificity Drop Under Shift:** On GSE81538, `Ki67` accounts for `91` test errors (`22.5%`, `76` FP vs. `15` FN on `MTL all_softmax`). Binning by exact three-pathologist Ki67 `%` (**Figure 21 right**, **Table 9**) reveals a sharp peak: errors surge to **`49.1%` (`57 / 116`)** specifically in the borderline **`11–20%`** bin just below the `> 20%` positive cutoff (`mean_mtl_prob = 0.511`), compared with `16.5%` at `<= 10%`, `14.6%` at `21–30%`, and only **`2.4%` (`2 / 85`)** above `30%`. Because routine GSE96058 labels place more proliferative tumors in the positive class than strict consensus `> 20%` scoring, `Ki67` thresholds overshoot on `11–20%` tumors — directly explaining why `XGBoost`, `TabPFN-Wide`, `Single-task MLP`, and `VAE + probe` suffer `0.400–0.494` Ki67 specificity and `-0.066` to `-0.072` Ki67 balanced-accuracy drops in **§5.5** despite gaining `+0.034` to `+0.076` in `Ki67` ROC-AUC.

| Biomarker | GSE81538 Consensus Subgroup / Score | Tumors (`n`) | MTL `all_softmax` Error Rate | Mean MTL Prob | Mean Trunk Probe Prob | Connection to §5.5 / §6.2–6.3 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **ER** (`> 0`) | `IHC score = 0` (neg) / `1` / `2` / `3` | `82` / `8` / `11` / `304` | `4.9%` / **`75.0%`** / **`63.6%`** / **`1.3%`** | `0.113` / `0.316` / `0.466` / `0.978` | `0.283` / `0.702` / `0.853` / `0.996` | `17` FNs sit at shifted `PC2 = -65.6`; trunk probe rescues `76.5%` |
| **PgR** (`> 0`) | `IHC score = 0` (neg) / `1` / `2` / `3` | `117` / `21` / `83` / `184` | `18.8%` / `9.5%` / `3.6%` / `0.0%` | `0.223` / `0.857` / `0.880` / `0.969` | `0.320` / `0.933` / `0.941` / `0.995` | `22` FPs (`0.848` prob) dominate borderline ER+/PgR- calls |
| **Ki67** (`> 20%`) | `<=10%` / **`11–20%`** / `21–30%` / `>30%` | `115` / `116` / `89` / `85` | `16.5%` / **`49.1%`** / `14.6%` / **`2.4%`** | `0.193` / `0.511` / `0.835` / `0.964` | `0.165` / `0.464` / `0.801` / `0.945` | Explains `-0.07` Ki67 balanced-acc & specificity loss in §5.5 |
| **Grade** (`1/2/3`) | `Grade 1` / `Grade 2` / `Grade 3` | `48` / `167` / `190` | `45.8%` / `35.3%` / `11.6%` | `0.526` / `0.527` / `0.844` | `0.389` / `0.696` / `0.830` | Adjacent `1<->2` & `2<->3` misses; CORAL collapses Grade `2` |

**Table 9.** Confirmatory GSE81538 held-out test error stratification by consensus pathology score and continuous Ki67% (`reports/mtl_cutoff_error_analysis_test_all.csv`).

![Held-out 3x3 Grade confusion matrices across all 9 bootstrapped models](figures/mtl_grade_confusion_matrices.png)

**Figure 20.** Held-out GSE81538 3x3 Grade confusion matrices (3-seed mean counts and row recall) illustrating total CORAL Grade-2 collapse (`0%`) in `MTL wilcoxon1000` vs. recovery in `MTL all` (`65%`) and VAE probes (`reports/figures/mtl_grade_confusion_matrices.png`).

![Confirmatory test error analysis: probe recovery, PCA distribution, and Ki67 cutoff errors](figures/mtl_error_analysis_test_all.png)

**Figure 21.** Confirmatory held-out GSE81538 error analysis (`all_softmax_do0.3_lr0.001`, `n = 405`): trunk probe error recovery (`61.9%` on ER, left), errors in training-fit cohort PCA space (center), and `49.1%` Ki67 error surge in the `11–20%` cutoff bin (right) (`reports/figures/mtl_error_analysis_test_all.png`).

---

## 7. Responsible AI

Following the December 1 Responsible-AI discussion grounded in UDL Chapter 21 [14] and D2L §4.7 [15] (and pre-registered in `docs/proposal.md` §8 and `docs/checkpoint.md`):

- **Distribution-shift risk:** A deployed RNA-seq biomarker classifier trained on a single routine-pathology cohort (`GSE96058`, `RNAlater` preservation) will encounter unseen hospitals, sequencing instruments, fresh-frozen vs. preserved preparations, shifted subtype prevalences, and different immunohistochemistry scoring thresholds. In §5.5 and §6.5, held-out testing on `GSE81538` confirmed that even when rank discrimination (`ROC-AUC`) improves by `+0.016` to `+0.034` under cleaner three-pathologist consensus labels, **default `0.5` decision boundaries fail to transfer cleanly**: `Ki67` specificity collapses to `0.400–0.433` on `XGBoost`, `TabPFN-Wide`, `VAE-A`, and `Single-task MLP` because borderline `11–20%` tumors trigger `49.1%` error rates below the consensus `>20%` cutoff, while `ER` false negatives cluster in shifted `PC2` space (`mean_pc2 = -65.6`). Before any clinical or multi-site research use, a model must undergo site-specific threshold recalibration on a local labeled validation cohort, continuous monitoring of sample projections in training-fit PCA space (`pc_dist`), and exclusion of supervised latent objectives (`Arm B`) that entangle cohort effects with label boundaries.
- **Foreseeable-misuse risk:** The primary misuse risk is deploying RNA-seq predictions as a standalone diagnostic or treatment-selection gate rather than a second-read research aid. As noted in §8, a false negative on `ER`, `PgR`, or `HER2` could inappropriately withhold or delay life-prolonging endocrine or HER2-targeted therapy, whereas a false positive (such as over-calling `Ki67` in `11–20%` tumors) could prompt unnecessary chemotherapy discussions or repeat biopsies. Additionally, although NCBI GEO accessions remove direct patient names, linked clinical and high-dimensional expression data carry potential re-identification risks and remain subject to submitter terms [10]. To mitigate misuse, all outputs are scoped strictly as **pathology triage / research second-read signals** requiring confirmatory IHC/FISH and qualified pathologist sign-off, accompanied by sensitivity/specificity trade-offs at explicit thresholds rather than raw uncalibrated probabilities, and raw data plus model weights are kept out of Git (`data/README.md`).
- **What changed in the project because of the post:** Completing the checkpoint risk audit and December 1 Responsible-AI analysis directly drove four concrete project additions: (1) adding training-fit cohort PCA shift projection (`reports/figures/cohort_pca_shift.png`) and cohort-separability linear probes (`latent_analysis_vae.py`) to measure rather than assume batch invariance; (2) implementing sample-wise per-tumor normalization (`_sw`) ablations across `MultiTaskMLP`, `TabPFN-Wide`, and `IG` rankings; (3) stratifying held-out errors against exact consensus IHC scores and continuous `Ki67%` bins (`mtl_cutoff_error_analysis_test_all.csv`) to expose threshold shift; and (4) reporting paired bootstrap sensitivity and specificity alongside `ROC-AUC` in `compare_test_all_models.py` so operating-point failures are visible.

---

## 8. Discussion

No deep learning model was able to surpass the ROC-AUC performance of our baseline XGBoost Model. XGBoost and the pretrained TabPFN-Wide tied at 0.939 mean held-out test ROC-AUC, and a linear PCA-64 probe reached 0.935. All results below are on the held-out GSE81538 cohort.

### 8.1 Classical vs. Deep Learning

The classical baseline beat every deep model on ROC-AUC. XGBoost reached 0.939 mean test AUC, significantly above the single-task MLPs (+0.020, 95% CI 0.013–0.027) and the multi-task MLP (+0.029, CI 0.020–0.039). XGBoost's sensitivity was mixed. Sensitivity matters most here, because a false negative can mean withholding endocrine or HER2-targeted therapy. XGBoost has the highest sensitivity of all models for Ki67, ER, and PgR classification. Its Ki67 sensitivity came with a specificity of only 0.403, so it labeled most tumors Ki67-high. It was weaker on HER2 (0.791, vs. 0.864 for the best model) and grade (mean per-grade recall 0.572, vs. 0.724). All values use a fixed 0.5 threshold; tuning it to a target sensitivity could reduce false negatives.

### 8.2 Single MLPs vs. Multi-Head MLP

The multi-task MLP did not outperform the single-task MLPs on ROC-AUC, but it made better-balanced calls. Its mean test AUC was 0.910 vs. 0.919 (difference −0.009, CI −0.019 to −0.001), while its mean balanced accuracy was 0.814 vs. 0.764 (+0.050, CI 0.035–0.066). The multi-task MLP gave the best Ki67 balanced accuracy of all models (0.760) and the highest mean specificity (0.834). The single-task MLPs (~556k parameters each) overfit within 1–4 epochs, especially on Ki67, the target with the fewest labels. With five tasks backpropagating through one trunk, each shared weight is constrained by all five labels, which acts as an inductive bias against fitting any single noisy label (Caruana, 1997 [13]). This mirrors Beebe-Wang et al. (2021) [5], whose multi-task network gained most on its most sparsely labeled outcome. Here the largest balanced-accuracy gain was on Ki67 (0.760 vs. 0.700), the target with the fewest labels where approximately 50% are missing. Thus, it seems the reason for a decrease in performance in other targets may be the same reason Ki67 performance increases.

### 8.3 Linear Implications

We think the more informative comparison is one from outside our own deep-model family. **PCA-64 followed by an L2 logistic probe reaches `0.935`** — within `0.004` of XGBoost, using a 64-dimensional linear projection and a linear classifier. A nonlinear representation learner is not required to reach the top of this leaderboard, and this bounds how much of the gap can be attributed to deep models being underpowered. Most of the predictive signal in these five biomarkers is linearly accessible from bulk expression, so there is little nonlinear structure left for a deep network to exploit.

### 8.4 Tabular Prior-Fitted Network (`TabPFN-Wide`)

In a Tabular Prior-Fitted Network (PFN), the model is trained on synthetic data that are generated based on some prior. PFNs approximate Bayesian inference given any prior one can sample from and approximate the posterior predictive distribution (Hollmann et al., 2025 [6]). For every table, the transformer sees some labeled rows and must predict the labels of held-out rows, and it is trained with cross-entropy. In other words, it learns to average over every plausible explanation of the data the synthetic prior could have produced, without fitting any single one. The prior acts as the model's inductive bias, much as tree structure does for XGBoost. The labeled training tumors (1,240–2,570 per biomarker) are passed in as context, and every test tumor is predicted in one forward pass.

In our TabPFN model, it matches XGBoost, finding no significant difference in the ROC-AUC scores. Both reached a mean ROC-AUC of 0.939 across the five biomarkers, and no per-biomarker difference was larger than 0.002. This could be the case for many reasons. One is that the large amount of synthetic data allows TabPFN to learn without much tuning at all. Whereas XGBoost would need to be trained on thousands of tumors, with only ~1,000–2,600 tumors TabPFN matches it. As expected, both TabPFN and XGBoost also made similar errors. For Ki67, both caught nearly all high tumors but flagged many low ones (TabPFN sensitivity 0.975, specificity 0.433; XGBoost about 0.98 and 0.40).

### 8.5 Autoencoders and VAEs

At the onset, we used autoencoders to investigate whether latent dimensions may be able to pick up on non-linear relationships between gene expression values in predicting biomarker presence. However, after sweeping 40 AE configurations and 336 VAE fits, we found no evidence that the non-linearity was doing any work. At matched bottleneck width, a PCA control equalled or beat the autoencoder at every embedding size from 32 upward (0.908 vs. 0.895 mean validation AUC over the five biomarkers at $z=64$; **Figure 22**), and the best PCA control also beat every VAE cell (**Figure 13**). The bottleneck size itself was not the binding constraint: probe performance rose to $z=64$ and then fell away at $128$, with only $z=8$ clearly harmful, and in the VAE neither the latent size (0.0003) nor $\beta$ (0.0009) moved the mean at all. What did help was compression as such — every 64-dimensional embedding beat a logistic probe on the raw 5,000 genes by about 0.022 on the held-out cohort — but the three 64-d embeddings (PCA, AE, supervised AE) landed within 0.0013 of one another. Reducing 5,000 correlated genes to a few dozen directions is worth something; how those directions are found is not.

![AE vs PCA across bottleneck widths](figures/3.0_ae_latent_sweep.png)

**Figure 22.** AE vs. PCA across bottleneck widths (`reports/figures/3.0_ae_latent_sweep.png`): validation reconstruction $R^2$ (left) and mean linear-probe ROC-AUC (right) against embedding size. Scores are averaged over six targets (the five biomarkers plus PAM50), so absolute values sit above the five-biomarker figures quoted in the text. Probe AUC peaks at $z=64$ for both encoders and declines at $128$.

We read this as a ceiling on the task rather than a failure of the architecture. Four of our five targets are close to single-gene readouts — our Integrated Gradients analysis recovers `ESR1`, `PGR`, `ERBB2` and `MKI67` as top drivers — and a marker gene is already a coordinate of the input, preserved by any linear projection, so there is little interaction structure left for a non-linear encoder to find. That also explains why the code can shrink to 16–32 dimensions almost for free. We note that our AE reconstructs less accurately than PCA at matched width (validation $R^2$ 0.474 vs. 0.595 at $z=64$), but we do not treat this as a like-for-like comparison: the AE is a denoising model trained with 20% input masking and dropout, so it is solving a deliberately harder problem than PCA's pure reconstruction, and the probe AUC is the measure that carries the argument. The clearest result in the family concerns supervision rather than non-linearity. Supervising the latent space was neutral on the label-free variance genes (+0.001) but cost 0.023 mean ROC-AUC on the Wilcoxon-selected genes (**Figure 13**), and the latent visualizations (**Figures 15–16**) suggest why: cohort structure is present in every embedding — indeed most strongly in PCA, at cohort AUC 0.98–0.99 against 0.92–0.94 for the VAE arms — yet PCA still performs best. What appears to matter is not whether cohort is encoded but whether it is entangled with the directions the classifier reads. A probe fitted on frozen orthogonal components can simply down-weight the cohort axes, whereas supervised training folds cohort-correlated variance into the same directions the heads depend on, leaving the classifier no way to separate the two.

### 8.6 Input Matrices and Gene Selection

How genes were chosen mattered more than how many were used, and per-tumor normalization did not help. For XGBoost (validation), there was minimal difference between using all genes and ranking using a Wilcoxon test. Wilcoxon-ranked inputs were flat from 100 to 10,000 genes (mean AUC 0.901–0.905), and all 16,056 genes gave 0.905. For the multi-task MLP, all genes beat the Wilcoxon top 1,000 on the test set (0.920 vs. 0.910; difference 0.010, CI 0.001–0.020). Across VAE inputs, mean AUC varied only from 0.913 to 0.923. Z-scoring each tumor across its own genes (sample-wise) gave no gain. Wilcoxon ranking was clearly better for small gene sets and converged with variance ranking past ~2,000 genes. However, with larger inputs (5,000 genes) the two were within 0.001 (0.904 vs. 0.903). Thus, we conclude that Wilcoxon is a superior ranking strategy for inputs around 1,000; however, for larger inputs (>1,000), there is no meaningful performance difference.

### 8.7 Biological Implications

Gene set enrichment and survival analysis together suggest that the models' predictions track tumor biology rather than artifacts of the data. Preranked GSEA of the multi-task MLP's integrated-gradient attributions showed that ER and PgR predictions were driven by the Hallmark estrogen-response sets (NES 1.67–1.77) and Ki67 and grade predictions by proliferation sets (G2-M checkpoint, E2F targets, mitotic spindle; NES 1.72–1.95). The clinical consequence appears where the transcriptome and the pathologist disagree. Among ER+PgR+ patients treated with endocrine therapy alone, the 77 tumors the multi-task MLP called hormone-negative had markedly worse overall survival (HR 2.73, 95% CI 1.65–4.52; log-rank $p = 4.9\times 10^{-5}$), replicating Brueffer et al. (2018; HR 2.64 [1]). This means that false-negative predictions by our model (patient is hormone positive, but our model flags them as negative) have a 2.73× increased risk of death. GSEA within this discordant group showed that the negative calls were driven by low estrogen-response signaling (NES −1.83 and −1.66, FDR $\le 0.005$). This indicates that these tumors stain receptor-positive but may lack an active estrogen-signaling program, which would explain why their outcomes using endocrine therapy were so poor. Likewise, tumors graded 1–2 by pathology but called grade 3 from their proliferation signature had worse survival across all patients (HR 1.96, 95% CI 1.43–2.69). It is worth noting, however, that after adjusting for age, tumor size, nodal status, HER2 and grade, the hormone effect weakened to HR 1.64 (95% CI 0.96–2.80; $p = 0.070$), smaller than Brueffer's adjusted HR of 2.45. Part of the model's prognostic signal therefore overlaps with established clinical factors, and the independent effect is borderline at this sample size.

### 8.8 Sensitivity to Ki67 and Threshold Limitations

Our initial primary metric was 5-target mean ROC-AUC, and it is worth stating plainly that the ordering reverses on thresholded metrics (**Table 10**):

| Model | ROC-AUC | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| XGBoost | **0.939** | 0.781 | 0.784 |
| TabPFN-Wide | **0.939** | 0.790 | 0.795 |
| PCA-64 + probe | 0.935 | **0.839** | **0.817** |
| AE + probe | 0.934 | 0.836 | 0.810 |
| MTL MLP (`wilcoxon1000`) | 0.910 | 0.814 | 0.769 |

**Table 10.** Reversal between rank discrimination (`ROC-AUC`) and fixed-`0.5` operating-point metrics on GSE81538 (`reports/all_test_comparison.csv` and `reports/test_comparison_table.md`).

The MTL MLP beats XGBoost on balanced accuracy by `0.033` (95% CI `[0.017, 0.050]`) and TabPFN-Wide by `0.024` (`[0.008, 0.040]`), with the interval excluding zero in both cases. The mechanism is visible in the per-target specificity column: at the default `0.5` threshold XGBoost achieves Ki67 sensitivity `0.983` against specificity `0.403`, and TabPFN-Wide `0.975` against `0.433`. Both tabular models rank Ki67 well while being close to useless at their default operating point. The latent-representation models produce probabilities that happen to be better centred for a `0.5` cut.

We therefore read the result as: **tabular models rank better, latent-representation models threshold better, and no model class dominates across the metrics a clinician would care about.** None of the models was threshold-tuned, so the balanced-accuracy column should not be read as the best achievable operating point for any of them.

### 8.9 Limitations of Our Deep Models

- **Sample size relative to parameter count:** The training split holds 2,618 tumors. The MTL trunk is `1000 -> 500 -> 100` with five `100 -> 50 -> 10` branches, on the order of $5 \times 10^5$ parameters, roughly 200 per training tumor. TabPFN's advantage is precisely that it does not estimate its inductive bias from these 2,618 rows: its prior is amortised over millions of synthetic tabular datasets during pretraining. Gradient descent on our data has to learn that prior from scratch, and at this $n$ it cannot.
- **Per-target effective sample size is unbalanced:** Ki67 has only 1,240 labelled training tumors (726 positive), HER2 has 337 positives out of 2,520, and Grade 1 has 396 cases. These are exactly the targets where the deep models lose most. The per-target paired differences between the MTL MLP and XGBoost are Ki67 `-0.076` (`[-0.104, -0.048]`), HER2 `-0.028` (`[-0.051, -0.009]`), PgR `-0.019`, ER `-0.007`, and Grade `-0.017` (interval includes zero). The ordering tracks label scarcity and class imbalance almost exactly. Gradient-trained networks degrade faster than boosted trees in this regime.
- **A single early-stopping criterion for five tasks:** `train_mtl.py` selects the best epoch on the mean validation ROC-AUC across targets. ER saturates early and dominates that mean, so the checkpoint is effectively chosen by ER's learning curve while Ki67 and Grade are frozen wherever they happen to be. XGBoost early-stops per target on validation log loss with 50-round patience, so it fits a different number of boosting rounds for each biomarker. This asymmetry in stopping granularity is a limitation of our implementation rather than of multi-task learning, and it plausibly costs us on the two hardest targets.

### 8.10 What We Would Change

1. Replace single-split selection with $k$-fold cross-validation on the training cohort, or select per target rather than on the 5-target mean, to cut selection variance.
2. Early-stop per target, or weight the stopping criterion toward the under-determined targets, instead of using one checkpoint chosen by the 5-target mean.
3. Report threshold-tuned operating points, selected on validation, alongside the default `0.5` metrics, since the clinically relevant comparison is at a chosen sensitivity.

---

## 9. Teamwork

| Member | Declared role | Work streams owned | Main contributions (with links to pull requests or files) |
| --- | --- | --- | --- |
| **Aida de la Cruz** (`@aidadelacruz`) | Experimentation | Baseline (`XGBoost`), Deep Model 1 (`Multi-Task MLP`), Uncertainty & Distribution Shift, Interpretability, Ablation | Built the fixed stratified split and feature pipelines (`breast_cancer_mlp/split.py`, `breast_cancer_mlp/features.py`), multi-output XGBoost baseline + SHAP (`notebooks/1.0-model-xgboost.ipynb`), full Multi-Task MLP training/sweep/survival/IG/bootstrap suite (`breast_cancer_mlp/modeling/{mtl,train_mtl,sweep_mtl,held_out_test_mtl,survival_analysis_mtl,gene_analysis_mtl,compare_test_mtl}.py`, `tests/test_debug_mtl.py`), pre-registered VAE pipeline (`docs/vae_experiment_plan.md`, `vae.py`, `train_vae.py`, `sweep_vae.py`, `held_out_test_vae.py`, `latent_analysis_vae.py`, `tests/test_vae.py`), and 9-model comparison (`compare_test_all_models.py`); PRs `#16`, `#25`, `#27` |
| **Matin Nazamy** (`@MNazamy`) | Infrastructure and Reproducibility | Deep Model 2 (`AE / SAE / VAE`), Uncertainty, Interpretability, Ablation | Initialized Cookiecutter + `uv` + `Makefile` + CI setup, GEO data download and clinical metadata harmonization (`dataset.py`, `metadata.py`), EDA & starter notebooks (`notebooks/starter-template.ipynb`, `1.0-mn-initial-data-exploration.ipynb`, `1.1-mn-cohort-comparison.ipynb`), and Denoising AE / Supervised AE (`breast_cancer_mlp/modeling/{autoencoder,supervised_autoencoder}.py`, `notebooks/3.0-*.ipynb`, `3.1-*.ipynb`); PRs `#2`, `#6`, `#9`, `#23`, `#30` |
| **Angel Torres** (`@Awesome-Angel715`) | Analysis and Documentation | Deep Model 1 (`Multi-Task MLP`), Uncertainty, Interpretability, Ablation | Built end-to-end checkpoint pipeline (`train.py`, `data/README.md`, `docs/checkpoint.md`), coordinated and committed `docs/proposal.md` and pre-registered `docs/interpretability_plan.md`, built confirmatory MTL deliverables (`probe_mtl.py`, `sanity_checks_mtl.py`, `gene_analysis_mtl.py` val/test error extensions, `tests/test_deliverables_mtl.py`), integrated secondary metrics/ablations/shift into `compare_test_all_models.py`, fixed `comparison_plots.py` and `held_out_test_vae.py` `--overwrite` for clean clones, maintained `README.md` / `reports/experiments.md` / `reports/final_report.md`, and executed the clean-clone reproducibility test; PRs `#3`, `#4`, `#10`, `#17`, `#19`, `#20`, `#22`, `#24`, `#25`, `#29`, `#30`, `#31`, `#32` |
| **Brandon Ram** (`@brandonaram12`) | Data Engineering | Baseline (`Single-task MLP`), Deep Model 3 (`TabPFN-Wide`), Uncertainty, Interpretability, Ablation | Built all five single-task MLP notebooks (`notebooks/2.0-br-mlp-{er,pgr,her2,ki67,grade}.ipynb`, `2.1-br-mlp-comparison.ipynb`) and unified ER onto the shared MD-AD template (`5388fc4`), implemented `TabPFN-Wide` inference (`breast_cancer_mlp/modeling/tabpfn_wide.py`), drafted slide/report comparison plots (`comparison_plots.py`), logged architectural choices (`docs/decisions.md`), and prepared presentation slides (`reports/presentation.pdf`); PRs `#18`, `#24`, `#27` |

**Table 11.** Team roles, work streams, and documented repository contributions across `ccny-csci1910/codon`.

- **Collaboration, decision-making, and workload balance:** The team coordinated daily over Discord and worked exclusively through GitHub feature branches and reviewed pull requests, recording shared schema and validation choices in `docs/decisions.md` and `docs/proposal.md`. Early infrastructure and split standardization were driven by Matin and Aida, while baseline single-task MLPs and TabPFN-Wide were led by Brandon; in the final week, after Aida completed the full MTL and VAE sweeps alongside `compare_test_all_models.py`, Angel reconciled branch merges across the VAE, TabPFN-Wide, and MTL deliverables, added the confirmatory linear probes, IG sanity checks, cutoff/PCA error analyses, and secondary bootstrap tables, and performed the clean-clone reproducibility check so every declared work stream stayed balanced and verified. To avoid merge conflicts in shared comparison scripts in a future project, we would freeze the prediction-CSV contract (`compare_test_all_models.py` schema) before parallel model development starts.
- **Reproducibility test (`README.md`):** On **December 15, 2026 (`16:35–17:29 EST`)**, **Angel Torres** (`@Awesome-Angel715`), who did not author the `XGBoost`, `VAE`, or `TabPFN-Wide` training code, cloned `https://github.com/ccny-csci1910/codon.git` fresh at commit `50a237a` on Linux (`x86_64`, `uv` locked environment, RTX 4070 CUDA + CPU) and ran `make setup`, `make check` (`32/32` pytest pass), `make data && make split && make features`, `make train`, `notebooks/1.0-model-xgboost.ipynb`, `make held_out_test_vae` (retraining all 18 VAE finalists $\times$ 3 seeds + Arm C PCA controls from scratch), and `make compare_test_all_models`. Compared against the committed **Table 3** results on GSE81538 (`n = 405`): `PCA-64` (`0.935243`) and `PCA-32` (`0.937004`) reproduced with `0.000000` ROC-AUC difference; `XGBoost (wilcoxon1000)` shifted `+0.0017` ROC-AUC (`0.9392 -> 0.9409`); `VAE Arm A` shifted `+0.0027` (`0.9234 -> 0.9262`); `Arm B` shifted `-0.0028` (`0.9002 -> 0.8974`); and `Arm Blinear` shifted `+0.0003` (`0.8940 -> 0.8943`). Every model ranking and paired bootstrap conclusion reproduced within `±0.003` ROC-AUC (`<= 0.012` across thresholded metrics due to cross-GPU floating-point non-determinism).

---

## 10. Conclusion

Across `3,273` training/validation tumors (`GSE96058`) and `405` held-out consensus tumors (`GSE81538`), gradient-boosted trees (`XGBoost`, ROC-AUC `0.939 [0.926, 0.950]`) and zero-gradient in-context inference (`TabPFN-Wide`, `0.939 [0.925, 0.951]`) tie at the top of rank discrimination, closely followed by a linear `PCA-64` logistic probe (`0.935`), while `MultiTaskMLP` (`all_softmax`, balanced accuracy `0.829`, `wilcoxon1000` `0.814`) and latent probes (`0.809–0.839`) provide superior calibration at the default `0.5` cutoff. Our primary limitation is that sample size (`n = 2,618` training, with `Ki67` missing in `52.6%`) and uncalibrated `0.5` operating thresholds bound supervised deep models more tightly than architecture complexity, while `TabPFN-Wide` permutation importance and `VAE` IG attributions remain for future implementation. The single highest-leverage next step is replacing single-split 5-target-mean early stopping with **per-target $k$-fold cross-validated stopping and validation-calibrated probability thresholds**, which directly addresses the Ki67 `11–20%` specificity collapse and uneven per-target convergence without touching held-out data.

---

## AI-Use Statement

Team members used **Claude Code** (Anthropic) and **Antigravity** (Google DeepMind) as coding and drafting assistants for boilerplate pipeline scaffolding, multi-seed sweep runners, plotting utilities, library lookup (`gseapy`), and report/slide structuring. All generated code was read line-by-line, checked against our frozen `RANDOM_SEED = 42` split and strict training-only preprocessing/selection rules (preventing any GSE81538 test leakage), refactored to repository `typer`/`loguru`/`ruff` standards, and verified via `make check` (`32/32` tests) and local execution against `reports/*.csv`. The full chronological log of every significant AI-assisted contribution — including tool, scope, what was kept, what was changed, and affected files — is recorded in [`docs/ai-usage.md`](../docs/ai-usage.md).

---

## References

[1] Brueffer C, Vallon-Christersson J, Grabau D, Ehinger A, Häkkinen J, Hegardt C, et al. Clinical value of RNA sequencing-based classifiers for prediction of the five conventional breast cancer biomarkers: A report from the population-based multicenter Sweden Cancerome Analysis Network—Breast Initiative. *JCO Precision Oncology*. 2018;2:1–18. https://doi.org/10.1200/PO.17.00135

[2] Chen X, Li Y, et al. Convolutional neural network for biomarker discovery for triple negative breast cancer with RNA sequencing data. *Heliyon*. 2023;9:e14819. https://doi.org/10.1016/j.heliyon.2023.e14819

[3] Qiu S, Zhao Y, Li X. Domain adaptation, self-supervision, and generative augmentation enhance GNNs for breast cancer prediction. *Scientific Reports*. 2026;16:3011. https://doi.org/10.1038/s41598-025-32924-9

[4] Zhang D, et al. Multimodal gene expression deep learning for predicting sentinel lymph node macro-metastasis in early breast cancer. *Clinical Cancer Research*. 2026. https://doi.org/10.1158/1078-0432.CCR-26-1134

[5] Beebe-Wang N, Celik S, Weinberger E, Sturmfels P, De Jager PL, Mostafavi S, Lee S-I. Unified AI framework to uncover deep interrelationships between gene expression and Alzheimer's disease neuropathologies. *Nature Communications*. 2021;12:5369. https://doi.org/10.1038/s41467-021-25680-7

[6] Hollmann N, Müller S, Purucker L, Krishnakumar A, Körfer M, Hoo SB, Schirrmeister RT, Hutter F. Accurate predictions on small data with a tabular foundation model. *Nature*. 2025;637:319–326. https://doi.org/10.1038/s41586-024-08328-6

[7] Kolberg C, et al. TabPFN-Wide: Continued Pre-Training for Extreme Feature Counts. *arXiv:2510.06162*. 2025. https://arxiv.org/abs/2510.06162

[8] Sundararajan M, Taly A, Yan Q. Axiomatic Attribution for Deep Networks. *Proceedings of ICML*. 2017;70:3319–3328. https://arxiv.org/abs/1703.01365

[9] Cao W, Mirjalili V, Raschka S. Rank consistent ordinal regression for neural networks with application to age estimation. *Pattern Recognition Letters*. 2020;140:325–331. https://doi.org/10.1016/j.patrec.2020.11.008

[10] NCBI Gene Expression Omnibus (SCAN-B). GSE96058 (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058) and GSE81538 (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81538).

[11] Cookiecutter Data Science v2 / uv / PyTorch / XGBoost / scikit-learn / GSEApy / lifelines software stack, dependency versions pinned in `pyproject.toml` and `uv.lock`.

[12] National Cancer Institute Surveillance, Epidemiology, and End Results (SEER) Program. Cancer Stat Facts: Female Breast Cancer Subtypes. https://seer.cancer.gov/statfacts/html/breast-subtypes.html

[13] Caruana R. Multitask Learning. *Machine Learning*. 1997;28(1):41–75. https://doi.org/10.1023/A:1007379606734

[14] Prince SJD. *Understanding Deep Learning*, Chapter 21: Ethics of AI. MIT Press, 2023. https://udlbook.github.io/udlbook/

[15] Zhang A, Lipton ZC, Li M, Smola AJ. *Dive into Deep Learning*, §4.7: Environment and Distribution Shift. Cambridge University Press, 2023. https://d2l.ai/chapter_linear-classification/environment-and-distribution-shift.html
