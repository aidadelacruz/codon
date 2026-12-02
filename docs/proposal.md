# Project Proposal

**CSCI 1910: Deep Neural Networks and AI Applications, Fall 2026**

---

## Predicting five breast-cancer biomarkers from SCAN-B mRNA expression: MLP, embedded autoencoder, and TabPFN-Wide comparison

**Team:** Codon **Repository:** [https://github.com/ccny-csci1910/codon](https://github.com/ccny-csci1910/codon) **Date:** December 1, 2026

| Member | GitHub handle | Primary role | Work streams owned |
|---|---|---|---|
| Aida de la Cruz | [@aidadelacruz](https://github.com/aidadelacruz) | Experimentation | Baseline, Deep Model 1, Uncertainty Distribution Shift, Interpretability, Ablation |
| Matin Nazamy | [@MNazamy](https://github.com/MNazamy) | Infrastructure and Reproducibility | Deep Model 2, Uncertainty, Interpretability, Ablation |
| Angel Torres | [@Awesome-Angel715](Awesome-Angel715) | Analysis and Documentation | Deep Model 1, Uncertainty, Interpretability, Ablation |
| Brandon Ram | [@brandonaram12](https://github.com/brandonaram12) |Data Engineering | Baseline, Deep Model 3, Uncertainty, Interpretability, Ablation |

---

## 1. Question and stakeholder

**Task:** Given one tumor's transformed expression values for the 16,056 shared genes retained by the current training-only filter, predict probabilities/statuses for ER, progesterone receptor (PgR), HER2, Ki67-high, and Nottingham histologic grade (NHG 1/2/3). For example, an ER consensus score of 2 in GSE81538 is mapped to ER-positive; the model should assign higher ER-positive probability to expression profiles with that label. Inputs are gene-expression measurements, not nucleotide sequences or clinical fields.

**Stakeholder:** Breast pathologists and oncology researchers could use a validated model as a second-read or research triage aid to prioritize confirmatory immunohistochemistry/pathology review, especially for discordant or uncertain cases. It is not intended to replace pathology or independently select treatment.

**Why deep learning:** Thousands of correlated gene measurements may jointly encode several biomarkers, and learned latent representations or shared features may help when labels are missing or sparse. We will compare an MLP, an encoder-based autoencoder classifier, and a pretrained tabular foundation model (TabPFN-Wide) that predicts by in-context learning from labeled training tumors, against XGBoost; whether they improve is an empirical question, not an assumption that tree models cannot work.

## 2. Prior work

Brueffer et al. provide the closest benchmark because they classify the same five conventional biomarkers from SCAN-B RNA-seq. Their reported Cohen's kappa for single-gene/multigene classifiers was ER 0.730/0.606, PgR 0.588/0.568, HER2 0.749/0.667, Ki67 0.516/0.370, and grade 0.418 for the multigene classifier; inter-pathologist agreement was lower for Ki67 and grade than for receptors. Chen et al. report a CNN for triple-negative breast cancer with AUC 0.983 and accuracy 0.973 on GSE81538, and AUC 0.962 on TCGA. Qiu et al.'s multi-task graph Transformer reports ER/PgR/HER2 AUCs of 0.960/0.943/0.918 and subtype F1 of 0.872 versus 0.842 for its single-task comparison; cross-cohort F1 fell to 0.738 before domain-adversarial adaptation. Zhang et al. compare MLP, sparse, and Transformer approaches on a newer SCAN-B release for a different endpoint (sentinel-node metastasis); expression-only AUC was 0.689, and the Transformer did not improve on an easier recurrence target. Beebe-Wang et al. report 7-25% lower error from multi-task versus single-task MLPs on Alzheimer's neuropathology, not breast cancer. We will compare our five-target models under one fixed split and explicitly measure the cohort shift and explanation behavior, which these results do not establish for our setup.

| Source (with link) | Data | Method | Reported result |
|---|---|---|---|
| [Brueffer et al. 2018](https://doi.org/10.1200/PO.17.00135) | SCAN-B; conventional ER, PgR, HER2, Ki67, grade | Single-gene and multigene classifiers; compared with pathologist agreement | Cohen's kappa: ER .730/.606, PgR .588/.568, HER2 .749/.667, Ki67 .516/.370, grade .418 (single-gene/multigene where applicable) |
| [Chen et al. 2023](https://doi.org/10.1016/j.heliyon.2023.e14819) | SCAN-B GSE81538 and TCGA; TNBC biomarker task | CNN | GSE81538 accuracy .973, AUC .983; TCGA AUC .962 |
| [Qiu et al. 2026](https://doi.org/10.1038/s41598-025-32924-9) | SCAN-B and other breast-cancer cohorts; receptor/subtype tasks | Multi-task graph Transformer | ER/PgR/HER2 AUC .960/.943/.918; subtype F1 .872 vs .842 single-task; cross-cohort F1 .738 before adaptation |
| [Zhang et al. 2026](https://doi.org/10.1158/1078-0432.CCR-26-1134) | Newer SCAN-B release; sentinel-node metastasis and recurrence | XGBoost, MLP, sparse model, FT-Transformer-style model | Expression-only AUC .689 vs clinical .596 and combined .693 for the reported endpoint; Transformer had no advantage on the easier recurrence target |
| [Beebe-Wang et al. 2021](https://doi.org/10.1038/s41467-021-25680-7) | Alzheimer's disease brain-expression cohorts | Multi-task MLP | Multi-task model reduced error by 7-25% vs single-task MLPs; methodological evidence, not a breast-cancer result |

## 3. Data

- **Source and license:** NCBI GEO SCAN-B accessions [GSE96058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058) and [GSE81538](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81538); downloaded November 10 and 15, 2026, respectively. GEO does not state a separate standard open-data license for these records.
- **Downloaded:** Yes, five files total 646,808,907 bytes (about 616.8 MiB). Every collaborator has downloaded it. Raw data stays out of Git.
- **Size and format:** After removing 136 GSE96058 replicate samples: 3,273 GSE96058 tumors and 405 GSE81538 tumors. Transformed expression is log2(FPKM + 0.1), initially genes x samples; the pipeline uses tumors x genes. The accessions share 18,213 genes; the training-only expression-floor filter currently retains 16,056. Targets are ER/PgR/HER2/Ki67 binary, grade 1/2/3, and an optional PAM50 field that is not part of the five-target primary score.
- **Labels and class imbalance:** Counts below are from the downloaded metadata and frozen assignments. Ratios are majority/minority among observed labels; missing labels remain missing and are excluded for that target.

| Cohort | ER (0/1) | PgR (0/1) | HER2 (0/1) | Ki67 (0/1) | Grade (1/2/3) |
|---|---|---|---|---|---|
| GSE96058, train+validation (n=3,273) | 241 / 2,832; 200 missing; 11.75:1 | 386 / 2,554; 333 missing; 6.62:1 | 2,731 / 420; 122 missing; 6.50:1 | 643 / 907; 1,723 missing; 1.41:1 | 496 / 1,532 / 1,184; 61 missing; 3.09:1 |
| GSE81538, held out (n=405) | 82 / 323; 3.94:1 | 117 / 288; 2.46:1 | 319 / 86; 3.71:1 | 231 / 174; 1.33:1 | 48 / 167 / 190; 3.96:1 |

- **Known problems:** GSE96058 contains 136 technical replicate samples; those replicate rows are removed before splitting. Missing labels are masked per task, never imputed as negative. The two cohorts use different label protocols: GSE81538 ER/PgR scores >0 are positive and Ki67 is high at >20%; GSE96058 provides routine binary calls. GSE81538 uses three-pathologist consensus, while GSE96058 uses routine pathology. GSE81538 and GSE96058 also differ in sample preservation and sequencing instrument, so cohort/batch effects may be learned. We will check the available metadata for cross-accession patient overlap and compare cohort clustering by PCA; no extra patient-linkage field is currently documented. Only gene-expression columns are model inputs; clinical target fields and the original paper's predictions are excluded.

## 4. Evaluation plan

- **Splits:** Fixed seed-42 split: 2,618 GSE96058 tumors for training, 655 for validation (80/20 within GSE96058), and all 405 GSE81538 tumors for the final held-out test/distribution-shift evaluation. GSE96058 labels are stratified on ER, HER2, Ki67, PgR, and grade, with missing values treated as strata. Replicates are removed so each tumor appears once. Split generation is in `breast_cancer_mlp/split.py`; the local `data/splits/split_assignments.csv` is ignored by Git, so the seeded script and its exact version must be retained for reproduction.
- **Held-out distribution shift:** GSE81538 (405 tumors) is not used for fitting, early stopping, feature selection, or model choice. It differs from GSE96058 in cohort, label protocol, preservation, and sequencing instrument. It is both the external test set and the shift setting; no second external cohort is currently documented.
- **Primary metric:** Mean of the five target ROC-AUCs, with macro one-vs-rest ROC-AUC for three-class grade. AUC assesses ranking across class thresholds and remains interpretable under the targets' class imbalance. The clinical threshold is not optimized on test data.
- **Secondary metrics:** Per-target and per-class precision, recall, F1, confusion matrices, balanced accuracy, and PR-AUC/precision-recall curves; report class counts. Compare external performance with published pathologist agreement cautiously because labels and populations differ.
- **Uncertainty:** Three training seeds (42, 43, 44) per selected configuration; report mean and sample SD. For paired external-cohort comparisons, add tumor-level paired bootstrap confidence intervals if the final test is approved. The current external cohort has only 405 tumors, so uncertainty will be prominent.

## 5. Baselines

| Baseline | Model | Input features or representation | Owner |
|---|---|---|---|
| Non-deep | Multi-output XGBoost trees; all-gene and Wilcoxon-1,000 variants | 16,056 retained genes or 1,000 training-ranked genes | Aida |
| Simple neural | Five single-task MLPs, one per target | Primarily 1,000 training-ranked genes; selected target settings are logged | Brandon |

The table below reports the current validation ROC-AUC mean ± SD across seeds 42/43/44; MLP inputs/settings differ by target as recorded in `experiments/README.md`.

| Target | XGBoost, all genes | Single-task MLP, selected input |
|---|---:|---:|
| ER | 0.9667 ± 0.0012 | 0.9820 ± 0.0004 |
| PgR | 0.9283 ± 0.0021 | 0.9032 ± 0.0041 |
| HER2 | 0.9377 ± 0.0031 | 0.9387 ± 0.0037 |
| Ki67 | 0.8303 ± 0.0038 | 0.8340 ± 0.0064 |
| Grade | 0.8603 ± 0.0023 | 0.8462 ± 0.0034 |

An all-tied majority predictor has ROC-AUC 0.50 for each binary target and macro one-vs-rest grade; it is the chance-level reference for the primary metric.

## 6. Planned deep models and ablation

Beyond the five single-task MLP neural baselines, we will compare three distinct deep-model families: (1) a **multi-task perceptron** (`MultiTaskMLP`), (2) an **embedded autoencoder**, and (3) **TabPFN-Wide**, a pretrained transformer that reads the labeled GSE96058 training tumors as context (one model per biomarker, on the same `all` and `wilcoxon1000` inputs, each ± `_sw`). Following our multi-task perceptron feature pipeline (`breast_cancer_mlp/features.py`), model comparisons emphasize how tumor gene expression is represented before classification: all 16,056 retained genes (`all`), the top 1,000 training-ranked genes (`wilcoxon1000`), or the first 500 principal components (`pca500`), each evaluated with and without per-tumor sample-wise z-scoring (`_sw`). All gene ranking, scaling, and PCA steps are fit strictly on the GSE96058 training split (2,618 tumors), selected on GSE96058 validation (655 tumors) across seeds 42/43/44, and never tuned on held-out GSE81538.

| Model | Architecture and input | Pretrained? (which checkpoint) | Why it suits this data | Owner |
|---|---|---|---|---|
| Deep model 1: Multi-task perceptron | Shared trunk (256→100 for all; 500→100 for wilcoxon1000/pca500) + five (50, 10) target branches with masked multi-task loss; compares the six training-fit input representations (all, wilcoxon1000, pca500, each ± _sw) | No | Tests whether hard parameter sharing and compact vs whole-transcriptome representations help sparsely labeled targets (e.g., Ki67) and cross-cohort stability | Aida, Angel |
| Deep model 2: Embedded autoencoder | Encoder-decoder trained on GSE96058 training expression (all 16,056 genes vs wilcoxon1000, ± _sw), then paired with supervised biomarker heads on the learned latent bottleneck | No; reconstruction learned from training split only | Tests whether nonlinear latent compression captures co-expressed gene structure before supervised classification | Matin |
| Deep model 3: TabPFN-Wide | Pretrained TabPFN v2 transformer (12 layers, ~7M parameters, one token per gene) reading labeled GSE96058 training tumors as context (all 16,056 genes vs wilcoxon1000, ± _sw; one model per biomarker); predicts by in-context learning with frozen open weights, no gradient training | Yes; wide-v2-5k (Kolberg et al. 2025) | Pretrained for high-dimensional, low-sample tables and benchmarked on omics data including TCGA breast cancer; tests whether pretraining alone, with no gradient training on our tumors, matches models trained on our data | Brandon |

**Ablation:** For each of the three deep-model families, we vary **two design factors** one at a time around its best validation-selected configuration, holding the frozen seed-42 split, three training seeds (42, 43, 44), and mean five-target ROC-AUC metric fixed (never selecting settings on GSE81538).

| Factor | Settings compared | Expected effect | Owner |
|---|---|---|---|
| Multi-task perceptron: input feature set | all (16,056 per-gene z-scored genes) vs wilcoxon1000 (1,000 training-ranked genes) vs pca500 (500 training-fit PCs), holding _sw and MTL head/training settings fixed | Tests whether target-ranked genes (wilcoxon1000), whole-transcriptome input (all), or linear PCA compression (pca500) best preserves biomarker signal | Aida, Angel |
| Multi-task perceptron: sample-wise normalization | Standard per-gene z-score only vs per-tumor sample-wise z-score (_sw) followed by per-gene z-score, holding the input feature set fixed | Tests whether removing per-tumor expression offset/scale (_sw) improves cross-cohort robustness or removes informative expression magnitude | Aida, Angel |
| Embedded autoencoder: input representation | all (16,056 genes) vs pca5000 (5,000 ranked genes), holding bottleneck width, reconstruction settings, and supervised head fixed | Tests whether nonlinear autoencoder compression benefits from whole-transcriptome context or performs better with pre-filtered/sample-normalized inputs | Matin |
| Embedded autoencoder: reconstruction pretraining | Training-split unsupervised reconstruction pretraining vs identical encoder initialized randomly and trained only with the supervised biomarker objective | Isolates whether unsupervised expression reconstruction improves validation performance over supervised training alone | Matin |
| TabPFN-Wide: input representation | all (16,056 genes) vs wilcoxon1000 (1,000 ranked genes), and _sw on vs off, holding checkpoint (wide-v2-5k), context (all labeled training tumors) and n_estimators=1 fixed | Tests whether TabPFN-Wide benefits from whole-transcriptome context or performs better with pre-filtered/sample-normalized inputs; all may exceed available GPU memory, in which case the out-of-memory result is reported | Brandon |
| TabPFN-Wide: pretraining | Original TabPFN v2 weights vs wide-v2-5k (continued pretraining on wide synthetic tables), same one-token-per-gene setup, best validation-selected input and full context | Tests whether pretraining on synthetic high-dimensional tables improves validation performance on gene-expression input over the original TabPFN v2 | Brandon |

## 7. Interpretability plan

- **Expectation:** Across all three families (multi-task perceptron, embedded autoencoder, and TabPFN-Wide), biomarker heads should rely on distributed expression patterns and rank canonical markers highly: `ESR1`/`GATA3`/`FOXA1` for ER, `PGR`/`ESR1` for PgR, `ERBB2`/`GRB7`/`STARD3`/`PGAP3` for HER2, and `MKI67`/`TOP2A`/`BIRC5` for Ki67 and grade. Comparing input representations, `all`, `wilcoxon1000`, and `pca500` should recover the same core markers once mapped to gene space; reconstruction pretraining in the autoencoder should group co-expressed modules in its bottleneck, and TabPFN-Wide should rank these markers highly within its gene input, by permutation importance and by attention from its label token. A shortcut would be reliance on cohort/instrument or preservation signals (visible in `all` vs `_sw` comparisons), label missingness, or a few unrelated genes. These are pre-registered hypotheses, not causal claims.
- **Input-level method:** For the multi-task perceptron and embedded autoencoder, run Integrated Gradients (IG) from the training-set mean-expression baseline to each sample per binary logit and grade score, reporting signed/absolute attributions, expression direction, and marker ranks. Attributions always map back to gene space: directly in per-gene z-scored or `_sw` space for `all` and `wilcoxon1000`, and through the frozen training-fit scaler and PCA layers for `pca500` (`gene_analysis_mtl.py`). For TabPFN-Wide, IG is not used because its built-in preprocessing (per-gene quantile transforms) is not differentiable; we use validation permutation importance (per gene, AUC drop when that gene is shuffled across validation tumors), with the label token's attention to each gene as a second, model-internal view (documenting that the method differs by family). Debug on validation first, then run once on GSE81538 after freeze; existing `mtl_*` IG/GSEA outputs in `reports/` are treated strictly as exploratory.
- **Representation-level method:** Fit per-target regularized linear probes on training-only embeddings from (1) the multi-task perceptron's shared 100-unit trunk layer across its input representations (`all`/`wilcoxon1000`/`pca5000`, ± `_sw`), (2) the embedded autoencoder's bottleneck layer (comparing reconstruction-pretrained vs randomly initialized encoders and `all` vs `wilcoxon1000` / ± `_sw`), and (3) TabPFN-Wide's final-layer representation of each tumor's label token (`get_embeddings()`), comparing TabPFN v2 vs `wide-v2-5k`, and probing for the other four biomarkers and PAM50. TabPFN embeddings for training tumors are cross-fitted (each fold embedded with the other folds as context), because a tumor embedded while it sits in the context can read its own label. Report validation probe ROC-AUC and observed label counts.
- **Sanity checks:** For every model, randomize all learned weights while holding training-fit input transforms fixed and verify the attribution rankings change materially (IG for the MLP and autoencoder; attention and permutation importance for TabPFN-Wide, whose open weights can be re-initialized locally). For deletion, mask the top 1%, 5%, and 10% ranked genes back to their training-set mean (projected to gene space for `pca500`) and compare target score drops against size-matched random gene deletions, noting correlated-gene substitution and off-manifold limits.
- **Link to errors:** After freezing models, input representations, and thresholds, evaluate once on held-out GSE81538 (405 tumors): compare attributions and probe scores on false positives, false negatives, and grade confusion pairs against cohort PCA position and label cutoffs. Check whether `_sw` normalization or `wilcoxon1000`/`pca500` feature compression alters shortcut reliance under the GSE96058→GSE81538 shift, without using external explanations to retune.
- **Owner:** Aida de la Cruz, Matin Nazamy, Angel Torres, Brandon Ram (all team members; each model lead supports attributions/probes on their model family)

## 8. Responsible use

- **Distribution-shift risk:** A model trained on GSE96058 may encounter different hospitals, sequencing instruments, sample preservation protocols, or pathology thresholds. GSE81538 is a small, deliberately held-out cohort with different consensus labels; a drop there would rule out assuming reliable transfer to another lab.

- **Foreseeable misuse:** A false negative could delay confirmatory testing or mislead endocrine/HER2 treatment discussions; a false positive could prompt unnecessary review or intervention. Outputs are research-only and require qualified pathology confirmation; they must not be used as a standalone diagnosis or treatment recommendation.

- **Data terms and privacy:** GEO records are public, but there is no separate standard license stated for these files and submitter rights may apply. The expression records are not presented with direct identifiers, but linked clinical/genomic data can carry re-identification risk; raw data and model weights stay out of Git.

- **Distribution-shift risk:** *where a deployed model would most likely meet data unlike your training data.*

- **Foreseeable misuse:** *how the model or its outputs could be misused, and by whom.*

- **Data terms and privacy:** *what the license allows, and whether the data identifies people.*


## 9. Compute, risks and fallback

- **Compute:** Current scripts select CUDA, Apple MPS, or CPU automatically. The documented full MTL sweep is roughly two hours for three seeds on an M-series GPU; local hardware for every member and autoencoder time are not verified (we will record this in the experiment logs with their machine specs). TabPFN-Wide runs on CUDA or CPU (not MPS) and needs a GPU in practice: 15 main runs (5 biomarkers × 3 seeds) plus the ablation runs, planned on a Colab T4 for `wilcoxon1000`; `all` (16,056 genes) needs an estimated ~20 GB for one layer's activations and will be attempted once on an A100. Pilot the largest intended input/model and record actual device and elapsed time. Limit the number of input genes to 1,000-2,000 if needed (we plan to overcome this by utilizing Angel's hardware or his access to the makerspace afterhours as a Superuser).
- **Biggest risk:** Cohort/label shift and unverified cross-accession patient overlap could invalidate external evaluation. Check GEO metadata and split membership before further tuning; preserve the GSE81538 cohort for final evaluation. If local RAM/GPU is insufficient, assign the same fixed run/configuration to a teammate with suitable hardware or reduce the feature count, not the held-out cohort or evaluation rules. We doubt this will be an issue since Angel has access to the makerspacer afterhours as a Superuser.

## 10. Timeline

| Date | Milestone | Owner |
|---|---|---|
| Tue Nov 24 | Checkpoint: pipeline and XGBoost validation baseline recorded; five single-task MLP validation runs are also present |  Everyone  |
| Tue Dec 1 | First deep-model status and responsible-AI discussion post |  Everyone  |
| Mon Dec 7 | MLP, autoencoder, and TabPFN-Wide runs plus feasible ablations complete; interpretation checks in progress |  Everyone  |
| Tue Dec 8 | Draft results and presentation deck ready for rehearsal |  Everyone  |
| Mon Dec 14 | Freeze final model choices, finish report/reproduction check, and prepare slides |  Everyone  |
| Tue Dec 15 | Final report, repository, presentation, and in-person presentations |  Everyone  |

## 11. AI use and references

## Planned use

### Tools


| Tool | For What |
|---|---|
| Claude Code/Gemini Anti-Gravity | Debugging, Scaling Scripts (For use in reproducibility and advoid redundancy) |
| Claude (chat), Gemini (chat) | Explaining concepts and papers, learn best practices that were used in the state of the art models to ensure novelty |



### How we will declare usage

1. **Mark generated code** in a comment or docstring where it lives, for example:

    ```python
    # Drafted with Claude Code; rewritten to fit the scaler on training rows only.
    ```

2. **Read before committing.** The member who commits AI-assisted code has read every line and can explain it at the presentation or in an office-hours meeting.

3. **Review as usual.** AI-assisted changes go through a feature branch and a pull request with one human approval. The PR description says that AI was used and for what.

4. **Check for leakage.** We pay extra attention to anything AI writes that touches splits, scaling, imputation or feature selection. Those must be fit on the training set only.

5. **Log significant uses** in the table below in the same pull request as the change.


## Logging Significant Use

Add one row per **significant** use: anything that produced code, text or a design that ended up in the repository or report. Quick questions that left nothing behind don't need a row.

| Date | Member | Tool | Used for | What we kept | What we changed | Files / PR |
|---|---|---|---|---|---|---|
| 2026-11-24 | Brandon | Claude Code | Copy Single MLP Archicteture for each biomakrer | Structure and code | Type of bio markers | 2.1|
|        |        |        |        |        |        |        |



The full record will be in `docs/ai-usage.md`.

- **References:**
    - Brueffer C, et al. “Clinical value of RNA sequencing-based classifiers for prediction of the five conventional breast cancer biomarkers.” *JCO Precision Oncology*. 2018. [doi:10.1200/PO.17.00135](https://doi.org/10.1200/PO.17.00135).
    - Chen X, et al. “Convolutional neural network for biomarker discovery for triple negative breast cancer with RNA sequencing data.” *Heliyon*. 2023;9:e14819. [doi:10.1016/j.heliyon.2023.e14819](https://doi.org/10.1016/j.heliyon.2023.e14819).
    - Qiu S, Zhao Y, Li X. “Domain adaptation, self-supervision, and generative augmentation enhance GNNs for breast cancer prediction.” *Scientific Reports*. 2026;16:3011. [doi:10.1038/s41598-025-32924-9](https://doi.org/10.1038/s41598-025-32924-9).
    - Zhang D, et al. “Multimodal gene expression deep learning for predicting sentinel lymph node macro-metastasis in early breast cancer.” *Clinical Cancer Research*. 2026. [doi:10.1158/1078-0432.CCR-26-1134](https://doi.org/10.1158/1078-0432.CCR-26-1134).
    - Beebe-Wang N, et al. “Unified AI framework to uncover deep interrelationships between gene expression and Alzheimer's disease neuropathologies.” *Nature Communications*. 2021;12:5369. [doi:10.1038/s41467-021-25680-7](https://doi.org/10.1038/s41467-021-25680-7).
    - Hollmann N, et al. “Accurate predictions on small data with a tabular foundation model.” *Nature*. 2025;637:319–326. [doi:10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6).
    - Kolberg C, et al. “TabPFN-Wide: Continued Pre-Training for Extreme Feature Counts.” 2025. [arXiv:2510.06162](https://arxiv.org/abs/2510.06162).
    - Sundararajan M, Taly A, Yan Q. “Axiomatic Attribution for Deep Networks.” *Proceedings of ICML*. 2017. [arXiv:1703.01365](https://arxiv.org/abs/1703.01365).
    - NCBI GEO. [GSE81538](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81538); [GSE96058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058).

