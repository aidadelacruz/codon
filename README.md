# codon

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Predicting five breast-cancer biomarkers (`ER`, `PgR`, `HER2`, `Ki67-high`, and histologic `Grade 1/2/3`) from bulk tumor RNA-seq expression across independent SCAN-B cohorts (`GSE96058` train/validation and `GSE81538` held-out test).

## Project status

| | |
|---|---|
| **Team** | Brandon Ram ([@brandonaram12](https://github.com/brandonaram12))<br>Angel Torres ([@Awesome-Angel715](https://github.com/Awesome-Angel715))<br>Aida de la Cruz ([@aidadelacruz](https://github.com/aidadelacruz))<br>Matin Nazamy ([@MNazamy](https://github.com/MNazamy)) |
| **Due dates** | Nov 24 (Checkpoint: XGBoost + Single-task MLPs) · Dec 1 (First deep model status) · Dec 7 (MTL, AE/SAE, TabPFN-Wide runs) · Dec 8 (Draft deck) · Dec 14 (Model freeze) · Dec 15 (Final report, repo, and presentation) |
| **Prediction target** | Five biomarkers from `16,056` training-filtered genes: `ER`, `PgR`, `HER2`, `Ki67-high` (binary `0/1`; GSE81538 ER/PgR score `> 0` positive, Ki67 `> 20%` high), and Nottingham histologic `Grade` (`1/2/3`); primary metric is 5-target mean ROC-AUC on held-out GSE81538 (`n = 405`) |
| **Dataset** | [GSE81538](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81538) and [GSE96058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058), see [Data](#data) |
| **Task tracking** | [GitHub Issues](../../issues) |

### Team roles and work streams

| Member | GitHub handle | Primary role | Work streams owned |
|---|---|---|---|
| Aida de la Cruz | [@aidadelacruz](https://github.com/aidadelacruz) | Experimentation | Baseline, Deep Model 1 (Multi-Task MLP), Uncertainty & Distribution Shift, Interpretability, Ablation |
| Matin Nazamy | [@MNazamy](https://github.com/MNazamy) | Infrastructure and Reproducibility | Deep Model 2 (AE / SAE / VAE), Uncertainty, Interpretability, Ablation |
| Angel Torres | [@Awesome-Angel715](https://github.com/Awesome-Angel715) | Analysis and Documentation | Deep Model 1 (Multi-Task MLP), Uncertainty, Interpretability, Ablation |
| Brandon Ram | [@brandonaram12](https://github.com/brandonaram12) | Data Engineering | Baseline, Deep Model 3 (TabPFN-Wide), Uncertainty, Interpretability, Ablation |

See [docs/proposal.md](docs/proposal.md) for the full project design and [docs/ai-usage.md](docs/ai-usage.md) for the AI-use disclosure log.

## Main results

Held-out consensus test set (**GSE81538, `n = 405`**). Bootstrapped models run on **Wilcoxon top-1,000 genes** across 3 seeds (`42, 43, 44`); intervals in parentheses/brackets below are 95% percentile bootstrap CIs (`2,000` paired tumor resamples). Separate autoencoder rows (`var5000`, 1 seed) saved point estimates only without per-tumor predictions or CIs. Full per-biomarker tables and paired differences are in [reports/test_comparison_table.md](reports/test_comparison_table.md), [reports/all_test_comparison.csv](reports/all_test_comparison.csv), and [reports/experiments.md](reports/experiments.md).

| Model | Input | Seeds | Test ROC-AUC [95% CI] | Test PR-AUC [95% CI] | Test Balanced Acc [95% CI] | Test Macro-F1 [95% CI] |
|---|---|---:|---|---|---|---|
| **TabPFN-Wide** (`wide-v2-5k`) | `wilcoxon1000` | 3 | **0.939** [0.925, 0.951] | 0.898 [0.882, 0.915] | 0.790 [0.770, 0.809] | 0.795 [0.774, 0.815] |
| **XGBoost** | `wilcoxon1000` | 3 | **0.939** [0.926, 0.950] | **0.900** [0.884, 0.916] | 0.781 [0.761, 0.800] | 0.784 [0.763, 0.804] |
| **PCA-64 + probe** | `var5000` | 1 | 0.935 (no CI) | — | **0.839** (no CI) | **0.817** (no CI) |
| **Supervised AE** (fine-tuned) | `var5000` | 1 | 0.935 (no CI) | — | 0.830 (no CI) | 0.816 (no CI) |
| **AE + probe** | `var5000` | 1 | 0.934 (no CI) | — | 0.836 (no CI) | 0.810 (no CI) |
| **VAE + probe** (Arm A) | `wilcoxon1000` | 3 | 0.923 [0.909, 0.937] | 0.876 [0.858, 0.895] | 0.809 [0.790, 0.826] | 0.782 [0.761, 0.800] |
| **Single-task MLP** (shared MD-AD) | `wilcoxon1000` | 3 | 0.919 [0.904, 0.934] | 0.874 [0.856, 0.892] | 0.764 [0.745, 0.782] | 0.770 [0.750, 0.787] |
| **MTL MLP** (`wilcoxon1000_ordinal`) | `wilcoxon1000` | 3 | 0.910 [0.893, 0.925] | 0.873 [0.853, 0.892] | 0.814 [0.795, 0.831] | 0.769 [0.750, 0.787] |
| **Supervised VAE** (`mtl-mlp` head, Arm B) | `wilcoxon1000` | 3 | 0.900 [0.883, 0.915] | 0.854 [0.832, 0.875] | 0.801 [0.781, 0.819] | 0.808 [0.788, 0.826] |
| **Supervised VAE** (`linear` heads, Arm Blinear) | `wilcoxon1000` | 3 | 0.894 [0.877, 0.910] | 0.852 [0.831, 0.873] | 0.787 [0.767, 0.807] | 0.800 [0.781, 0.819] |

Key takeaways across work streams:
- **Ranking vs operating-point performance:** TabPFN-Wide (`0.939`) and XGBoost (`0.939`) tie on 5-target mean ROC-AUC (`diff = 0.000, 95% CI [-0.004, +0.004]`), while latent/multi-task representations lead on thresholded **balanced accuracy** (`PCA-64` `0.839`, `AE + probe` `0.836`, `Supervised AE` `0.830`, `MTL all_softmax` `0.829`, `MTL wilcoxon1000` `0.814` vs XGBoost `0.781`) because default `0.5` binary thresholds on XGBoost/TabPFN trade specificity (`0.750` / `0.770`) for high sensitivity on imbalanced receptors and low specificity on Ki67 (`0.403` / `0.433`).
- **MTL `all_softmax` vs Grade-2 ordinal collapse:** Using all `16,056` genes with a `softmax` Grade head (`all_softmax_do0.3_lr0.001`) eliminates CORAL threshold crossing (`Grade` macro-F1 improves from `0.412` on `wilcoxon1000_ordinal` to `0.676`), raising 5-target test ROC-AUC to `0.920`, balanced accuracy to `0.829`, and macro-F1 to `0.825` (`reports/mtl_test_summary.csv`).
- **Unsupervised vs supervised VAE:** On `wilcoxon1000`, unsupervised `VAE-A` (`0.923`) outperforms supervised `VAE-B` (`0.900`, `+0.023` CI excludes 0) and `VAE-Blinear` (`0.894`, `+0.029` CI excludes 0), while cohort-separability probes show `var1000`/`var5000` encode far less GSE96058-vs-GSE81538 batch shift (`0.659–0.778` AUC) than `wilcoxon1000` (`0.919–0.990`).
- **Interpretability & survival:** Integrated Gradients pass Kaiming weight-randomization sanity checks (`|rho_signed| <= 0.037`) and top-k deletion (`top-5%` `|delta_logit|` `1.88x–5.36x` random), recovering `ESR1`, `PGR`, `ERBB2`, and `MKI67` among top drivers, while model-pathology disagreement on GSE96058 predicts worse overall survival under endocrine-only therapy (`HR = 2.73`, `p = 9.9e-5` for `wilcoxon1000_ordinal`).

## Quick start

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which manages Python and the dependencies:

   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh

   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Clone the repo and set it up. This installs Python 3.12 if needed, creates `.venv`, installs the locked dependencies, registers git hooks, and registers the Jupyter kernel:

   ```bash
   git clone https://github.com/ccny-csci1910/codon.git
   cd codon
   make setup
   # Optional: install optional TabPFN-Wide dependency group if re-running tabpfn_wide.py
   uv sync --group tabpfn
   ```

3. Confirm tests and code checks pass:

   ```bash
   make check
   ```

4. Reproduce the end-to-end results in exact dependency order (raw data, splits, and model weights are not stored in git):

   ```bash
   # 1. Data, frozen seed-42 split (2,618 train / 655 val / 405 test), and training-only features
   make data
   make split
   make features

   # 2. Baseline pipeline (XGBoost smoke validation metrics) + baseline & AE/SAE notebooks
   make train
   uv run jupyter nbconvert --to notebook --execute --inplace \
     notebooks/1.0-model-xgboost.ipynb \
     notebooks/2.0-br-mlp-er.ipynb \
     notebooks/2.0-br-mlp-pgr.ipynb \
     notebooks/2.0-br-mlp-her2.ipynb \
     notebooks/2.0-br-mlp-ki67.ipynb \
     notebooks/2.0-br-mlp-grade.ipynb \
     notebooks/2.1-br-mlp-comparison.ipynb \
     notebooks/3.0-mn-embedding-auto-encoder.ipynb \
     notebooks/3.1-mn-embedding-supervised-ae.ipynb

   # 3. Multi-Task MLP sweep, frozen held-out test, survival disagreement, probes, sanity & IG error analysis
   make sweep_mtl
   make held_out_test_mtl
   make probe_mtl
   make sanity_checks_mtl
   make survival_analysis_mtl
   make gene_analysis_mtl
   make gene_analysis_mtl_val
   make gene_analysis_mtl_test

   # 4. Variational Autoencoder sweep, held-out test, and cohort latent analysis
   make sweep_vae
   make held_out_test_vae
   make latent_analysis_vae

   # 5. TabPFN-Wide validation and held-out test (requires `uv sync --group tabpfn` + HuggingFace weights)
   uv run python breast_cancer_mlp/modeling/tabpfn_wide.py --features wilcoxon1000 --split val
   uv run python breast_cancer_mlp/modeling/tabpfn_wide.py --features wilcoxon1000_sw --split val
   uv run python breast_cancer_mlp/modeling/tabpfn_wide.py --features wilcoxon1000 --split test

   # 6. Unified paired-bootstrap comparison tables & slide/report figures + final test/lint verification
   make compare_test_all_models
   make comparison_plots
   make check
   ```

You don't need to activate the environment. Put `uv run` in front of commands, such as `uv run jupyter lab`.

### Clean-clone reproducibility check

- **Status:** Verified on a clean clone (`main` commit `50a237a`, `2026-12-15`).
- **Who:** Angel Torres ([@Awesome-Angel715](https://github.com/Awesome-Angel715)) — member who did not write the `XGBoost`, `VAE`, or `TabPFN-Wide` training code.
- **When:** `2026-12-15` (`16:35–17:29 EST`) on Linux (`x86_64`, `uv` locked environment, NVIDIA RTX 4070 CUDA + CPU), cloning `https://github.com/ccny-csci1910/codon.git` fresh into `~/Documents/Reproduce Run Proof/codon`.
- **Commands executed:** `make setup` -> `make check` (`32/32` pytest pass) -> `make data && make split && make features` -> `make train` -> `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/1.0-model-xgboost.ipynb` -> `make held_out_test_vae` (retrained all 18 VAE finalists x 3 seeds + Arm C PCA controls from scratch) -> `make compare_test_all_models` (paired 2,000-resample bootstrap check).
- **Difference observed vs. committed Main Results table (`50a237a`, held-out GSE81538 `n = 405`):**
  - **XGBoost (`wilcoxon1000`, 3 seeds):** `ROC-AUC` `0.9392 -> 0.9409` (`+0.0017`), `PR-AUC` `0.9003 -> 0.9027` (`+0.0024`), `Balanced Acc` `0.7807 -> 0.7817` (`+0.0009`), `Macro-F1` `0.7843 -> 0.7861` (`+0.0017`).
  - **VAE + probe (`Arm A, wilcoxon1000`, 3 seeds):** `ROC-AUC` `0.9234 -> 0.9262` (`+0.0027`), `PR-AUC` `0.8762 -> 0.8755` (`-0.0007`), `Balanced Acc` `0.8089 -> 0.8039` (`-0.0050`), `Macro-F1` `0.7817 -> 0.7794` (`-0.0024`).
  - **Supervised VAE (`mtl-mlp` head, `Arm B, wilcoxon1000`, 3 seeds):** `ROC-AUC` `0.9002 -> 0.8974` (`-0.0028`), `PR-AUC` `0.8535 -> 0.8522` (`-0.0013`), `Balanced Acc` `0.8011 -> 0.7982` (`-0.0030`), `Macro-F1` `0.8085 -> 0.8058` (`-0.0027`).
  - **Supervised VAE (`linear` heads, `Arm Blinear, wilcoxon1000`, 3 seeds):** `ROC-AUC` `0.8940 -> 0.8943` (`+0.0003`), `PR-AUC` `0.8522 -> 0.8472` (`-0.0051`), `Balanced Acc` `0.7871 -> 0.7990` (`+0.0119`), `Macro-F1` `0.8005 -> 0.8074` (`+0.0069`).
  - **PCA-64 (`var5000`) & PCA-32 (`wilcoxon1000`) deterministic controls:** `0.000000` `ROC-AUC` difference (`0.935243` and `0.937004` reproduced identically).
  - **Takeaway:** All reproduced rankings and paired bootstrap conclusions match within `±0.003` ROC-AUC (`<= 0.012` across thresholded metrics from cross-GPU non-determinism on retrained VAEs and CPU floating-point ordering in XGBoost). Note: scripts using pre-committed sweep CSVs (`sweep_mtl.py`, `sweep_vae.py`, `1.0` sweep cell, `tabpfn_wide.py`) skip already-saved grid rows by design unless reset/passed `--fresh`.

## Common commands

Run `make` on its own to list all rules. On Windows without `make`, use the `uv` commands directly or work in WSL.

| Command | What it does | Without `make` |
|---|---|---|
| `make setup` | First-time setup (add `uv sync --group tabpfn` for TabPFN-Wide) | `uv sync`, then `uv run pre-commit install` |
| `make kernel` | Register the "Python (codon)" Jupyter kernel (part of `make setup`) | `uv run python -m ipykernel install --sys-prefix --name codon --display-name "Python (codon)"` |
| `make requirements` | Install dependencies after a pull | `uv sync` |
| `make format` | Auto-fix style | `uv run ruff check --fix`, then `uv run ruff format` |
| `make check` | Run everything CI runs (format, lint, pytest) | `uv run ruff format --check && uv run ruff check && uv run pytest tests` |
| `make data` | Download both GEO datasets into `data/raw/` | `uv run python breast_cancer_mlp/dataset.py` |
| `make split` | Build/verify fixed seed-42 split (`data/splits/split_assignments.csv`) | `uv run python breast_cancer_mlp/split.py` |
| `make features` | Create training-only feature matrices in `data/processed/features/` | `uv run python breast_cancer_mlp/features.py` |
| `make pipeline` | Download data, create/use fixed split, train XGBoost baseline | `uv sync && uv run python breast_cancer_mlp/dataset.py && uv run python breast_cancer_mlp/split.py && uv run python breast_cancer_mlp/modeling/train.py` |
| `make train` | Train XGBoost baseline and save validation metrics | `uv run python breast_cancer_mlp/modeling/train.py` |
| `make autoencoder` | Sweep denoising AE grid on validation (notebook 3.1 runs Supervised AE) | `uv run python breast_cancer_mlp/modeling/autoencoder.py` |
| `make sweep_mtl` | Sweep 96 Multi-Task MLP configs x 3 seeds (`288` fits) | `uv run python breast_cancer_mlp/modeling/sweep_mtl.py` |
| `make held_out_test_mtl` | Score frozen MTL finalists once on GSE81538 test | `uv run python breast_cancer_mlp/modeling/held_out_test_mtl.py` |
| `make probe_mtl` | Train missing checkpoints + linear probes on MTL shared trunk (`val`) | `uv run python breast_cancer_mlp/modeling/probe_mtl.py` |
| `make sanity_checks_mtl` | Run Kaiming randomization + top-k IG gene deletion checks (`val`) | `uv run python breast_cancer_mlp/modeling/sanity_checks_mtl.py` |
| `make survival_analysis_mtl` | Survival analysis of model-pathology disagreement on GSE96058 | `uv run python breast_cancer_mlp/modeling/survival_analysis_mtl.py` |
| `make gene_analysis_mtl` | Integrated Gradients + GSEA on cross-fitted survival models | `uv run python breast_cancer_mlp/modeling/gene_analysis_mtl.py --mode crossfit` |
| `make gene_analysis_mtl_val` | Confirmatory validation IG + Grade-2 collapse + error debugging | `uv run python breast_cancer_mlp/modeling/gene_analysis_mtl.py --mode val` |
| `make gene_analysis_mtl_test` | Held-out test IG + cutoff + cohort PC shift error analysis | `uv run python breast_cancer_mlp/modeling/gene_analysis_mtl.py --mode test --confirm-freeze` |
| `make sweep_vae` | Sweep VAE grid (Arms A, B, Blinear + PCA Arm C, `336` fits) | `uv run python breast_cancer_mlp/modeling/sweep_vae.py` |
| `make held_out_test_vae` | Score VAE finalists + PCA controls once on GSE81538 test | `uv run python breast_cancer_mlp/modeling/held_out_test_vae.py` |
| `make latent_analysis_vae` | VAE cohort separability probes and latent t-SNE figures | `uv run python breast_cancer_mlp/modeling/latent_analysis_vae.py` |
| `make tabpfn_wide` | Run TabPFN-Wide (`uv sync --group tabpfn`) | `uv run python breast_cancer_mlp/modeling/tabpfn_wide.py` |
| `make compare_test_all_models` | Paired bootstrap comparison, secondary metrics, shift, and ablations | `uv run python breast_cancer_mlp/modeling/compare_test_all_models.py` |
| `make comparison_plots` | Generate slide- and report-sized comparison figures | `uv run python breast_cancer_mlp/modeling/comparison_plots.py` |

## Data

Raw data and trained models are **not stored in git**. The data folder structure and documentation are tracked.

- **Source:** two public NCBI GEO datasets from the same Swedish study (SCAN-B), sequenced and processed the same way. No login needed.

  | Dataset | Tumors | Labels |
  |---|---|---|
  | [GSE81538](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81538) | 405 | Three-pathologist consensus: ER/PgR scores 0 to 3, HER2 0/1, Ki67 %, grade 1 to 3, PAM50 subtype |
  | [GSE96058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058) | 3,273, plus 136 duplicates | Routine clinical pathology: ER/PgR/HER2/Ki67 as 0/1 with some missing, grade G1 to G3, PAM50 subtype, plus age, tumor size, lymph nodes, survival and treatment |

- **How to get it:** run `make data` (about 647 MB). It downloads any file missing from `data/raw/` and skips the rest. To download a file again, delete it and rerun. See [data/README.md](data/README.md) for exact URLs, file sizes, download dates, and terms.
- **What you get**, for each dataset:
  - `data/raw/<GSE>_gene_expression_*_transformed.csv.gz`: genes x samples, log2(FPKM + 0.1)
  - `data/raw/<GSE>*_series_matrix.txt.gz`: GEO sample metadata. Load it as a table with `load_metadata("GSE81538")` from `breast_cancer_mlp/metadata.py`
- **Both datasets as one table:** `X, labels = load_combined()` from `breast_cancer_mlp/metadata.py` gives 3,678 tumors x 18,213 shared genes, with labels coded the same way (`er`, `pgr`, `her2` as 0/1, `grade` 1 to 3, `pam50`) and a `dataset` column for splitting. It already takes care of the points below.
- **Before combining the two datasets:**
  - **Duplicates:** GSE96058 includes 136 tumors sequenced twice (named like `F3265repl`). `load_combined` removes the replicate samples before splitting so each tumor appears once.
  - **Genes:** the files list different genes (18,802 vs 30,865). Use the 18,213 they share.
  - **Labels:** they're coded differently. ER/PgR in GSE81538 are scores 0 to 3 (score > 0 counts as positive); grade is 1 to 3 in GSE81538 and G1 to G3 in GSE96058.
  - **Model outputs:** the `*_prediction_mgc` and `*_prediction_sgc` columns are predictions from the original paper's models. Don't use them as labels or features.
- **Rule:** never edit files in `data/raw/` by hand.

Check the dataset's terms before sharing it anywhere. Some cancer genomics data is controlled-access.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). In short: pick an issue, work on a branch, open a pull request and get one review.

| If you want to... | Look in... |
|---|---|
| See what needs doing | [GitHub Issues](../../issues) |
| Find out why something was chosen | [docs/decisions.md](docs/decisions.md) |
| See which models have been tried | [experiments/README.md](experiments/README.md) and [reports/experiments.md](reports/experiments.md) |
| Inspect final held-out test metrics | [reports/test_comparison_table.md](reports/test_comparison_table.md) |

## Project organization

Created with [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) v2. Note: in keeping with CCDS module packaging, the Python package directory **`breast_cancer_mlp/`** serves as `src/` (configured in `pyproject.toml` so scripts, tests, and notebooks import `breast_cancer_mlp.*` directly without path hacks).

```text
├── .github/                              <- CI workflow (`ruff` + `pytest`) and pull request template
├── CONTRIBUTING.md                       <- Branching, review, and AI-disclosure rules
├── Makefile                              <- Reproducible CLI shortcuts (`make check`, `make sweep_mtl`, etc.)
├── pyproject.toml                        <- Dependencies, optional `tabpfn` group, and `ruff`/`pytest` config
├── uv.lock                               <- Locked dependency versions shared across the team
├── data/                                 <- Data artifacts (gitignored except README.md)
│   ├── README.md                         <- GEO URLs, file sizes, checksums, and reuse terms
│   ├── external/                         <- Data from third-party sources
│   ├── interim/                          <- Intermediate datasets
│   ├── processed/features/               <- Saved training-only feature matrices (`.npz` + `labels.csv`)
│   ├── raw/                              <- Original immutable GEO files
│   └── splits/                           <- Frozen seed-42 split (`split_assignments.csv`)
├── docs/
│   ├── ai-usage.md                       <- AI tool disclosure log
│   ├── checkpoint.md                     <- Checkpoint pipeline summary, metrics, and risks
│   ├── decisions.md                      <- Architectural and experimental decisions log
│   ├── interpretability_plan.md          <- IG + survival + GSEA validation protocol
│   ├── proposal.md                       <- Original project proposal, roles, and timeline
│   └── vae_experiment_plan.md            <- Pre-registered VAE experiment plan and deviations
├── experiments/
│   └── README.md                         <- Per-work-stream validation & test experiment log
├── models/                               <- Saved model checkpoints (not in git; under `mtl/`, `features/`)
├── notebooks/                            <- Exploratory & baseline/AE training notebooks (`1.0`–`3.1`)
├── references/                           <- Papers and assignment reference materials
├── reports/
│   ├── *.csv                             <- Saved validation/test metrics, predictions, CIs, and IG tables
│   ├── experiments.md                    <- Comprehensive run-by-run experiments summary
│   ├── test_comparison_table.md          <- Final wide held-out test comparison across all models
│   └── figures/                          <- Report and presentation PNG figures
├── tests/
│   ├── test_debug_mtl.py                 <- Unit tests for MultiTaskMLP and masked/CORAL losses
│   ├── test_deliverables_mtl.py          <- Unit tests for probes, IG sanity checks, and comparisons
│   ├── test_project.py                   <- Environment smoke tests
│   └── test_vae.py                       <- Unit tests for VAE arms, objectives, and PCA controls
└── breast_cancer_mlp/                    <- Source package (serves as CCDS `src/`)
    ├── config.py                         <- Shared paths (`DATA_DIR`, `REPORTS_DIR`, `FIGURES_DIR`) & `RANDOM_SEED`
    ├── dataset.py                        <- Download raw GEO datasets (`make data`)
    ├── features.py                       <- Training-only gene selection, PCA, and feature export
    ├── metadata.py                       <- Parse GEO metadata, remove replicates, harmonize labels
    ├── plots.py                          <- Shared plotting utilities
    ├── split.py                          <- Stratified seed-42 split and training expression filter
    └── modeling/
        ├── autoencoder.py                <- Denoising autoencoder grid and linear probes
        ├── compare_test_all_models.py    <- Paired bootstrap comparison, PR-AUC, shift, ablations, tables
        ├── comparison_plots.py           <- Slide- and report-sized comparison dot & forest plots
        ├── gene_analysis_mtl.py          <- IG attributions, GSEA, Grade-2 collapse & cutoff/PCA error analysis
        ├── held_out_test_mtl.py          <- Frozen Multi-Task MLP evaluation on GSE81538
        ├── held_out_test_vae.py          <- Frozen VAE finalists + PCA controls on GSE81538
        ├── latent_analysis_vae.py        <- VAE cohort separability and latent t-SNE visualizations
        ├── mtl.py                        <- `MultiTaskMLP`, CORAL ordinal head, and masked multi-task losses
        ├── probe_mtl.py                  <- Linear probes on frozen MTL shared-trunk representations
        ├── sanity_checks_mtl.py          <- Weight randomization and top-k gene deletion IG sanity checks
        ├── supervised_autoencoder.py     <- Supervised autoencoder training and fine-tuning helpers
        ├── survival_analysis_mtl.py      <- Cross-fitted survival analysis of model-pathology disagreement
        ├── sweep_mtl.py                  <- 96-config Multi-Task MLP validation sweep
        ├── sweep_vae.py                  <- 144-run VAE + PCA control validation sweep
        ├── tabpfn_wide.py                <- Frozen TabPFN-Wide in-context classifier
        ├── train.py                      <- XGBoost baseline pipeline (`make pipeline`)
        ├── train_mtl.py                  <- Single Multi-Task MLP training CLI
        ├── train_vae.py                  <- Single VAE / PCA control training CLI
        └── vae.py                        <- Variational autoencoder architectures and ELBO objectives
```
