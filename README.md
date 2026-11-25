# codon

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

An MLP that predicts the breast cancer marker from a RNA sequence.

## Project status

Fill these in as a team, then keep them current.

| | |
|---|---|
| **Team** |Brandon Ram([@brandonaram12](https://github.com/brandonaram12))<br>Angel Torres  <br>Aida de la Cruz  <br>Matin Nazamy |
| **Due dates** | TODO: milestones and final deadline |
| **Prediction target** | TODO: which marker, and how it is labelled |
| **Dataset** | [GSE81538](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81538) and [GSE96058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058), see [Data](#data) |
| **Task tracking** | [GitHub Issues](../../issues) |

## Quick start

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which manages Python and the dependencies:

   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh

   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Clone the repo and set it up. This installs Python 3.12 if you need it, creates `.venv`, installs the locked dependencies and adds the git hooks.

   ```bash
   git clone https://github.com/ccny-csci1910/codon.git
   cd codon
   make setup
   ```

3. Confirm the setup works:

   ```bash
   make check
   ```

4. Run the end-to-end baseline pipeline. It downloads the data if needed, uses the frozen split, fits the XGBoost baseline, and saves validation metrics to `reports/pipeline_validation_metrics.csv`.

   ```bash
   make pipeline
   ```

You don't need to activate the environment. Put `uv run` in front of commands, such as `uv run jupyter lab`.

## Common commands

Run `make` on its own to list these. On Windows without `make`, use the `uv` commands directly or work in WSL.

| Command | What it does | Without `make` |
|---|---|---|
| `make setup` | First-time setup | `uv sync`, then `uv run pre-commit install` |
| `make kernel` | Register the "Python (codon)" Jupyter kernel (part of `make setup`) | `uv run python -m ipykernel install --sys-prefix --name codon --display-name "Python (codon)"` |
| `make requirements` | Install dependencies after a pull | `uv sync` |
| `make format` | Auto-fix style | `uv run ruff check --fix`, then `uv run ruff format` |
| `make check` | Run everything CI runs | `uv run ruff format --check`, `uv run ruff check`, `uv run pytest tests` |
| `make data` | Download both datasets into `data/raw/` | `uv run python breast_cancer_mlp/dataset.py` |
| `make pipeline` | Download data, create/use the fixed split, train the XGBoost baseline, and save validation metrics | `uv sync && uv run python breast_cancer_mlp/dataset.py && uv run python breast_cancer_mlp/split.py && uv run python breast_cancer_mlp/modeling/train.py` |
| `make features` | Run the feature step | `uv run python breast_cancer_mlp/features.py` |
| `make train` | Train the XGBoost baseline and save validation metrics | `uv run python breast_cancer_mlp/modeling/train.py` |

The pipeline uses all genes retained by the frozen split. `make features` separately prepares model inputs for the neural-network experiments.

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
- **Rule:** never edit files in `data/raw/` by hand

Check the dataset's terms before sharing it anywhere. Some cancer genomics data is controlled-access.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). In short: pick an issue, work on a branch, open a pull request and get one review.

| If you want to... | Look in... |
|---|---|
| See what needs doing | [GitHub Issues](../../issues) |
| Find out why something was chosen | [docs/decisions.md](docs/decisions.md) |
| See which models have been tried | [experiments/README.md](experiments/README.md) |


## Project organization

Created with [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) v2.

```
├── .github/              <- CI workflow and pull request template
├── CONTRIBUTING.md       <- How we work together
├── Makefile              <- Commands such as `make check` and `make train`
├── pyproject.toml        <- Dependencies and tool configuration
├── uv.lock               <- Exact dependency versions, shared by the team
├── data/                 <- Not in git
│   ├── README.md         <- Data sources, downloads, sizes and reuse terms
│   ├── external/         <- Data from third-party sources
│   ├── interim/          <- Intermediate data that has been transformed
│   ├── processed/        <- The final data sets for modeling
│   └── raw/              <- The original, immutable data
├── docs/
│   ├── checkpoint.md     <- Checkpoint pipeline, numbers, next steps and risk
│   └── decisions.md      <- Log of team decisions
├── experiments/
│   └── README.md         <- Validation baseline results and experiment log
├── models/               <- Trained models, not in git
├── notebooks/            <- Exploration, named like `1.0-mn-initial-data-exploration`
├── references/           <- Papers, data dictionaries and assignment materials
├── reports/
│   ├── experiments.md    <- Log of model runs and results
│   └── figures/          <- Figures for the report
├── tests/                <- Run with `make test`
└── breast_cancer_mlp/    <- Source code, importable from notebooks
    ├── config.py         <- Shared paths and the random seed
    ├── dataset.py        <- Download or generate data
    ├── features.py       <- Create features for modeling
    ├── modeling/
    │   ├── predict.py    <- Run inference with a trained model
    │   └── train.py      <- Train models
    └── plots.py          <- Create visualizations
```
