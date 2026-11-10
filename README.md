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
| **Dataset** | [GSE81538](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81538), see [Data](#data) |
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

3. Confirm it works:

   ```bash
   make check
   ```

You don't need to activate the environment. Put `uv run` in front of commands, such as `uv run jupyter lab`.

## Common commands

Run `make` on its own to list these. On Windows without `make`, use the `uv` commands directly or work in WSL.

| Command | What it does | Without `make` |
|---|---|---|
| `make setup` | First-time setup | `uv sync`, then `uv run pre-commit install` |
| `make requirements` | Install dependencies after a pull | `uv sync` |
| `make format` | Auto-fix style | `uv run ruff check --fix`, then `uv run ruff format` |
| `make check` | Run everything CI runs | `uv run ruff format --check`, `uv run ruff check`, `uv run pytest tests` |
| `make data` | Download the dataset into `data/raw/` | `uv run python breast_cancer_mlp/dataset.py` |
| `make features` | Run the feature step | `uv run python breast_cancer_mlp/features.py` |
| `make train` | Train the model | `uv run python breast_cancer_mlp/modeling/train.py` |

The `features` and `train` steps are still template placeholders until we implement them.

## Data

Data and trained models are **not stored in git**. Only the empty folders are.

- **Source:** NCBI GEO [GSE81538](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81538), the SCAN-B training cohort: RNA-seq of 405 primary breast tumors with consensus ER, PgR, HER2, Ki67, grade and PAM50 labels. Public, no login needed.
- **How to get it:** run `make data` (about 55 MB). It downloads into `data/raw/` and skips files you already have; use `uv run python breast_cancer_mlp/dataset.py --force` to download again.
- **What you get:**
  - `data/raw/GSE81538_gene_expression_405_transformed.csv.gz`: genes x samples (`T1` to `T405`), log2(FPKM + 0.1)
  - `data/raw/GSE81538_series_matrix.txt.gz`: GEO sample metadata
  - `data/interim/sample_metadata.csv`: one row per sample, one column per label, such as `pam50_subtype` and `er_consensus`
- **Rule:** never edit files in `data/raw/` by hand

Check the dataset's terms before sharing it anywhere. Some cancer genomics data is controlled-access.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). In short: pick an issue, work on a branch, open a pull request and get one review.

| If you want to... | Look in... |
|---|---|
| See what needs doing | [GitHub Issues](../../issues) |
| Find out why something was chosen | [docs/decisions.md](docs/decisions.md) |
| See which models have been tried | [reports/experiments.md](reports/experiments.md) |
| Use Claude Code on this repo | [CLAUDE.md](CLAUDE.md), which it reads automatically |

## Project organization

Created with [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) v2.

```
├── .github/              <- CI workflow and pull request template
├── CLAUDE.md             <- Project instructions for Claude Code
├── CONTRIBUTING.md       <- How we work together
├── Makefile              <- Commands such as `make check` and `make train`
├── pyproject.toml        <- Dependencies and tool configuration
├── uv.lock               <- Exact dependency versions, shared by the team
├── data/                 <- Not in git
│   ├── external/         <- Data from third-party sources
│   ├── interim/          <- Intermediate data that has been transformed
│   ├── processed/        <- The final data sets for modeling
│   └── raw/              <- The original, immutable data
├── docs/
│   └── decisions.md      <- Log of team decisions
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
