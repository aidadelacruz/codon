# CLAUDE.md

A four-person student project: an MLP that predicts a breast cancer marker from RNA data. Contributors work irregularly, so changes should be easy to review and explain.

See `README.md` for setup and `CONTRIBUTING.md` for the workflow.

## Commands

- `make setup`: first-time setup
- `make check`: lint, notebook output check and tests. Run this before calling work done.
- `make format`: auto-fix style
- `uv run pytest tests/test_project.py`: run one test file
- `uv add <package>`: add a dependency. Never use `pip install`.

Run Python through `uv run`. There's no need to activate the environment.

## Code layout

- `breast_cancer_mlp/` is the importable package. Pipeline steps are Typer CLIs: `dataset.py`, `features.py`, `modeling/train.py` and `modeling/predict.py`.
- Import paths and `RANDOM_SEED` from `breast_cancer_mlp/config.py` rather than hardcoding them.
- `notebooks/` is for exploration. Reused code belongs in the package.

## Rules

- Never commit anything in `data/` or `models/`, or any secrets. Org rules block force-pushes to `main`, so its history can't be rewritten.
- Don't use a branch named `feedback`. An org rule locks it.
- Treat `data/raw/` as read-only. Write derived data to `data/interim/` or `data/processed/`.
- Work on a branch and merge to `main` through a pull request. Don't push directly to `main`.
- Don't edit a teammate's notebook, and don't hand-edit `uv.lock`.
- Log team-wide decisions in `docs/decisions.md` and comparable model runs in `reports/experiments.md`.
- Never invent results. Metrics in reports must come from a run that actually happened.

## ML pitfalls to check for

RNA data has many more features than samples, which makes leakage easy and results misleadingly good.

- **Split first.** Fit scaling, normalization and feature selection on the training set only.
- **Split by patient.** All samples from one patient must be on the same side of the split.
- **Keep the test set untouched.** Tune on validation data and evaluate on test once.
- **Compare against a baseline.** Report a simple model, such as logistic regression, next to the MLP.
- **Handle class imbalance.** Report more than accuracy, such as AUROC, F1 and per-class results.
- **Keep runs reproducible.** Use `RANDOM_SEED`, and record the seed and config with each result.

## This is coursework

Team members need to understand and defend what they submit, so explain non-obvious choices. Prefer simple code over clever abstractions.
