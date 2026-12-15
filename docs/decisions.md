# Decisions

Newest first. Add an entry when the team picks something other people depend on.

## 2026-11-03: Repo setup

Created with Cookiecutter Data Science v2.3.0, as our professor asked:

```bash
ccds https://github.com/drivendataorg/cookiecutter-data-science
```

Options chosen:

| Option | Choice | Why |
|---|---|---|
| Python | 3.12 | Well supported by ML libraries |
| Environment manager | uv, with `pyproject.toml` | `uv.lock` gives everyone identical dependencies |
| Packages | basic | numpy, pandas, scikit-learn, matplotlib and Jupyter |
| Tests and linting | pytest and ruff | Fast, with almost no configuration |
| Dataset storage | none | Not chosen yet; see the open questions below |
| Docs site | none | Markdown files are enough for this project |
| License | none | Private coursework |

## Open questions

Move each of these into an entry above once it's decided.

- Which marker are we predicting, and how is it labelled?
- Which dataset are we using, and where will the team share it?
- Which framework will the MLP use: PyTorch, or scikit-learn's `MLPClassifier`?
- What is the train/validation/test split strategy?
- Which metric decides the best model?

## 2026-12-15: ER single-task MLP moved to the shared template

`2.0-br-mlp-er` was the first single-task MLP and used its own design: a 512 → 128 trunk
with batch norm and dropout 0.3, AdamW, a cosine schedule with warm-up, gradient clip 5,
patience 30 and `pos_weight`. The other four used the MD-AD template (1,000 → 500 → 100 →
50 → 10, dropout 0.1, He init, hand-added L2 on hidden weights, Adam, batch 20, patience 20,
the same 8-config grid, no class weighting).

The ER notebook is now the same template with `TARGET = "er"`, so the five single-task MLPs
are one controlled design and a fair control for the multi-task MLP. ER loses `pos_weight`,
so its balanced accuracy may fall; class weighting is a later experiment for all five
together, not for ER alone.

The old ER result files (`2.0_mlp_er_val_results.csv`, `2.0_mlp_er_test_results.csv`, the
old predictions and figures) were removed so no comparison mixes the two designs. The new
run writes `2.0_mlp_er_val_grid.csv`, `2.0_mlp_er_test.csv` and
`2.0_mlp_er_test_predictions.csv`, like the other targets. Chosen on validation; the test
cell runs once after the grid.

## 2026-12-08: TabPFN-Wide configuration for the held-out test

Validation ROC-AUC (GSE96058), mean of five biomarkers over seeds 42/43/44:
Wilcoxon top 1,000 = 0.9085; Wilcoxon top 1,000 with sample-wise normalization
(`_sw`) = 0.9086. The difference is well inside the seed-to-seed spread, so the two
inputs tie.

Chose Wilcoxon top 1,000 (plain): it is the same input XGBoost and both MLPs use in
the held-out comparison, so any test difference comes from the model rather than the
normalization, and it adds no extra preprocessing step. Checkpoint `wide-v2-5k`.

Chosen on validation only, before the single GSE81538 test run. Files:
`reports/4.0_tabpfn_wide-v2-5k_wilcoxon1000_val.csv`,
`reports/4.0_tabpfn_wide-v2-5k_wilcoxon1000_sw_val.csv`.