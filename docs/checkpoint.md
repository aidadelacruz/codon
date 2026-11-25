# Project Checkpoint

## Pipeline

Run `make pipeline` from the repository root. It downloads missing GEO files,
creates or reuses the seed-42 split, trains one multi-output XGBoost baseline
using training data, selects the stopping iteration on validation log loss, and
saves per-target validation metrics to
`reports/pipeline_validation_metrics.csv`.

The split contains 2,618 training and 655 validation tumors from GSE96058, and
405 held-out tumors from GSE81538. Replicate samples are removed before the
split; the held-out cohort uses three-pathologist consensus labels, unlike the
routine clinical labels in GSE96058.

## Numbers

End-to-end XGBoost pipeline validation results (one run, seed 42). F1 is
macro-F1. For binary targets, sensitivity is positive-class recall and
specificity is negative-class recall; for grade, both are macro-averaged
one-vs-rest metrics.

| Target | Labeled validation examples | ROC-AUC | Macro-F1 | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| ER | 615 | 0.9704 | 0.8610 | 0.9701 | 0.8085 |
| PgR | 587 | 0.9292 | 0.7994 | 0.9551 | 0.6267 |
| HER2 | 631 | 0.9394 | 0.8928 | 0.7229 | 0.9909 |
| Ki67 | 310 | 0.8325 | 0.7544 | 0.8287 | 0.6744 |
| Grade | 642 | 0.8662 | 0.6681 | 0.6452 | 0.8381 |

These are one-run results, not a three-seed mean or spread. The historical
three-seed XGBoost and single-task MLP ROC-AUC summaries are in
[experiments/README.md](../experiments/README.md). Full metrics for this run
are saved in [reports/pipeline_validation_metrics.csv](../reports/pipeline_validation_metrics.csv).


## Next

- **Futher experiment planning:** With the baseline pipeline verified, we as a team need to create and document expectations of the models and what they rely on. We are looking into tabfm and ft transformer as well. These plans must be done before running any models as according to the project assignment pdf. 
- **First ablation:** compare the (the multitask one) shared-trunk model with the existing
  single-task MLPs, holding the data split and target-specific evaluation fixed


## Risk

Our AI was trained on hospital data prepared one way (preserved in a chemical called RNAlater and checked by one doctor), and we are testing it on data prepared differently (flash-frozen and checked by three doctors). We will use a visualization tool (PCA) to make sure the AI isn't getting confused by these lab differences instead of looking at the actual biology. We will also check if the AI's accuracy drops compared to how often human doctors agree with each other.
