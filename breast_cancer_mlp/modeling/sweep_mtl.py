"""Run train_mtl.py over a grid of settings and seeds, and rank the settings on validation.

    make sweep_mtl                                   # full grid, 3 seeds (~2 h on an M-series GPU)
    uv run python breast_cancer_mlp/modeling/sweep_mtl.py --features pca500 --seeds 1   # quick look
    uv run python breast_cancer_mlp/modeling/sweep_mtl.py --dry-run                     # count runs only

Every combination in GRID is trained once per seed (RANDOM_SEED, RANDOM_SEED + 1, ...), as
in the XGBoost gene sweep (notebook 1.0). Only the validation split is used; the test split
is left for held_out_test_mtl.py.

Results are appended to RESULTS_PATH after every run, and runs already in that file are
skipped, so the sweep can be stopped and resumed. Delete the file after changing anything
that is not in GRID (e.g. TrainConfig defaults), or old and new runs will be mixed.

Outputs (small CSVs, kept in git like the notebook 1.0 results):
    reports/mtl_sweep_results.csv   one row per run and target: config, best epoch, val metrics
    reports/mtl_sweep_summary.csv   one row per config: mean +/- sd across seeds of the
                                    mean val ROC-AUC (5 biomarkers) and balanced accuracy

Models are not saved by default: an all-gene model is ~30 MB, so the full grid would need
several GB. Pass --save-models to keep them in models/mtl/<run_name>/, or retrain only the
finalists with train_mtl.py.
"""

from dataclasses import asdict
from itertools import product
from pathlib import Path
from typing import Annotated

from loguru import logger
import pandas as pd
import typer

from breast_cancer_mlp.config import RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import FEATURES_DIR
from breast_cancer_mlp.modeling.train_mtl import (
    MTL_MODELS_DIR,
    SCORED_TARGETS,
    TrainConfig,
    train,
)

RESULTS_PATH = REPORTS_DIR / "mtl_sweep_results.csv"
SUMMARY_PATH = REPORTS_DIR / "mtl_sweep_summary.csv"

# Settings to compare; every other TrainConfig field keeps its default.
# Edit here to change the sweep (and delete RESULTS_PATH if a non-GRID default changes).
GRID = {
    # the six inputs from features.py
    "features": ["all", "all_sw", "wilcoxon1000", "wilcoxon1000_sw", "pca500", "pca500_sw"],
    # plain 3-class softmax vs CORAL ordinal (Cao et al. 2020)
    "grade_head": ["softmax", "ordinal"],
    # PAM50 as an auxiliary target (Qiu 2026)
    "pam50": [False, True],
    # MD-AD used 0.1; Qiu 2026 used 0.2-0.4
    "dropout": [0.1, 0.3],
    # at 1e-3 the pca500 model peaked at epoch 2, so a slower rate is compared too
    "lr": [1e-3, 1e-4],
}
# trunk size per input: the ~16k-gene input gets a smaller first layer (see MultiTaskMLP)
SHARED_FOR_ALL_GENES = (256, 100)

app = typer.Typer()


def configs(grid: dict, seeds: list[int]) -> list[TrainConfig]:
    """One TrainConfig per grid combination and seed, seed-major so that a stopped sweep
    has every configuration at the first seed before any at the second."""
    keys = list(grid)
    out = []
    for seed in seeds:
        for values in product(*grid.values()):
            settings = dict(zip(keys, values))
            if settings["features"].startswith("all"):
                settings["shared"] = SHARED_FOR_ALL_GENES
            # name built from every varied setting, so each run has its own name
            name = "_".join(
                [settings["features"], settings["grade_head"]]
                + (["pam50"] if settings["pam50"] else [])
                + [f"do{settings['dropout']}", f"lr{settings['lr']:g}", f"seed{seed}"]
            )
            out.append(TrainConfig(**settings, seed=seed, run_name=name))
    return out


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- sd across seeds of the per-run mean over the five biomarkers, best first.

    Same two-step average as notebook 1.0: mean over targets within each run, then mean and
    sd over seeds. PAM50 is left out so runs with and without it are scored on the same targets.
    """
    setting_cols = list(GRID) + ["shared"]
    scored = results[results["target"].isin(SCORED_TARGETS)]
    per_run = scored.groupby(setting_cols + ["seed"], dropna=False).agg(
        roc_auc=("roc_auc", "mean"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        best_epoch=("best_epoch", "first"),
    )
    summary = per_run.groupby(setting_cols, dropna=False).agg(
        roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        best_epoch_mean=("best_epoch", "mean"),
        n_seeds=("roc_auc", "size"),
    )
    # unrounded, so the order is not decided by rounding ties
    return summary.sort_values("roc_auc_mean", ascending=False).reset_index()


@app.command()
def main(
    # restrict to some inputs, e.g. --features pca500 --features wilcoxon1000
    features: Annotated[
        list[str] | None, typer.Option(help="Only these inputs (default: all in GRID).")
    ] = None,
    seeds: Annotated[int, typer.Option(help="Number of seeds per configuration.")] = 3,
    save_models: Annotated[
        bool, typer.Option(help="Keep each run's model in models/mtl/.")
    ] = False,
    dry_run: Annotated[bool, typer.Option(help="Print the number of runs and stop.")] = False,
    results_path: Path = RESULTS_PATH,
    summary_path: Path = SUMMARY_PATH,
    features_dir: Path = FEATURES_DIR,
    out_dir: Path = MTL_MODELS_DIR,
):
    grid = {**GRID, "features": features or GRID["features"]}
    todo = configs(grid, [RANDOM_SEED + i for i in range(seeds)])

    # resume: skip runs already in the results file
    results = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
    done = set(results["run_name"]) if not results.empty else set()
    todo = [c for c in todo if c.name() not in done]
    logger.info(f"{len(todo)} runs to do ({len(done)} already in {results_path.name})")
    if dry_run:
        return

    for i, cfg in enumerate(todo, 1):
        logger.info(f"[{i}/{len(todo)}] {cfg.name()}")
        result = train(cfg, features_dir, out_dir, save=save_models)
        row = asdict(cfg)
        # tuples -> text so the CSV round-trips and groups cleanly
        row["shared"], row["heads"] = str(cfg.shared), str(cfg.heads)
        metrics = (
            result["val_metrics"]
            .reset_index()
            .assign(**row, best_epoch=result["best_epoch"], val_score=result["val_score"])
        )
        results = pd.concat([results, metrics], ignore_index=True)
        # written after every run so a stopped sweep loses at most one run
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(results_path, index=False)

    if results.empty:
        logger.warning("no results yet")
        return
    summary = summarize(results)
    summary.to_csv(summary_path, index=False)
    logger.success(f"saved {results_path.name} and {summary_path.name} to {summary_path.parent}")
    print(summary.head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    app()
