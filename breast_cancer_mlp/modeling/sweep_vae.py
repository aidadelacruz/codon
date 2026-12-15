"""Run the VAE grid from docs/vae_experiment_plan.md and rank the settings on validation.

    uv run python breast_cancer_mlp/modeling/sweep_vae.py                    # full grid, 3 seeds
    uv run python breast_cancer_mlp/modeling/sweep_vae.py --dry-run          # count runs only
    uv run python breast_cancer_mlp/modeling/sweep_vae.py --features wilcoxon1000 --seeds 1

Grid (plan: Grid and training): 6 inputs x latent {32, 64} x beta {0.1, 1} x arm {A, B}
x 3 seeds = 144 VAE runs, plus arm C (PCA control) once per input and latent size = 12 runs.
Arm Blinear (arm B with linear heads; plan: Deviations) adds 72 runs: --arms Blinear.
Every other VAEConfig field keeps its default. Only training and validation tumors are used;
the test split is left for the held-out test script.

Arm C runs first (seconds each). VAE runs are seed-major, so a stopped sweep has every
setting at the first seed before any at the second.

Results are appended to RESULTS_PATH after every run, and runs already in that file are
skipped, so the sweep can be stopped and resumed. A run that raises an error is logged with
status "failed" and its error message (plan: log every run, including failures) and is
skipped on resume; delete its rows to retry it. Delete the file after changing anything
that is not in GRID (e.g. VAEConfig defaults), or old and new runs will be mixed.

Outputs (small CSVs, kept in git like the MTL sweep):
    reports/vae_sweep_results.csv   one row per run and target: setting, probe val metrics,
                                    best epoch, val R^2, status
    reports/vae_sweep_summary.csv   one row per setting: mean +/- sd across seeds of the probe's
                                    mean val ROC-AUC (5 biomarkers), balanced accuracy, val R^2

Models are not saved by default (an "all" VAE is ~70 MB). Pass --save-models to keep them in
models/vae/<run_name>/, or retrain the finalists with train_vae.py.
"""

from dataclasses import asdict
from itertools import product
from pathlib import Path
from typing import Annotated

from loguru import logger
import numpy as np
import pandas as pd
import typer

from breast_cancer_mlp.config import RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import FEATURES_DIR
from breast_cancer_mlp.modeling.train_mtl import SCORED_TARGETS
from breast_cancer_mlp.modeling.train_vae import (
    VAE_MODELS_DIR,
    VAEConfig,
    pca_control,
    train,
)

RESULTS_PATH = REPORTS_DIR / "vae_sweep_results.csv"
SUMMARY_PATH = REPORTS_DIR / "vae_sweep_summary.csv"

# Settings to compare (plan: Grid and training). Edit here to change the sweep.
GRID = {
    "features": ["all", "wilcoxon1000", "wilcoxon5000", "var1000", "var5000", "pca500"],
    # a smaller and a bigger latent space
    "latent": [32, 64],
    # weak vs standard pull toward the prior
    "beta": [0.1, 1.0],
    # Blinear (arm B with linear heads) was added after the test set was scored (plan: Deviations)
    "arm": ["A", "B", "Blinear"],
}
SETTING_COLS = ["features", "arm", "latent", "beta"]

app = typer.Typer()


def configs(grid: dict, seeds: list[int], overrides: dict) -> list[VAEConfig]:
    """One VAEConfig per grid combination and seed, seed-major."""
    keys = list(grid)
    return [
        VAEConfig(**dict(zip(keys, values)), seed=seed, **overrides)
        for seed in seeds
        for values in product(*grid.values())
    ]


def control_name(features: str, latent: int) -> str:
    return f"{features}_armC_z{latent}"


def metric_rows(result: dict, setting: dict) -> pd.DataFrame:
    """One row per target from a train() or pca_control() result, plus the setting."""
    return (
        result["val_metrics"]
        .reset_index()
        .assign(
            **setting,
            val_score=result["val_score"],
            val_r2=result["val_r2"],
            best_epoch=result.get("best_epoch", np.nan),
            stop_score=result.get("stop_score", np.nan),
            elapsed_s=result["elapsed_s"],
            device=result.get("device", "cpu"),
            status="ok",
            error="",
        )
    )


def failure_row(setting: dict, err: Exception) -> pd.DataFrame:
    return pd.DataFrame([{**setting, "status": "failed", "error": f"{type(err).__name__}: {err}"}])


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- sd across seeds of the per-run mean over the five biomarkers, best first.

    Same two-step average as sweep_mtl.summarize: mean over targets within each run, then
    mean and sd over seeds. Failed runs are left out and counted in n_failed.
    """
    ok = results[(results["status"] == "ok") & results["target"].isin(SCORED_TARGETS)]
    per_run = ok.groupby(SETTING_COLS + ["seed"], dropna=False).agg(
        roc_auc=("roc_auc", "mean"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        val_r2=("val_r2", "first"),
        best_epoch=("best_epoch", "first"),
    )
    summary = per_run.groupby(SETTING_COLS, dropna=False).agg(
        roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        val_r2_mean=("val_r2", "mean"),
        best_epoch_mean=("best_epoch", "mean"),
        n_seeds=("roc_auc", "size"),
    )
    failed = (
        results[results["status"] == "failed"]
        .groupby(SETTING_COLS, dropna=False)["run_name"]
        .nunique()
        .rename("n_failed")
    )
    summary = summary.join(failed, how="left").fillna({"n_failed": 0})
    return summary.sort_values("roc_auc_mean", ascending=False).reset_index()


def append(results: pd.DataFrame, rows: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Add rows and write the file, so a stopped sweep loses at most one run."""
    results = pd.concat([results, rows], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False)
    return results


@app.command()
def main(
    features: Annotated[
        list[str] | None, typer.Option(help="Only these inputs (default: all in GRID).")
    ] = None,
    arms: Annotated[
        list[str] | None,
        typer.Option(help="Only these arms, from A, B, Blinear, C (default: all)."),
    ] = None,
    seeds: Annotated[int, typer.Option(help="Number of seeds per VAE setting.")] = 3,
    max_epochs: Annotated[
        int | None, typer.Option(help="Override VAEConfig.max_epochs (smoke tests only).")
    ] = None,
    warmup: Annotated[
        int | None, typer.Option(help="Override VAEConfig.warmup (smoke tests only).")
    ] = None,
    save_models: Annotated[
        bool, typer.Option(help="Keep each run's model in models/vae/.")
    ] = False,
    dry_run: Annotated[bool, typer.Option(help="Print the number of runs and stop.")] = False,
    results_path: Path = RESULTS_PATH,
    summary_path: Path = SUMMARY_PATH,
    features_dir: Path = FEATURES_DIR,
    out_dir: Path = VAE_MODELS_DIR,
):
    inputs = features or GRID["features"]
    arms = arms or [*GRID["arm"], "C"]
    overrides = {
        k: v for k, v in {"max_epochs": max_epochs, "warmup": warmup}.items() if v is not None
    }
    if overrides:
        logger.warning(f"overriding VAEConfig defaults {overrides}: not the plan's settings")

    # one PCA control per input and latent size; it's deterministic, so no seeds
    controls = [(f, z) for f in inputs for z in GRID["latent"]] if "C" in arms else []
    vae_grid = {**GRID, "features": inputs, "arm": [a for a in GRID["arm"] if a in arms]}
    # several seeds per setting so we can see run-to-run noise
    todo = configs(vae_grid, [RANDOM_SEED + i for i in range(seeds)], overrides)

    results = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
    done = set(results["run_name"]) if not results.empty else set()
    controls = [(f, z) for f, z in controls if control_name(f, z) not in done]
    # skip runs already done so the sweep can resume
    todo = [c for c in todo if c.name() not in done]
    logger.info(
        f"{len(controls)} PCA controls and {len(todo)} VAE runs to do "
        f"({len(done)} already in {results_path.name})"
    )
    if dry_run:
        return

    for f, z in controls:
        setting = {
            "run_name": control_name(f, z),
            "features": f,
            "arm": "C",
            "latent": z,
            "beta": np.nan,
            "seed": RANDOM_SEED,
        }
        try:
            rows = metric_rows(pca_control(f, z, features_dir), setting)
        except Exception as err:  # noqa: BLE001 -- logged, not raised: one failure must not stop the sweep
            logger.exception(f"{setting['run_name']} failed")
            rows = failure_row(setting, err)
        results = append(results, rows, results_path)

    for i, cfg in enumerate(todo, 1):
        logger.info(f"[{i}/{len(todo)}] {cfg.name()}")
        setting = {**asdict(cfg), "run_name": cfg.name()}
        # tuples -> text so the CSV round-trips and groups cleanly
        setting["hidden"], setting["heads"] = str(cfg.hidden), str(cfg.heads)
        try:
            result = train(cfg, features_dir, out_dir, save=save_models)
            rows = metric_rows(result, setting)
        except Exception as err:  # noqa: BLE001
            logger.exception(f"{cfg.name()} failed")
            rows = failure_row(setting, err)
        results = append(results, rows, results_path)

    if results.empty:
        logger.warning("no results yet")
        return
    summary = summarize(results)
    summary.to_csv(summary_path, index=False)
    logger.success(f"saved {results_path.name} and {summary_path.name} to {summary_path.parent}")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    app()
