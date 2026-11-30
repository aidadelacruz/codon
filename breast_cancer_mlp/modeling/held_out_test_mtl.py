"""Score the best multi-task MLP settings from sweep_mtl.py on the held-out test set.

    make held_out_test_mtl                      # top 2 settings from the sweep, every seed
    uv run python breast_cancer_mlp/modeling/held_out_test_mtl.py --top 3
    uv run python breast_cancer_mlp/modeling/held_out_test_mtl.py --top 1 \
        --features all_sw,wilcoxon1000,all      # best setting of each input

This is the only script that touches the test split. Run it once, after every choice has
been made on validation: looking at test results and then going back to change settings
would leak the test set into model selection.

Finalists are the `top` settings with the highest mean validation ROC-AUC over the five
biomarkers in sweep_mtl.py's results, averaged over seeds (the order of
reports/mtl_sweep_summary.csv). Each finalist is scored once per seed it was swept with, as
notebook 1.0 did for XGBoost, so the test numbers come with a spread across seeds.

A finalist's model is loaded from models/mtl/<run_name>/ if it is there (sweep_mtl.py
--save-models, or train_mtl.py). Otherwise it is retrained with the same settings and seed
and saved there. On a GPU a retrained model can differ slightly from the swept one, so its
own validation score is recorded next to the test results.

Outputs:
    reports/mtl_test_results.csv       one row per finalist, seed and target (test metrics)
    reports/mtl_test_summary.csv       per finalist and target, mean and sd across seeds
    reports/mtl_test_predictions.csv   per-tumor test probabilities, for ROC / calibration plots
"""

import ast
from pathlib import Path
import re
from typing import Annotated

from loguru import logger
import pandas as pd
import torch
import typer

from breast_cancer_mlp.config import REPORTS_DIR
from breast_cancer_mlp.features import FEATURES_DIR, load_features
from breast_cancer_mlp.modeling.mtl import PAM50_CLASSES, to_probabilities
from breast_cancer_mlp.modeling.sweep_mtl import RESULTS_PATH
from breast_cancer_mlp.modeling.train_mtl import (
    MTL_MODELS_DIR,
    SCORED_TARGETS,
    TrainConfig,
    evaluate_biomarkers,
    load_model,
    pick_device,
    predict_logits,
    train,
)

TEST_RESULTS_PATH = REPORTS_DIR / "mtl_test_results.csv"
TEST_SUMMARY_PATH = REPORTS_DIR / "mtl_test_summary.csv"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "mtl_test_predictions.csv"
# XGBoost finalists on the same test split (notebook 1.0), printed alongside for comparison
XGBOOST_TEST_PATH = REPORTS_DIR / "1.0_test_results_finalists.csv"

app = typer.Typer()


def setting_name(run_name: str) -> str:
    """Run name without its seed: pca500_ordinal_do0.1_lr0.001_seed42 -> ..._lr0.001."""
    return re.sub(r"_seed\d+$", "", run_name)


def pick_finalists(
    sweep: pd.DataFrame, top: int, features: list[str] | None = None
) -> list[TrainConfig]:
    """TrainConfigs (every seed) of the `top` settings by mean validation ROC-AUC.

    Same ranking as sweep_mtl.summarize: mean over the five biomarkers within each run, then
    mean over seeds. With `features`, the `top` settings are taken within each named input
    instead (e.g. the best setting for each of all_sw, wilcoxon1000 and all).
    """
    sweep = sweep.assign(setting=sweep["run_name"].map(setting_name))
    if features:
        missing = set(features) - set(sweep["features"])
        if missing:
            raise ValueError(f"inputs not in the sweep results: {sorted(missing)}")
        sweep = sweep[sweep["features"].isin(features)]
    per_run = (
        sweep[sweep["target"].isin(SCORED_TARGETS)]
        .groupby(["features", "setting", "run_name"])["roc_auc"]
        .mean()
    )
    ranking = per_run.groupby(["features", "setting"]).mean().sort_values(ascending=False)
    if features:
        # best `top` per input, inputs in the order given
        chosen = pd.concat([ranking.loc[[f]].head(top) for f in features])
    else:
        chosen = ranking.head(top)
    logger.info("validation ranking (mean ROC-AUC over seeds):\n" + chosen.round(4).to_string())

    fields = TrainConfig.__dataclass_fields__
    finalists = []
    for setting in chosen.index.get_level_values("setting"):
        # one row per run is enough: the config columns repeat across targets
        runs = sweep[sweep["setting"] == setting].drop_duplicates("run_name")
        for _, row in runs.iterrows():
            kwargs = {k: row[k] for k in fields}
            # sweep_mtl.py stored the layer sizes as text, e.g. "(500, 100)"
            kwargs["shared"] = ast.literal_eval(kwargs["shared"])
            kwargs["heads"] = ast.literal_eval(kwargs["heads"])
            # pandas reads ints and bools back as numpy types; TrainConfig wants plain Python
            kwargs = {k: v.item() if hasattr(v, "item") else v for k, v in kwargs.items()}
            finalists.append(TrainConfig(**kwargs))
    return finalists


def model_for(cfg: TrainConfig, features_dir: Path, models_dir: Path, device: torch.device):
    """(model, tasks, validation score): the saved model if present, else retrain and save it."""
    run_dir = models_dir / cfg.name()
    if (run_dir / "model.pt").exists():
        model, ckpt = load_model(run_dir, device)
        logger.info(f"loaded {run_dir}")
        return model, ckpt["tasks"], ckpt["val_score"]
    logger.info(f"no saved model for {cfg.name()}, retraining")
    result = train(cfg, features_dir, models_dir, save=True)
    return result["model"].to(device).eval(), result["model"].tasks, result["val_score"]


def flatten_probabilities(probs: dict, tasks: dict, index: pd.Index) -> pd.DataFrame:
    """One column per output: er, pgr, ... for binary; grade_1..3, pam50_<subtype> for classes."""
    cols = {}
    for t, (kind, _) in tasks.items():
        if kind == "binary":
            cols[t] = probs[t]
        else:
            names = PAM50_CLASSES if t == "pam50" else [1, 2, 3]
            for j, name in enumerate(names):
                cols[f"{t}_{name}"] = probs[t][:, j]
    return pd.DataFrame(cols, index=index)


def overall(results: pd.DataFrame, group: str) -> pd.DataFrame:
    """Mean over the five biomarkers within each seed, then mean and sd over seeds."""
    scored = results[results["target"].isin(SCORED_TARGETS)]
    per_seed = scored.groupby([group, "seed"])[["roc_auc", "balanced_accuracy"]].mean()
    return per_seed.groupby(group).agg(["mean", "std"])


@app.command()
def main(
    top: Annotated[int, typer.Option(help="Number of best validation settings to test.")] = 2,
    features: Annotated[
        str,
        typer.Option(
            help="Comma-separated inputs, e.g. all_sw,wilcoxon1000,all: test the best `top` "
            "settings of each input instead of the best `top` overall."
        ),
    ] = "",
    sweep_results_path: Path = RESULTS_PATH,
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MTL_MODELS_DIR,
    results_path: Path = TEST_RESULTS_PATH,
    summary_path: Path = TEST_SUMMARY_PATH,
    predictions_path: Path = TEST_PREDICTIONS_PATH,
):
    if not sweep_results_path.exists():
        raise typer.BadParameter(f"{sweep_results_path} not found: run sweep_mtl.py first")
    inputs = [f.strip() for f in features.split(",") if f.strip()] or None
    finalists = pick_finalists(pd.read_csv(sweep_results_path), top, inputs)
    device = pick_device()

    rows, predictions = [], []
    for cfg in finalists:
        model, tasks, val_score = model_for(cfg, features_dir, models_dir, device)
        X_test, y_test = load_features(cfg.features, features_dir)["test"]
        logits = predict_logits(model, torch.from_numpy(X_test).to(device))
        probs = to_probabilities(logits, tasks)

        metrics = evaluate_biomarkers(probs, y_test, tasks).reset_index()
        rows.append(
            metrics.assign(
                setting=setting_name(cfg.name()),
                seed=cfg.seed,
                run_name=cfg.name(),
                val_score=val_score,
            )
        )
        predictions.append(
            flatten_probabilities(probs, tasks, y_test.index).assign(run_name=cfg.name())
        )
        mean_auc = metrics.set_index("target").loc[SCORED_TARGETS, "roc_auc"].mean()
        logger.info(f"{cfg.name()} | mean test AUC {mean_auc:.3f}")

    results = pd.concat(rows, ignore_index=True)
    summary = results.groupby(["setting", "target"])[
        ["roc_auc", "balanced_accuracy", "macro_f1"]
    ].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path)
    pd.concat(predictions).to_csv(predictions_path, index_label="sample")
    logger.success(f"saved test results to {results_path.parent}")

    print("\nPer biomarker (mean across seeds):")
    print(summary.round(3).to_string())
    print("\nOverall, mean of the five biomarkers (mean and sd across seeds):")
    print(overall(results, "setting").round(3).to_string())
    if XGBOOST_TEST_PATH.exists():
        print("\nXGBoost baseline on the same test split (notebook 1.0):")
        print(overall(pd.read_csv(XGBOOST_TEST_PATH), "gene_set").round(3).to_string())


if __name__ == "__main__":
    app()
