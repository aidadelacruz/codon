"""Compare every model scored on the held-out test set (GSE81538, 405 tumors).

    make compare_test_all_models            # after held_out_test_mtl.py and notebooks 1.0 / 2.0
    uv run python breast_cancer_mlp/modeling/compare_test_all_models.py --top-input wilcoxon1000

The purpose of this script is to compare the perfomance of all models on the held out test set.

Two figures, five metrics each: test ROC-AUC, balanced accuracy, macro F1, sensitivity and
specificity, per biomarker (ER, PgR, HER2, Ki67, grade).

1. MTL inputs (line chart, like notebook 1.0's 1.0_test_results_finalists.png): every input
   in reports/mtl_test_predictions.csv (all, all_sw, wilcoxon1000), each at its best
   validation setting.

2. Model comparison (bar chart, all_test_comparison.png): the top MTL input against XGBoost (notebook 1.0), the five
   single-task MLPs (2.0 notebooks), TabPFN-Wide (tabpfn_wide.py), and the VAE models (held_out_test_vae.py): the
   unsupervised VAE  + linear probe, the supervised VAE (mtl-mlp head) + linear probe,
   and the supervised VAE (linear heads) + linear probe , unsupervised AE, supervised AE + probe, and PCA-64 + probe.
  The wilcoxon1000 MTL is the one shown in the bar chart. It ranked first on validation by a margin smaller than the seed variation, and it matches the genes the XGBoost and single-task baselines used.
The VAEs and autoencoders use the 5,000 most variable genes.
*NOTE: The separate autoencoder models saved metrics only (one seed, no per-tumor predictions),so their values are point estimates with no CI and are not in the paired differences.

3. Comparison table (all five metrics, per biomarker and their mean): Same data displayed in all_test_comparison.png,
but in table form for reports and more precise comparison.
   The separate autoencoder models saved metrics only (one seed, no per-tumor predictions),
   so their values are point estimates with no CI and are not in the paired differences.
   They use the top-5,000 variance genes (the same genes, in the same order, as var5000).

Inputs are the per-tumor test probabilities each model saved, 3 seeds per model:
    reports/mtl_test_predictions.csv          held_out_test_mtl.py
    reports/1.0_test_predictions.csv          notebook 1.0 (XGBoost finalists)
    reports/2.0_mlp_<target>_test_predictions.csv   notebooks 2.0 (single-task MLPs)
    reports/4.0_tabpfn_<model>_<input>_test_predictions.csv   tabpfn_wide.py (TabPFN-Wide)
    reports/vae_test_predictions.csv          held_out_test_vae.py (VAE finalists)
and the saved test metrics of the separate autoencoder models (table only):
    reports/3.0_ae_linear_probe.csv           notebook 3.0
    reports/3.1_sae_finetuned_test_metrics.csv   notebook 3.1
A missing file leaves that model out, with a warning.

Confidence intervals: 95% percentile bootstrap over test tumors (2,000 resamples), the same
in both figures. The main uncertainty in a test score is which 405 tumors happened to be in
the test set; seeds only change the random starting weights, so seed-to-seed spread
understates it. Each resample draws 405 tumors with replacement, recomputes each metric for
each seed, and averages over seeds. Every model is scored on the same draws (paired), which
also gives a confidence interval for the difference between two models: the fair test of
whether one beats another, which overlapping intervals are not.

Metric definitions (same as evaluate_biomarkers in train_mtl.py and notebook 1.0): binary
targets use threshold 0.5; grade uses one-vs-rest macro ROC-AUC and the argmax class. For
grade, sensitivity is the mean recall over grades 1-3 (identical to balanced accuracy) and
specificity is the mean one-vs-rest specificity. Before bootstrapping, the script checks it
reproduces the ROC-AUC, balanced accuracy and macro F1 each model saved.

Outputs:
    reports/mtl_test_input_metrics.csv          input x target x metric: estimate, 95% CI
    reports/mtl_test_input_differences.csv      paired 95% CI of each input difference
    reports/all_test_comparison.csv             model x target x metric: estimate, 95% CI
    reports/all_test_comparison_differences.csv paired 95% CI of each model difference
    reports/test_comparison_table.csv           model x target x metric (all five metrics):
                                                estimate, 95% CI where available
    reports/test_comparison_table.md            the same, one wide table per metric (best in
                                                bold)
    reports/figures/mtl_test_inputs.png         line chart, MTL inputs
    reports/figures/all_test_comparison.png     bar chart, model comparison
"""

from itertools import combinations
from pathlib import Path
import re
from typing import Annotated

from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import f1_score, roc_auc_score
import typer

from breast_cancer_mlp.config import FIGURES_DIR, RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import FEATURES_DIR
from breast_cancer_mlp.modeling.held_out_test_mtl import (
    TEST_PREDICTIONS_PATH,
    TEST_RESULTS_PATH,
    XGBOOST_TEST_PATH,
    setting_name,
)

TARGETS = ["er", "pgr", "her2", "ki67", "grade"]  # clinical order on the x-axis
TARGET_LABELS = {"er": "ER", "pgr": "PgR", "her2": "HER2", "ki67": "Ki67", "grade": "Grade"}
METRICS = ["roc_auc", "balanced_accuracy", "macro_f1", "sensitivity", "specificity"]
METRIC_LABELS = {
    "roc_auc": "Test ROC-AUC",
    "balanced_accuracy": "Test balanced accuracy",
    "macro_f1": "Test macro F1",
    "sensitivity": "Test sensitivity",
    "specificity": "Test specificity",
}
SAVED_METRICS = ["roc_auc", "balanced_accuracy", "macro_f1"]  # what every model reported
GRADE_COLUMNS = ["grade_1", "grade_2", "grade_3"]
N_BOOT = 2000
THRESHOLD = 0.5

XGBOOST_PREDICTIONS_PATH = REPORTS_DIR / "1.0_test_predictions.csv"
INPUT_METRICS_PATH = REPORTS_DIR / "mtl_test_input_metrics.csv"
INPUT_DIFFS_PATH = REPORTS_DIR / "mtl_test_input_differences.csv"
BASELINES_PATH = REPORTS_DIR / "all_test_comparison.csv"
BASELINE_DIFFS_PATH = REPORTS_DIR / "all_test_comparison_differences.csv"
INPUTS_FIGURE_PATH = FIGURES_DIR / "mtl_test_inputs.png"
BASELINES_FIGURE_PATH = FIGURES_DIR / "all_test_comparison.png"
# held_out_test_vae.py imports this module, so its paths are repeated here
VAE_PREDICTIONS_PATH = REPORTS_DIR / "vae_test_predictions.csv"
VAE_RESULTS_PATH = REPORTS_DIR / "vae_test_results.csv"
AE_PROBE_PATH = REPORTS_DIR / "3.0_ae_linear_probe.csv"
SAE_FINETUNED_PATH = REPORTS_DIR / "3.1_sae_finetuned_test_metrics.csv"
COMPARISON_PATH = REPORTS_DIR / "test_comparison_table.csv"
COMPARISON_MD_PATH = REPORTS_DIR / "test_comparison_table.md"
TABLE_METRICS = METRICS  # same five metrics as all_test_comparison.png

VAE_MODELS = {
    "A": "VAE + probe",
    "B": "Supervised VAE (mtl-mlp head) + probe",
    # arm B with linear heads, added after the first test run (plan: Deviations)
    "Blinear": "Supervised VAE (linear heads) + probe",
}
# separate autoencoder models: table name -> (file, rows to keep). Test split only.
SEPARATE_AE = {
    "PCA-64 + probe": ("3.0_ae_linear_probe.csv", {"input": "PCA (64)"}),
    "AE + probe": ("3.0_ae_linear_probe.csv", {"input": "autoencoder (64)"}),
    "Supervised AE": ("3.1_sae_finetuned_test_metrics.csv", {"cutoff": "0.5"}),
}
SEPARATE_AE_INPUT = "top-5,000 variance genes (= var5000)"
# column order of the comparison table
TABLE_MODELS = [
    "XGBoost",
    "Single-task MLP",
    "MTL MLP",
    *SEPARATE_AE,
    *VAE_MODELS.values(),
    "TabPFN-Wide",
]

# notebook 1.0 / 2.0 names for the same gene sets
BASELINE_GENE_SET = {"wilcoxon1000": "wilcoxon_1000", "all": "all_16056"}
# single-task MLP files (2.0 notebooks): saved metrics and per-tumor predictions per target.
# ER's files also hold an all-genes run (gene_set column); the others are wilcoxon_1000 only.
SINGLE_TASK_RESULTS = {
    "er": "2.0_mlp_er_test_results.csv",
    "pgr": "2.0_mlp_pgr_test.csv",
    "her2": "2.0_mlp_her2_test.csv",
    "ki67": "2.0_mlp_ki67_test.csv",
    "grade": "2.0_mlp_grade_test.csv",
}

# Colors: validated categorical palette (dataviz reference instance), fixed per entity.
# wilcoxon1000 keeps the same blue as "MTL MLP" in the bar chart: it is the same model.
INPUT_ORDER = ["wilcoxon1000", "all", "all_sw"]
INPUT_STYLE = {
    "wilcoxon1000": ("#2a78d6", "o"),
    "all": ("#eb6834", "s"),
    "all_sw": ("#1baf7a", "^"),
}
# bar chart order: ascending model complexity, left to right
MODELS = [
    "XGBoost",
    "Single-task MLP",
    "MTL MLP",
    "PCA-64 + probe",
    "Supervised AE",
    "Supervised VAE (mtl-mlp head) + probe",
    "Supervised VAE (linear heads) + probe",
    "AE + probe",
    "VAE + probe",
    "TabPFN-Wide",
]
# Colors follow the entity (the first five unchanged from earlier figures). Slots 6-8 of the
# reference palette were placed so that every pair of neighbouring bars passes
# validate_palette.js (adjacent pairlist, light mode; worst CVD Delta E 7.2, so value labels
# on every bar are the required secondary encoding). The 9th model goes past the 8-slot
# palette: brown #9c5b16 passes with its neighbours (and stays >= 14.8 normal-vision Delta E
# from every other bar), but under CVD it is close to the green and red bars, so its bars
# also carry a hatch (HATCHES): identity never rests on color alone. TabPFN-Wide keeps its
# violet (#6a4ce2) from comparison_plots.py and adds an opposite hatch so it stays distinct
# from AE + probe (#6250d6).
MODEL_COLORS = {
    "XGBoost": "#eda100",
    "Single-task MLP": "#e87ba4",
    "MTL MLP": "#2a78d6",
    "PCA-64 + probe": "#e34948",
    "Supervised AE": "#008300",
    "Supervised VAE (mtl-mlp head) + probe": "#1baf7a",
    "Supervised VAE (linear heads) + probe": "#9c5b16",
    "AE + probe": "#6250d6",
    "VAE + probe": "#eb6834",
    "TabPFN-Wide": "#6a4ce2",
}
HATCHES = {
    "Supervised VAE (linear heads) + probe": "///",
    "TabPFN-Wide": "\\\\\\",
}
# separate autoencoder files: chart metric -> column (grade has no saved specificity)
SEPARATE_AE_COLUMNS = {
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
    "macro_f1": "macro_f1",
    "sensitivity": "recall",
    "specificity": "specificity",
}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

app = typer.Typer()


# metrics on arrays (to run inside the bootstrap)


def binary_auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney rank sum (ties get average ranks, as in sklearn)."""
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(p)
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def class_metrics(y: np.ndarray, pred: np.ndarray, classes: list[int]) -> dict:
    """Balanced accuracy, macro F1, sensitivity, specificity from hard predictions.

    Binary (classes [0, 1]): sensitivity and specificity of class 1. Multi-class: mean
    recall (= balanced accuracy) and mean one-vs-rest specificity.
    """
    recall, spec, f1 = [], [], []
    for c in classes:
        tp = np.sum((pred == c) & (y == c))
        fn = np.sum((pred != c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        tn = np.sum((pred != c) & (y != c))
        recall.append(tp / (tp + fn) if tp + fn else np.nan)
        spec.append(tn / (tn + fp) if tn + fp else np.nan)
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    if len(classes) == 2:
        sens, specificity = recall[1], spec[1]
    else:
        sens, specificity = np.mean(recall), np.mean(spec)
    return {
        "balanced_accuracy": np.mean(recall),
        "macro_f1": np.mean(f1),
        "sensitivity": sens,
        "specificity": specificity,
    }


def target_metrics(target: str, y: np.ndarray, probs: np.ndarray) -> dict:
    """All five metrics for one target. probs: (n,) for binary, (n, 3) for grade."""
    if target == "grade":
        auc = np.mean([binary_auc((y == c).astype(int), probs[:, c]) for c in range(3)])
        out = class_metrics(y, probs.argmax(axis=1), [0, 1, 2])
    else:
        auc = binary_auc(y, probs)
        out = class_metrics(y, (probs >= THRESHOLD).astype(int), [0, 1])
    return {"roc_auc": auc, **out}


# loading: every model becomes {seed: {target: (y, probs)}} on the same tumors


def input_of(setting: str) -> str:
    """wilcoxon1000_ordinal_do0.1_lr0.001 -> wilcoxon1000."""
    return re.match(r"(.+?)_(ordinal|softmax)", setting).group(1)


def load_test_labels(features_dir: Path) -> pd.DataFrame:
    labels = pd.read_csv(features_dir / "labels.csv", index_col="sample")
    return labels.loc[labels["split"] == "test", TARGETS]


def target_arrays(preds: pd.DataFrame, labels: pd.DataFrame, target: str):
    """(y, probs) on the tumors labelled for `target`, in the order of labels.index."""
    tumors = labels.index[labels[target].notna()]
    missing = tumors.difference(preds.index)
    if len(missing):
        raise ValueError(f"{target}: no prediction for {len(missing)} labelled test tumors")
    if target == "grade":
        y = labels.loc[tumors, target].astype(int).to_numpy() - 1
        return y, preds.loc[tumors, GRADE_COLUMNS].to_numpy(dtype=float)
    y = labels.loc[tumors, target].astype(int).to_numpy()
    return y, preds.loc[tumors, target].to_numpy(dtype=float)


def per_seed(preds: pd.DataFrame, labels: pd.DataFrame, targets=TARGETS) -> dict:
    """{seed: {target: (y, probs)}} from a predictions frame with a seed column."""
    return {
        int(seed): {t: target_arrays(p, labels, t) for t in targets}
        for seed, p in preds.groupby("seed")
    }


def load_mtl(path: Path, labels: pd.DataFrame) -> dict:
    """{input: {seed: {target: (y, probs)}}} from held_out_test_mtl.py's predictions."""
    preds = pd.read_csv(path, index_col="sample")
    preds["input"] = preds["run_name"].map(setting_name).map(input_of)
    preds["seed"] = preds["run_name"].str.extract(r"_seed(\d+)$", expand=False).astype(int)
    return {inp: per_seed(p, labels) for inp, p in preds.groupby("input")}


def load_xgboost(path: Path, labels: pd.DataFrame, gene_set: str) -> dict | None:
    if not path.exists():
        logger.warning(f"{path} not found: run notebook 1.0; XGBoost left out")
        return None
    preds = pd.read_csv(path, index_col="sample")
    return per_seed(preds[preds["gene_set"] == gene_set], labels)


def load_single_task(directory: Path, labels: pd.DataFrame, gene_set: str) -> dict | None:
    """One file per target; merged into {seed: {target: (y, probs)}}."""
    out = {}
    for t in TARGETS:
        path = directory / f"2.0_mlp_{t}_test_predictions.csv"
        if not path.exists():
            logger.warning(f"{path} not found: run notebook 2.0 ({t}); single-task left out")
            return None
        preds = pd.read_csv(path, index_col="sample")
        if "gene_set" in preds:
            preds = preds[preds["gene_set"] == gene_set]
        elif gene_set != "wilcoxon_1000":
            logger.warning(f"single-task {t} only has wilcoxon_1000: single-task left out")
            return None
        for seed, per_target in per_seed(preds, labels, [t]).items():
            out.setdefault(seed, {}).update(per_target)
    return out


def tabpfn_paths(model: str, top_input: str, directory: Path = REPORTS_DIR) -> tuple[Path, Path]:
    """(predictions, saved metrics) written by tabpfn_wide.py --split test."""
    stem = f"4.0_tabpfn_{model}_{top_input}_test"
    return directory / f"{stem}_predictions.csv", directory / f"{stem}.csv"


def load_tabpfn(path: Path, labels: pd.DataFrame) -> dict | None:
    """{seed: {target: (y, probs)}} from tabpfn_wide.py's per-tumor test predictions."""
    if not path.exists():
        logger.warning(f"{path.name} not found: run tabpfn_wide.py --split test; TabPFN left out")
        return None
    return per_seed(pd.read_csv(path, index_col="sample"), labels)


def load_vae(
    predictions_path: Path, results_path: Path, labels: pd.DataFrame, features: str
) -> dict:
    """{table name: {seed: {target: (y, probs)}}} for the arm A and arm B finalists on
    `features`, each checked against the metrics held_out_test_vae.py saved."""
    if not predictions_path.exists():
        logger.warning(f"{predictions_path} not found: run held_out_test_vae.py; VAE left out")
        return {}
    preds = pd.read_csv(predictions_path, index_col="sample")
    saved = pd.read_csv(results_path)
    out = {}
    for arm, name in VAE_MODELS.items():
        p = preds[(preds["arm"] == arm) & (preds["features"] == features)]
        if p.empty:
            tested = sorted(preds.loc[preds["arm"] == arm, "features"].unique())
            raise typer.BadParameter(f"no VAE arm {arm} finalist on {features}; tested: {tested}")
        model = per_seed(p, labels)
        check_reproduces(model, saved[saved["model"] == p["model"].iloc[0]], name, 1e-9)
        out[name] = model
    return out


def load_separate_ae(directory: Path) -> pd.DataFrame:
    """Saved test metrics of the separate autoencoder models (notebooks 3.0 / 3.1), long form
    like ci_table: model, target, metric, estimate (no CI: one seed, no predictions).

    Sensitivity is the saved recall (positive class; grade: mean recall, as here). Grade
    specificity was not saved, so it is NaN, and so is the mean over biomarkers for it."""
    rows = []
    for name, (file, keep) in SEPARATE_AE.items():
        path = directory / file
        if not path.exists():
            logger.warning(f"{path} not found: run its notebook; {name} left out")
            continue
        df = pd.read_csv(path, dtype={k: str for k in keep})
        df = df[df["split"] == "test"]
        for col, value in keep.items():
            df = df[df[col] == value]
        df = df[df["target"].isin(TARGETS)].set_index("target")  # 3.0 also probes PAM50
        if sorted(df.index) != sorted(TARGETS):
            raise ValueError(f"{name}: expected one test row per biomarker in {path}")
        for m, col in SEPARATE_AE_COLUMNS.items():
            for t in TARGETS:
                rows.append({"model": name, "target": t, "metric": m, "estimate": df.loc[t, col]})
            rows.append({"model": name, "target": "mean", "metric": m,
                         "estimate": df.loc[TARGETS, col].mean(skipna=False)})  # fmt: skip
    return pd.DataFrame(rows)


def check_reproduces(model: dict, saved: pd.DataFrame, name: str, tol: float) -> None:
    """Our metrics on the saved predictions must match the metrics the model reported."""
    for seed, per_target in model.items():
        for t, (y, probs) in per_target.items():
            row = saved[(saved["seed"] == seed) & (saved["target"] == t)]
            if row.empty:
                raise ValueError(f"{name}: no saved metrics for {t}, seed {seed}")
            ours = target_metrics(t, y, probs)
            for m in SAVED_METRICS:
                gap = abs(ours[m] - row.iloc[0][m])
                if gap > tol:
                    raise ValueError(
                        f"{name} {t} seed {seed} {m}: {ours[m]:.4f} from the predictions vs "
                        f"{row.iloc[0][m]:.4f} saved. Were the predictions and metrics saved "
                        "by the same run?"
                    )
    logger.info(f"{name}: saved metrics reproduced from its predictions")


def check_sklearn(model: dict) -> None:
    """Spot-check the fast AUC and F1 helpers against sklearn."""
    y, probs = next(iter(model.values()))["er"]
    assert abs(binary_auc(y, probs) - roc_auc_score(y, probs)) < 1e-12
    pred = (probs >= THRESHOLD).astype(int)
    f1 = target_metrics("er", y, probs)["macro_f1"]
    assert abs(f1 - f1_score(y, pred, average="macro")) < 1e-12


# paired bootstrap


def seed_mean(model: dict, target: str, rows: np.ndarray | None = None) -> dict:
    """Metrics for one target averaged over seeds; rows resamples the labelled tumors."""
    vals = []
    for per_target in model.values():
        y, probs = per_target[target]
        if rows is not None:
            y, probs = y[rows], probs[rows]
        vals.append(target_metrics(target, y, probs))
    return pd.DataFrame(vals).mean().to_dict()


def bootstrap(models: dict, labels: pd.DataFrame, n_boot: int, seed: int):
    """Point estimates and paired bootstrap draws for every model, target and metric.

    One draw of the test tumors per resample, shared by all models and targets (paired).
    Each target keeps the drawn tumors that have its label. Also returns the mean over the
    five biomarkers, the summary number held_out_test_mtl.py reports.
    """
    rng = np.random.default_rng(seed)
    known = {t: labels[t].notna().to_numpy() for t in TARGETS}
    # position of each test tumor within each target's labelled subset
    position = {t: np.cumsum(known[t]) - 1 for t in TARGETS}

    point = {(m, t): seed_mean(models[m], t) for m in models for t in TARGETS}
    draws = {(m, t): [] for m in models for t in TARGETS}
    for b in range(n_boot):
        sample = rng.integers(0, len(labels), len(labels))
        for t in TARGETS:
            rows = position[t][sample[known[t][sample]]]
            for m, model in models.items():
                draws[(m, t)].append(seed_mean(model, t, rows))
        if (b + 1) % 500 == 0:
            logger.info(f"bootstrap {b + 1}/{n_boot}")
    draws = {k: pd.DataFrame(v) for k, v in draws.items()}
    for m in models:
        point[(m, "mean")] = pd.DataFrame([point[(m, t)] for t in TARGETS]).mean().to_dict()
        draws[(m, "mean")] = sum(draws[(m, t)] for t in TARGETS) / len(TARGETS)
    return point, draws


def ci_table(names: dict, point: dict, draws: dict, column: str) -> pd.DataFrame:
    """names: {bootstrap key: label in the table}."""
    rows = []
    for key, label in names.items():
        for t in [*TARGETS, "mean"]:
            for m in METRICS:
                lo, hi = np.nanpercentile(draws[(key, t)][m], [2.5, 97.5])
                rows.append(
                    {column: label, "target": t, "metric": m, "estimate": point[(key, t)][m],
                     "ci_low": lo, "ci_high": hi}
                )  # fmt: skip
    return pd.DataFrame(rows)


def difference_table(names: dict, point: dict, draws: dict) -> pd.DataFrame:
    """Paired bootstrap CI of (a - b); a CI excluding 0 means a real gap on this test set."""
    rows = []
    for (ka, a), (kb, b) in combinations(names.items(), 2):
        for t in [*TARGETS, "mean"]:
            for m in METRICS:
                diff = draws[(ka, t)][m] - draws[(kb, t)][m]
                lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                rows.append(
                    {"comparison": f"{a} - {b}", "target": t, "metric": m,
                     "difference": point[(ka, t)][m] - point[(kb, t)][m],
                     "ci_low": lo, "ci_high": hi, "excludes_zero": lo > 0 or hi < 0}
                )  # fmt: skip
    return pd.DataFrame(rows)


def comparison_table(
    table: pd.DataFrame, separate_ae: pd.DataFrame, inputs: dict, n_seeds: dict
) -> pd.DataFrame:
    """TABLE_METRICS of every model, long form, in TABLE_MODELS order.

    table: ci_table output (bootstrapped models); separate_ae: load_separate_ae output.
    inputs / n_seeds: {model: input description / number of seeds}.
    """
    out = pd.concat([table, separate_ae.assign(ci_low=np.nan, ci_high=np.nan)])
    out = out[out["metric"].isin(TABLE_METRICS)]
    out["input"] = out["model"].map(inputs)
    out["n_seeds"] = out["model"].map(n_seeds)
    order = {m: i for i, m in enumerate(TABLE_MODELS)}
    out = out.assign(
        _m=out["model"].map(order),
        _t=out["target"].map({t: i for i, t in enumerate([*TARGETS, "mean"])}),
        _k=out["metric"].map({m: i for i, m in enumerate(TABLE_METRICS)}),
    )
    out = out.sort_values(["_k", "_t", "_m"]).drop(columns=["_m", "_t", "_k"])
    cols = ["metric", "target", "model", "estimate", "ci_low", "ci_high", "input", "n_seeds"]
    return out[cols].reset_index(drop=True)


def comparison_markdown(comp: pd.DataFrame, n_boot: int) -> str:
    """One wide table per metric: rows = biomarkers + mean, columns = models; best in bold."""
    models = [m for m in TABLE_MODELS if m in set(comp["model"])]
    lines = ["# Held-out test set (GSE81538, n = 405): model comparison", ""]
    for m in TABLE_METRICS:
        wide = comp[comp["metric"] == m].pivot(index="target", columns="model", values="estimate")
        wide = wide.loc[[*TARGETS, "mean"], models]
        lines += [f"## {METRIC_LABELS[m]}", ""]
        lines.append("| Biomarker | " + " | ".join(models) + " |")
        lines.append("|---|" + "---:|" * len(models))
        for t, row in wide.iterrows():
            best = row.round(3).max()
            cells = [
                "–" if pd.isna(v) else f"**{v:.3f}**" if round(v, 3) == best else f"{v:.3f}"
                for v in row
            ]
            name = "**Mean**" if t == "mean" else TARGET_LABELS[t]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    first = comp.drop_duplicates("model").set_index("model")
    lines += ["## Models", "", "| Model | Input | Seeds | 95% CI |", "|---|---|---:|---|"]
    for model in models:
        r = first.loc[model]
        ci = "paired bootstrap" if pd.notna(r["ci_low"]) else "none (metrics only)"
        lines.append(f"| {model} | {r['input']} | {int(r['n_seeds'])} | {ci} |")
    lines += [
        "",
        (
            "Estimates are means over seeds. Bold: best in the row (ties at 3 decimals all bold). "
            "Binary targets use threshold 0.5; grade uses one-vs-rest macro ROC-AUC and the "
            "argmax class (balanced accuracy = sensitivity = mean recall over grades 1-3; "
            "specificity = mean one-vs-rest specificity). Mean = mean of the five biomarkers; "
            "– = not saved (grade specificity of the separate autoencoder models, and so their "
            "mean). CIs (in test_comparison_table.csv) are 95% percentile bootstrap "
            f"over test tumors ({n_boot:,} resamples, the same draws for every model); paired "
            "differences are in all_test_comparison_differences.csv. The separate autoencoder "
            "models saved one seed and no per-tumor predictions, so they have no CI and are "
            "not in the paired differences; a gap to them is not tested."
        ),
        "",
    ]
    return "\n".join(lines)


# figures


def style_axis(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_inputs(cis: pd.DataFrame, inputs: list[str], n_boot: int, path: Path) -> None:
    """One panel per metric; lines = MTL inputs; error bars = 95% bootstrap CI."""
    plt.switch_backend("Agg")
    fig, axes = plt.subplots(1, len(METRICS), figsize=(22, 4.4), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    per = cis[cis["target"].isin(TARGETS)]
    low = np.floor(per["ci_low"].min() * 10) / 10
    x = np.arange(len(TARGETS))
    offsets = np.linspace(-0.12, 0.12, len(inputs))
    for ax, m in zip(axes, METRICS):
        style_axis(ax)
        for off, inp in zip(offsets, inputs):
            d = per[(per["input"] == inp) & (per["metric"] == m)].set_index("target").loc[TARGETS]
            color, marker = INPUT_STYLE.get(inp, (INK_2, "D"))
            ax.errorbar(
                x + off, d["estimate"],
                yerr=[d["estimate"] - d["ci_low"], d["ci_high"] - d["estimate"]],
                color=color, marker=marker, markersize=7, linewidth=2, capsize=3,
                elinewidth=1.2, markeredgecolor=SURFACE, markeredgewidth=1.2, label=inp,
            )  # fmt: skip
        ax.set_title(f"{METRIC_LABELS[m]} by biomarker", color=INK, fontsize=11)
        ax.set_xticks(x, [TARGET_LABELS[tg] for tg in TARGETS])
        ax.set_xlabel("Biomarker", color=INK_2, fontsize=9)
        ax.set_ylim(low, 1.0)
    axes[0].set_ylabel("Score", color=INK_2, fontsize=9)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, title="MTL input", loc="upper right", ncol=len(inputs),
               frameon=False, fontsize=9, title_fontsize=9)  # fmt: skip
    fig.suptitle(
        "Multi-task MLP on the held-out test set (GSE81538, n = 405), by input\n"
        "Points: mean over 3 seeds. Error bars: 95% bootstrap CI over test tumors "
        f"({n_boot:,} resamples). Grade: sensitivity = mean recall over grades 1-3.",
        x=0.01, ha="left", color=INK, fontsize=11,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_baselines(
    table: pd.DataFrame, models: list[str], inputs_note: str, n_boot: int, path: Path
) -> None:
    """One panel per metric; groups = biomarkers; bars = models in MODELS order (ascending
    complexity), each labelled with its value. Rows without a CI (the separate autoencoder
    models) get no error bar; a missing value (their grade specificity) is marked n/a."""
    plt.switch_backend("Agg")
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(18, 3.6 * len(METRICS)))
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(len(TARGETS))
    width = 0.86 / len(models)
    for ax, m in zip(axes, METRICS):
        style_axis(ax)
        for j, model in enumerate(models):
            pos = x + (j - (len(models) - 1) / 2) * width
            d = table[(table["model"] == model) & (table["metric"] == m)].set_index("target")
            d = d.loc[TARGETS]
            hatch = HATCHES.get(model)
            # hatch lines take the edge color: white stripes on the fill, no outline change
            ax.bar(pos, d["estimate"].fillna(0), width * 0.86, color=MODEL_COLORS[model],
                   edgecolor=SURFACE, linewidth=1, hatch=hatch, label=model)  # fmt: skip
            has_ci = d["ci_low"].notna().to_numpy()
            if has_ci.any():
                e = d[has_ci]
                ax.errorbar(pos[has_ci], e["estimate"],
                            yerr=[e["estimate"] - e["ci_low"], e["ci_high"] - e["estimate"]],
                            fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)  # fmt: skip
            for p, (_, r) in zip(pos, d.iterrows()):
                if pd.isna(r["estimate"]):
                    ax.text(p, 0.02, "n/a", ha="center", va="bottom", fontsize=7.5,
                            color=INK_2, rotation=90)  # fmt: skip
                    continue
                top = r["ci_high"] if pd.notna(r["ci_high"]) else r["estimate"]
                ax.text(p, top + 0.015, f"{r['estimate']:.3f}", ha="center",
                        va="bottom", fontsize=7.5, color=INK, rotation=90)  # fmt: skip
        ax.set_title(METRIC_LABELS[m], color=INK, fontsize=11, loc="left")
        ax.set_xticks(x, [TARGET_LABELS[tg] for tg in TARGETS])
        ax.set_ylim(0, 1.25)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlim(-0.5, len(TARGETS) - 0.5)
    handles, names = axes[0].get_legend_handles_labels()
    ncol = len(models) if len(models) <= 6 else (len(models) + 1) // 2
    # matplotlib fills legend columns first; reorder so the rows read in bar order
    nrows = -(-len(handles) // ncol)
    order = [
        r * ncol + c for c in range(ncol) for r in range(nrows) if r * ncol + c < len(handles)
    ]
    fig.legend([handles[i] for i in order], [names[i] for i in order], loc="upper center",
               bbox_to_anchor=(0.5, 0.945), ncol=ncol, frameon=False, fontsize=9)  # fmt: skip
    fig.suptitle(
        f"Held-out test set (GSE81538, n = 405): model comparison, {inputs_note}. "
        "Bars left to right: ascending model complexity.\n"
        "Bars: mean over 3 seeds (value on top). Error bars: 95% bootstrap CI over test "
        f"tumors ({n_boot:,} resamples, the same draws for every model).\n"
        f"PCA-64 + probe, Supervised AE and AE + probe: separate autoencoder models on the "
        f"{SEPARATE_AE_INPUT}, one seed, saved metrics only, so no error bar (n/a: grade "
        "specificity not saved).",
        x=0.01, ha="left", color=INK, fontsize=11,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


@app.command()
def main(
    top_input: Annotated[
        str, typer.Option(help="MTL input compared with XGBoost and the single-task MLP.")
    ] = "wilcoxon1000",
    vae_input: Annotated[
        str | None, typer.Option(help="VAE finalists' input (default: same as --top-input).")
    ] = None,
    n_boot: Annotated[int, typer.Option(help="Bootstrap resamples.")] = N_BOOT,
    predictions_path: Path = TEST_PREDICTIONS_PATH,
    results_path: Path = TEST_RESULTS_PATH,
    xgboost_predictions_path: Path = XGBOOST_PREDICTIONS_PATH,
    xgboost_results_path: Path = XGBOOST_TEST_PATH,
    single_task_dir: Annotated[
        Path, typer.Option(help="Folder with the 2.0_mlp_* test CSVs.")
    ] = REPORTS_DIR,
    tabpfn_model: Annotated[
        str, typer.Option(help="TabPFN checkpoint whose test run to include (same input).")
    ] = "wide-v2-5k",
    vae_predictions_path: Path = VAE_PREDICTIONS_PATH,
    vae_results_path: Path = VAE_RESULTS_PATH,
    separate_ae_dir: Annotated[
        Path, typer.Option(help="Folder with the 3.0_ae_* / 3.1_sae_* test CSVs.")
    ] = REPORTS_DIR,
    features_dir: Path = FEATURES_DIR,
):
    if not predictions_path.exists():
        raise typer.BadParameter(f"{predictions_path} not found: run held_out_test_mtl.py")
    labels = load_test_labels(features_dir)

    # MTL inputs
    mtl = load_mtl(predictions_path, labels)
    check_sklearn(next(iter(mtl.values())))
    saved = pd.read_csv(results_path)
    saved["input"] = saved["setting"].map(input_of)
    for inp, model in mtl.items():
        check_reproduces(model, saved[saved["input"] == inp], f"MTL {inp}", 1e-9)
    inputs = [i for i in INPUT_ORDER if i in mtl] + sorted(set(mtl) - set(INPUT_ORDER))

    # baselines on the top input's gene set
    if top_input not in mtl:
        raise typer.BadParameter(f"{top_input!r} was not tested; tested: {sorted(mtl)}")
    gene_set = BASELINE_GENE_SET.get(top_input)
    if gene_set is None:
        raise typer.BadParameter(f"no XGBoost / single-task run on the {top_input} input")
    baselines = {}
    xgb = load_xgboost(xgboost_predictions_path, labels, gene_set)
    if xgb is not None:
        xgb_saved = pd.read_csv(xgboost_results_path)
        # notebook 1.0 rounds its saved metrics to 3 decimals
        check_reproduces(xgb, xgb_saved[xgb_saved["gene_set"] == gene_set], "XGBoost", 5e-4)
        baselines["XGBoost"] = xgb
    single = load_single_task(single_task_dir, labels, gene_set)
    if single is not None:
        st_saved = []
        for name in SINGLE_TASK_RESULTS.values():
            df = pd.read_csv(single_task_dir / name)
            st_saved.append(df[df["gene_set"] == gene_set] if "gene_set" in df else df)
        check_reproduces(single, pd.concat(st_saved), "Single-task MLP", 1e-9)
        baselines["Single-task MLP"] = single
    tabpfn_preds_path, tabpfn_results_path = tabpfn_paths(tabpfn_model, top_input)
    tabpfn = load_tabpfn(tabpfn_preds_path, labels)
    if tabpfn is not None:
        check_reproduces(tabpfn, pd.read_csv(tabpfn_results_path), "TabPFN-Wide", 1e-9)
        baselines["TabPFN-Wide"] = tabpfn
    vae_input = vae_input or top_input
    baselines.update(load_vae(vae_predictions_path, vae_results_path, labels, vae_input))

    # one bootstrap for everything, so every comparison is paired
    point, draws = bootstrap({**mtl, **baselines}, labels, n_boot, RANDOM_SEED)

    input_names = {i: i for i in inputs}
    cis = ci_table(input_names, point, draws, "input")
    cis.to_csv(INPUT_METRICS_PATH, index=False)
    difference_table(input_names, point, draws).to_csv(INPUT_DIFFS_PATH, index=False)
    plot_inputs(cis, inputs, n_boot, INPUTS_FIGURE_PATH)

    model_names = {top_input: "MTL MLP", **{b: b for b in baselines}}
    table = ci_table(model_names, point, draws, "model")
    table.to_csv(BASELINES_PATH, index=False)
    model_diffs = difference_table(model_names, point, draws)
    model_diffs.to_csv(BASELINE_DIFFS_PATH, index=False)
    separate_ae = load_separate_ae(separate_ae_dir)
    chart = pd.concat([table, separate_ae.assign(ci_low=np.nan, ci_high=np.nan)])
    models = [m for m in MODELS if m in set(chart["model"])]
    has_vae = any(v in baselines for v in VAE_MODELS.values())
    top_group = (
        "MLPs, XGBoost and TabPFN-Wide" if "TabPFN-Wide" in baselines else "MLPs and XGBoost"
    )
    if not has_vae:
        inputs_note = f"{top_group} on {top_input}"
    elif vae_input == top_input:
        inputs_note = f"{top_group} and VAEs on {top_input}"
    else:
        inputs_note = f"VAEs on {vae_input}, {top_group} on {top_input}"
    plot_baselines(chart, models, inputs_note, n_boot, BASELINES_FIGURE_PATH)
    logger.success(f"saved {INPUTS_FIGURE_PATH.name} and {BASELINES_FIGURE_PATH.name}")

    # comparison table: bootstrapped models + the separate autoencoder models
    model_inputs = {m: top_input for m in model_names.values()}
    model_inputs |= {v: vae_input for v in VAE_MODELS.values()}
    model_inputs |= {m: SEPARATE_AE_INPUT for m in SEPARATE_AE}
    n_seeds = {model_names[k]: len(v) for k, v in {**mtl, **baselines}.items() if k in model_names}
    n_seeds |= {m: 1 for m in SEPARATE_AE}
    comp = comparison_table(table, separate_ae, model_inputs, n_seeds)
    comp.to_csv(COMPARISON_PATH, index=False)
    COMPARISON_MD_PATH.write_text(comparison_markdown(comp, n_boot))
    logger.success(f"saved {COMPARISON_PATH.name} and {COMPARISON_MD_PATH.name}")

    for m in TABLE_METRICS:
        wide = comp[comp["metric"] == m].pivot(index="target", columns="model", values="estimate")
        cols = [c for c in TABLE_MODELS if c in wide.columns]
        print(f"\n{METRIC_LABELS[m]}:")
        print(wide.loc[[*TARGETS, "mean"], cols].round(3).to_string())

    show = table[table["target"] == "mean"].pivot(index="model", columns="metric")
    print(f"\nMean of the five biomarkers, {inputs_note} (estimate [95% CI]):")
    for model in [m for m in models if m in show.index]:  # bootstrapped only
        cells = [
            f"{m} {show.loc[model, ('estimate', m)]:.3f} "
            f"[{show.loc[model, ('ci_low', m)]:.3f}, {show.loc[model, ('ci_high', m)]:.3f}]"
            for m in METRICS
        ]
        print(f"  {model}: " + " | ".join(cells))
    sig = model_diffs[model_diffs["excludes_zero"]]
    print(f"\nModel differences whose 95% CI excludes 0 ({len(sig)} of {len(model_diffs)}):")
    print(sig.round(3).to_string(index=False) if len(sig) else "none")


if __name__ == "__main__":
    app()
