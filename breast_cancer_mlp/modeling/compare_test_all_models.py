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
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
import typer

from breast_cancer_mlp.config import FIGURES_DIR, RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import FEATURES_DIR
from breast_cancer_mlp.modeling.held_out_test_mtl import (
    TEST_PREDICTIONS_PATH,
    TEST_RESULTS_PATH,
    XGBOOST_TEST_PATH,
    setting_name,
)
from breast_cancer_mlp.modeling.sweep_mtl import RESULTS_PATH as SWEEP_RESULTS_PATH
from breast_cancer_mlp.modeling.sweep_vae import RESULTS_PATH as VAE_SWEEP_RESULTS_PATH

TARGETS = ["er", "pgr", "her2", "ki67", "grade"]  # clinical order on the x-axis
TARGET_LABELS = {"er": "ER", "pgr": "PgR", "her2": "HER2", "ki67": "Ki67", "grade": "Grade"}
METRICS = ["roc_auc", "pr_auc", "balanced_accuracy", "macro_f1", "sensitivity", "specificity"]
METRIC_LABELS = {
    "roc_auc": "Test ROC-AUC",
    "pr_auc": "Test PR-AUC",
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
XGBOOST_VAL_SWEEP_PATH = REPORTS_DIR / "1.0_gene_sweep_results.csv"
INPUT_METRICS_PATH = REPORTS_DIR / "mtl_test_input_metrics.csv"
INPUT_DIFFS_PATH = REPORTS_DIR / "mtl_test_input_differences.csv"
BASELINES_PATH = REPORTS_DIR / "all_test_comparison.csv"
BASELINE_DIFFS_PATH = REPORTS_DIR / "all_test_comparison_differences.csv"
PER_CLASS_PATH = REPORTS_DIR / "mtl_per_class_metrics.csv"
GRADE_CM_PATH = REPORTS_DIR / "mtl_grade_confusion_matrices.csv"
VAL_TEST_SHIFT_PATH = REPORTS_DIR / "mtl_val_vs_test_shift.csv"
ABLATIONS_PATH = REPORTS_DIR / "mtl_ablations.csv"
INPUTS_FIGURE_PATH = FIGURES_DIR / "mtl_test_inputs.png"
BASELINES_FIGURE_PATH = FIGURES_DIR / "all_test_comparison.png"
PR_CURVES_FIGURE_PATH = FIGURES_DIR / "mtl_pr_curves.png"
GRADE_CM_FIGURE_PATH = FIGURES_DIR / "mtl_grade_confusion_matrices.png"
SHIFT_FIGURE_PATH = FIGURES_DIR / "mtl_val_vs_test_shift.png"
ABLATIONS_FIGURE_PATH = FIGURES_DIR / "mtl_ablations.png"
# held_out_test_vae.py imports this module, so its paths are repeated here
VAE_PREDICTIONS_PATH = REPORTS_DIR / "vae_test_predictions.csv"
VAE_RESULTS_PATH = REPORTS_DIR / "vae_test_results.csv"
AE_PROBE_PATH = REPORTS_DIR / "3.0_ae_linear_probe.csv"
SAE_FINETUNED_PATH = REPORTS_DIR / "3.1_sae_finetuned_test_metrics.csv"
COMPARISON_PATH = REPORTS_DIR / "test_comparison_table.csv"
COMPARISON_MD_PATH = REPORTS_DIR / "test_comparison_table.md"
TABLE_METRICS = ["roc_auc", "balanced_accuracy", "macro_f1", "sensitivity", "specificity"]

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
# All five use the shared MD-AD template and the wilcoxon_1000 genes only.
SINGLE_TASK_RESULTS = {
    "er": "2.0_mlp_er_test.csv",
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


def binary_ap(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision (PR-AUC), matching sklearn.metrics.average_precision_score."""
    n_pos = int(y.sum())
    if n_pos == 0:
        return np.nan
    order = np.argsort(-p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]
    distinct = np.r_[np.flatnonzero(np.diff(p_sorted)), len(p_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (1 + distinct) - tps
    recall = tps / n_pos
    precision = tps / (tps + fps)
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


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
    """All six metrics for one target. probs: (n,) for binary, (n, 3) for grade."""
    if target == "grade":
        auc = np.mean([binary_auc((y == c).astype(int), probs[:, c]) for c in range(3)])
        pr_auc = np.mean([binary_ap((y == c).astype(int), probs[:, c]) for c in range(3)])
        out = class_metrics(y, probs.argmax(axis=1), [0, 1, 2])
    else:
        auc = binary_auc(y, probs)
        pr_auc = binary_ap(y, probs)
        out = class_metrics(y, (probs >= THRESHOLD).astype(int), [0, 1])
    return {"roc_auc": auc, "pr_auc": pr_auc, **out}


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
    """Spot-check the fast AUC, PR-AUC, and F1 helpers against sklearn."""
    y, probs = next(iter(model.values()))["er"]
    assert abs(binary_auc(y, probs) - roc_auc_score(y, probs)) < 1e-12
    assert abs(binary_ap(y, probs) - average_precision_score(y, probs)) < 1e-12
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


# secondary metrics: per-class precision/recall/F1, 3x3 Grade confusion, val-vs-test shift, ablations


def compute_per_class_metrics(all_models: dict[str, dict]) -> pd.DataFrame:
    """Per-class precision, recall, F1, and support (mean +/- SD over seeds) for every model."""
    rows = []
    for model_name, seeds_dict in all_models.items():
        seed_rows = []
        for seed, per_target in seeds_dict.items():
            for t in TARGETS:
                y, probs = per_target[t]
                classes = [0, 1, 2] if t == "grade" else [0, 1]
                pred = probs.argmax(axis=1) if t == "grade" else (probs >= THRESHOLD).astype(int)
                for c in classes:
                    tp = int(np.sum((pred == c) & (y == c)))
                    fp = int(np.sum((pred == c) & (y != c)))
                    fn = int(np.sum((pred != c) & (y == c)))
                    prec = tp / (tp + fp) if (tp + fp) else 0.0
                    rec = tp / (tp + fn) if (tp + fn) else 0.0
                    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                    class_label = f"grade_{c + 1}" if t == "grade" else str(c)
                    seed_rows.append(
                        {
                            "model": model_name,
                            "target": t,
                            "class_label": class_label,
                            "seed": seed,
                            "support": int(np.sum(y == c)),
                            "precision": prec,
                            "recall": rec,
                            "f1": f1,
                        }
                    )
        df = pd.DataFrame(seed_rows)
        agg = df.groupby(["model", "target", "class_label"], as_index=False).agg(
            support=("support", "first"),
            n_seeds=("seed", "nunique"),
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
        )
        rows.append(agg)
    return pd.concat(rows, ignore_index=True)


def compute_grade_confusion_matrices(all_models: dict[str, dict]) -> pd.DataFrame:
    """3x3 Grade confusion matrices (seed-averaged counts + ensemble counts) per model."""
    rows = []
    for model_name, seeds_dict in all_models.items():
        cms = []
        y_ref = None
        probs_list = []
        for per_target in seeds_dict.values():
            y, probs = per_target["grade"]
            y_ref = y
            probs_list.append(probs)
            pred = probs.argmax(axis=1)
            cms.append(confusion_matrix(y, pred, labels=[0, 1, 2]))
        cms_arr = np.stack(cms, axis=0)
        mean_cm = cms_arr.mean(axis=0)
        std_cm = cms_arr.std(axis=0, ddof=1) if len(cms) > 1 else np.zeros_like(mean_cm)
        row_totals = mean_cm.sum(axis=1, keepdims=True)
        recall_cm = np.divide(
            mean_cm, row_totals, out=np.zeros_like(mean_cm), where=row_totals > 0
        )

        ens_pred = np.mean(probs_list, axis=0).argmax(axis=1)
        ens_cm = confusion_matrix(y_ref, ens_pred, labels=[0, 1, 2])

        for i in range(3):
            for j in range(3):
                rows.append(
                    {
                        "model": model_name,
                        "true_grade": i + 1,
                        "pred_grade": j + 1,
                        "count_mean": float(mean_cm[i, j]),
                        "count_std": float(std_cm[i, j]),
                        "row_recall_mean": float(recall_cm[i, j]),
                        "ensemble_count": int(ens_cm[i, j]),
                    }
                )
    return pd.DataFrame(rows)


def compute_val_vs_test_shift(
    test_results_path: Path,
    sweep_results_path: Path,
    xgb_val_path: Path,
    xgb_test_path: Path,
    single_task_dir: Path,
    gene_set: str,
    tabpfn_val_path: Path | None = None,
    tabpfn_test_path: Path | None = None,
    vae_sweep_path: Path | None = None,
    vae_test_path: Path | None = None,
    vae_input: str | None = None,
) -> pd.DataFrame:
    """Build side-by-side GSE96058 validation vs GSE81538 held-out test shift tables."""
    rows = []
    metrics = SAVED_METRICS

    def append_model_shift(label: str, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
        val_n_col = "n" if "n" in val_df.columns else "n_eval"
        test_n_col = "n" if "n" in test_df.columns else "n_eval"
        for t in TARGETS:
            v = val_df[val_df["target"] == t]
            te = test_df[test_df["target"] == t]
            if v.empty or te.empty:
                continue
            entry = {
                "model": label,
                "target": t,
                "n_val": int(v[val_n_col].iloc[0]),
                "n_test": int(te[test_n_col].iloc[0]),
            }
            for m in metrics:
                vm, vs = float(v[m].mean()), float(v[m].std()) if len(v) > 1 else 0.0
                tm, ts = float(te[m].mean()), float(te[m].std()) if len(te) > 1 else 0.0
                entry[f"val_{m}_mean"] = vm
                entry[f"val_{m}_std"] = vs
                entry[f"test_{m}_mean"] = tm
                entry[f"test_{m}_std"] = ts
                entry[f"shift_{m}"] = tm - vm
            rows.append(entry)

        v_seed = val_df[val_df["target"].isin(TARGETS)].groupby("seed")[metrics].mean()
        t_seed = test_df[test_df["target"].isin(TARGETS)].groupby("seed")[metrics].mean()
        if not v_seed.empty and not t_seed.empty:
            entry = {"model": label, "target": "mean", "n_val": np.nan, "n_test": np.nan}
            for m in metrics:
                vm, vs = (
                    float(v_seed[m].mean()),
                    float(v_seed[m].std()) if len(v_seed) > 1 else 0.0,
                )
                tm, ts = (
                    float(t_seed[m].mean()),
                    float(t_seed[m].std()) if len(t_seed) > 1 else 0.0,
                )
                entry[f"val_{m}_mean"] = vm
                entry[f"val_{m}_std"] = vs
                entry[f"test_{m}_mean"] = tm
                entry[f"test_{m}_std"] = ts
                entry[f"shift_{m}"] = tm - vm
            rows.append(entry)

    # 1. MTL tested settings
    if test_results_path.exists() and sweep_results_path.exists():
        mtl_test = pd.read_csv(test_results_path)
        mtl_val = pd.read_csv(sweep_results_path)
        for setting in mtl_test["setting"].unique():
            te_sub = mtl_test[mtl_test["setting"] == setting]
            run_names = set(te_sub["run_name"])
            va_sub = mtl_val[mtl_val["run_name"].isin(run_names)]
            append_model_shift(f"MTL ({setting})", va_sub, te_sub)

    # 2. XGBoost on matching baseline gene_set
    if xgb_val_path.exists() and xgb_test_path.exists():
        xgb_val = pd.read_csv(xgb_val_path)
        xgb_test = pd.read_csv(xgb_test_path)
        if gene_set == "wilcoxon_1000":
            va_sub = xgb_val[(xgb_val["ranking"] == "wilcoxon") & (xgb_val["n_genes"] == 1000)]
        else:
            va_sub = xgb_val[xgb_val["ranking"] == "all"]
        te_sub = xgb_test[xgb_test["gene_set"] == gene_set]
        if not va_sub.empty and not te_sub.empty:
            append_model_shift(f"XGBoost ({gene_set})", va_sub, te_sub)

    # 3. Single-task MLP on wilcoxon_1000 (all 5 targets use 2.0_mlp_<target>_val_grid.csv)
    if gene_set == "wilcoxon_1000":
        st_val_parts, st_test_parts = [], []
        hp_cols = ["grad_clip_norm", "k_reg", "learning_rate"]
        for t, fname in SINGLE_TASK_RESULTS.items():
            te_path = single_task_dir / fname
            va_path = single_task_dir / f"2.0_mlp_{t}_val_grid.csv"
            if not (te_path.exists() and va_path.exists()):
                continue
            te_df = pd.read_csv(te_path)
            if "gene_set" in te_df:
                te_df = te_df[te_df["gene_set"] == gene_set]
            st_test_parts.append(te_df[["target", "n", "seed", *metrics]])

            grid = pd.read_csv(va_path)
            best_hp = grid.groupby(hp_cols)["roc_auc"].mean().idxmax()
            mask = (grid[hp_cols] == pd.Series(best_hp, index=hp_cols)).all(axis=1)
            va_df = grid[mask].assign(target=t)
            st_val_parts.append(va_df[["target", "n", "seed", *metrics]])
        if len(st_val_parts) == len(TARGETS) and len(st_test_parts) == len(TARGETS):
            append_model_shift(
                "Single-task MLP (wilcoxon_1000)",
                pd.concat(st_val_parts, ignore_index=True),
                pd.concat(st_test_parts, ignore_index=True),
            )

    # 4. TabPFN-Wide on matching gene_set
    if (
        tabpfn_val_path is not None
        and tabpfn_test_path is not None
        and tabpfn_val_path.exists()
        and tabpfn_test_path.exists()
    ):
        append_model_shift(
            f"TabPFN-Wide ({gene_set})",
            pd.read_csv(tabpfn_val_path),
            pd.read_csv(tabpfn_test_path),
        )

    # 5. VAE finalists on vae_input
    if (
        vae_sweep_path is not None
        and vae_test_path is not None
        and vae_input is not None
        and vae_sweep_path.exists()
        and vae_test_path.exists()
    ):
        vae_val = pd.read_csv(vae_sweep_path)
        vae_test = pd.read_csv(vae_test_path)
        for arm, label in VAE_MODELS.items():
            te_sub = vae_test[(vae_test["arm"] == arm) & (vae_test["features"] == vae_input)]
            if te_sub.empty:
                continue
            va_sub = vae_val[vae_val["run_name"].isin(set(te_sub["run_name"]))]
            append_model_shift(f"{label} ({vae_input})", va_sub, te_sub)

    return pd.DataFrame(rows)


def extract_mtl_ablations(sweep_results_path: Path) -> pd.DataFrame:
    """Extract clean controlled one-factor-at-a-time MTL ablations from mtl_sweep_results.csv."""
    if not sweep_results_path.exists():
        return pd.DataFrame()
    sweep = pd.read_csv(sweep_results_path)
    scored = sweep[sweep["target"].isin(TARGETS)].copy()
    per_run = scored.groupby(
        ["features", "grade_head", "pam50", "dropout", "lr", "shared", "seed", "run_name"],
        as_index=False,
    ).agg(
        roc_auc=("roc_auc", "mean"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        macro_f1=("macro_f1", "mean"),
    )
    grade_only = scored[scored["target"] == "grade"][["run_name", "macro_f1"]].rename(
        columns={"macro_f1": "grade_macro_f1"}
    )
    per_run = per_run.merge(grade_only, on="run_name")
    per_run["sw_norm"] = per_run["features"].str.endswith("_sw")
    per_run["base_features"] = per_run["features"].str.removesuffix("_sw")

    config_cols = [
        "features",
        "base_features",
        "sw_norm",
        "grade_head",
        "pam50",
        "dropout",
        "lr",
        "shared",
    ]
    cfg_df = per_run.groupby(config_cols, as_index=False).agg(
        n_seeds=("seed", "nunique"),
        val_roc_auc_mean=("roc_auc", "mean"),
        val_roc_auc_std=("roc_auc", "std"),
        val_bal_acc_mean=("balanced_accuracy", "mean"),
        val_bal_acc_std=("balanced_accuracy", "std"),
        val_macro_f1_mean=("macro_f1", "mean"),
        val_grade_macro_f1_mean=("grade_macro_f1", "mean"),
    )

    rows = []

    def add_slice(
        group_name: str,
        factor: str,
        sub: pd.DataFrame,
        level_col: str,
        ref_level,
        context_desc: str,
    ) -> None:
        if sub.empty or ref_level not in set(sub[level_col]):
            return
        ref_auc = float(sub.loc[sub[level_col] == ref_level, "val_roc_auc_mean"].iloc[0])
        for _, r in sub.iterrows():
            rows.append(
                {
                    "ablation_group": group_name,
                    "factor_varied": factor,
                    "level": str(r[level_col]),
                    "fixed_context": context_desc,
                    "features": r["features"],
                    "shared": r["shared"],
                    "n_configs": 1,
                    "n_seeds": int(r["n_seeds"]),
                    "val_roc_auc_mean": float(r["val_roc_auc_mean"]),
                    "val_roc_auc_std": float(r["val_roc_auc_std"]),
                    "val_bal_acc_mean": float(r["val_bal_acc_mean"]),
                    "val_bal_acc_std": float(r["val_bal_acc_std"]),
                    "val_macro_f1_mean": float(r["val_macro_f1_mean"]),
                    "val_grade_macro_f1_mean": float(r["val_grade_macro_f1_mean"]),
                    "delta_vs_ref_roc_auc": float(r["val_roc_auc_mean"] - ref_auc),
                }
            )

    # 1. Input feature representation ablations (varying all vs wilcoxon1000 vs pca500, holding _sw & head/pam50/do/lr fixed)
    for sw_flag in (False, True):
        sw_tag = "sw" if sw_flag else "no_sw"
        for gh, do, lr in (
            ("softmax", 0.3, 0.001),
            ("ordinal", 0.1, 0.001),
            ("ordinal", 0.3, 0.001),
        ):
            sub = cfg_df[
                (cfg_df["sw_norm"] == sw_flag)
                & (cfg_df["grade_head"] == gh)
                & (~cfg_df["pam50"])
                & (cfg_df["dropout"] == do)
                & (cfg_df["lr"] == lr)
            ]
            add_slice(
                f"feature_set_{sw_tag}_{gh}_do{do}_lr{lr:g}",
                "base_features",
                sub,
                "base_features",
                "all",
                f"sw={sw_flag}, head={gh}, pam50=False, do={do}, lr={lr:g} (all uses shared=(256,100), others (500,100))",
            )

    # 2. Sample-wise normalization (_sw) ablations (holding base_features & head/pam50/do/lr fixed)
    for base in ("all", "wilcoxon1000", "pca500"):
        for gh, do in (("softmax", 0.3), ("ordinal", 0.3)):
            sub = cfg_df[
                (cfg_df["base_features"] == base)
                & (cfg_df["grade_head"] == gh)
                & (~cfg_df["pam50"])
                & (cfg_df["dropout"] == do)
                & (cfg_df["lr"] == 0.001)
            ]
            add_slice(
                f"sw_norm_{base}_{gh}_do{do}_lr0.001",
                "sw_norm",
                sub,
                "sw_norm",
                False,
                f"base={base}, head={gh}, pam50=False, do={do}, lr=0.001",
            )

    # 3. Design choices around all_softmax_do0.3_lr0.001 and wilcoxon1000_ordinal_do0.1_lr0.001
    for base, gh, do, lr in (
        ("all", "softmax", 0.3, 0.001),
        ("wilcoxon1000", "ordinal", 0.1, 0.001),
    ):
        add_slice(
            f"grade_head_{base}_do{do}_lr{lr:g}",
            "grade_head",
            cfg_df[
                (cfg_df["features"] == base)
                & (~cfg_df["pam50"])
                & (cfg_df["dropout"] == do)
                & (cfg_df["lr"] == lr)
            ],
            "grade_head",
            "softmax",
            f"features={base}, pam50=False, do={do}, lr={lr:g}",
        )
        add_slice(
            f"pam50_{base}_{gh}_do{do}_lr{lr:g}",
            "pam50",
            cfg_df[
                (cfg_df["features"] == base)
                & (cfg_df["grade_head"] == gh)
                & (cfg_df["dropout"] == do)
                & (cfg_df["lr"] == lr)
            ],
            "pam50",
            False,
            f"features={base}, head={gh}, do={do}, lr={lr:g}",
        )
        add_slice(
            f"dropout_{base}_{gh}_lr{lr:g}",
            "dropout",
            cfg_df[
                (cfg_df["features"] == base)
                & (cfg_df["grade_head"] == gh)
                & (~cfg_df["pam50"])
                & (cfg_df["lr"] == lr)
            ],
            "dropout",
            do,
            f"features={base}, head={gh}, pam50=False, lr={lr:g}",
        )
        add_slice(
            f"lr_{base}_{gh}_do{do}",
            "lr",
            cfg_df[
                (cfg_df["features"] == base)
                & (cfg_df["grade_head"] == gh)
                & (~cfg_df["pam50"])
                & (cfg_df["dropout"] == do)
            ],
            "lr",
            lr,
            f"features={base}, head={gh}, pam50=False, do={do}",
        )

    # 4. Marginal summary across all matched grid cells per factor
    for factor in ("base_features", "sw_norm", "grade_head", "pam50", "dropout", "lr"):
        marg = cfg_df.groupby(factor, as_index=False).agg(
            n_configs=("val_roc_auc_mean", "size"),
            val_roc_auc_mean=("val_roc_auc_mean", "mean"),
            val_roc_auc_std=("val_roc_auc_mean", "std"),
            val_bal_acc_mean=("val_bal_acc_mean", "mean"),
            val_bal_acc_std=("val_bal_acc_mean", "std"),
            val_macro_f1_mean=("val_macro_f1_mean", "mean"),
            val_grade_macro_f1_mean=("val_grade_macro_f1_mean", "mean"),
        )
        ref_val = marg.iloc[0]["val_roc_auc_mean"]
        for _, r in marg.iterrows():
            rows.append(
                {
                    "ablation_group": f"marginal_{factor}",
                    "factor_varied": factor,
                    "level": str(r[factor]),
                    "fixed_context": "matched mean over full 96-config factorial grid",
                    "features": "all_grid",
                    "shared": "per_input",
                    "n_configs": int(r["n_configs"]),
                    "n_seeds": 3,
                    "val_roc_auc_mean": float(r["val_roc_auc_mean"]),
                    "val_roc_auc_std": float(r["val_roc_auc_std"]),
                    "val_bal_acc_mean": float(r["val_bal_acc_mean"]),
                    "val_bal_acc_std": float(r["val_bal_acc_std"]),
                    "val_macro_f1_mean": float(r["val_macro_f1_mean"]),
                    "val_grade_macro_f1_mean": float(r["val_grade_macro_f1_mean"]),
                    "delta_vs_ref_roc_auc": float(r["val_roc_auc_mean"] - ref_val),
                }
            )
    return pd.DataFrame(rows)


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
    fig, axes = plt.subplots(1, len(METRICS), figsize=(25.5, 4.5), sharey=True)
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
    fig, axes = plt.subplots(len(TABLE_METRICS), 1, figsize=(18, 3.6 * len(TABLE_METRICS)))
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(len(TARGETS))
    width = 0.86 / len(models)
    for ax, m in zip(axes, TABLE_METRICS):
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


def plot_pr_curves(all_models: dict[str, dict], path: Path) -> None:
    """Precision-recall curves across binary targets and Grade 1/2/3 OVR on GSE81538 test."""
    plt.switch_backend("Agg")
    panels = [
        ("er", None, "ER+"),
        ("pgr", None, "PgR+"),
        ("her2", None, "HER2+"),
        ("ki67", None, "Ki67-high"),
        ("grade", 0, "Grade 1 (OVR)"),
        ("grade", 1, "Grade 2 (OVR)"),
        ("grade", 2, "Grade 3 (OVR)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.8), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    palette = {
        "MTL wilcoxon1000": (MODEL_COLORS["MTL MLP"], "-"),
        "MTL all": (INPUT_STYLE["all"][0], "-"),
        "MTL all_sw": (INPUT_STYLE["all_sw"][0], "--"),
        "XGBoost": (MODEL_COLORS["XGBoost"], "-."),
        "Single-task MLP": (MODEL_COLORS["Single-task MLP"], ":"),
        "TabPFN-Wide": (MODEL_COLORS["TabPFN-Wide"], "-"),
        "Supervised VAE (mtl-mlp head) + probe": (
            MODEL_COLORS["Supervised VAE (mtl-mlp head) + probe"],
            "--",
        ),
        "Supervised VAE (linear heads) + probe": (
            MODEL_COLORS["Supervised VAE (linear heads) + probe"],
            "-.",
        ),
        "VAE + probe": ("#7f8c8d", ":"),
    }

    for ax, (t, cls_idx, title) in zip(axes.flat, panels):
        style_axis(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        for mname, seeds_dict in all_models.items():
            y_ref = next(iter(seeds_dict.values()))[t][0]
            probs_mean = np.mean([pt[t][1] for pt in seeds_dict.values()], axis=0)
            if cls_idx is None:
                y_bin, score = y_ref, probs_mean
            else:
                y_bin = (y_ref == cls_idx).astype(int)
                score = probs_mean[:, cls_idx]
            prec, rec, _ = precision_recall_curve(y_bin, score)
            ap = average_precision_score(y_bin, score)
            color, ls = palette.get(mname, (INK_2, "-"))
            ax.plot(
                rec, prec, color=color, linestyle=ls, linewidth=1.7, label=f"{mname} ({ap:.3f})"
            )
        prevalence = float(y_bin.mean())
        ax.axhline(prevalence, color="#9a9892", linestyle="--", linewidth=0.9)
        ax.set_title(f"{title} (pos={prevalence:.1%})", color=INK, fontsize=10.5, loc="left")
        legend_loc = "upper right" if (t == "grade" and cls_idx == 0) else "lower left"
        ax.legend(
            frameon=True,
            facecolor=SURFACE,
            edgecolor="none",
            framealpha=0.90,
            fontsize=6.2,
            loc=legend_loc,
            handlelength=1.8,
        )
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.04)

    for ax in axes[1]:
        ax.set_xlabel("Recall", color=INK_2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Precision", color=INK_2, fontsize=9)
    axes.flat[-1].set_visible(False)

    fig.suptitle(
        "Held-out test Precision-Recall curves (GSE81538, n = 405; 3-seed probability ensembles)",
        x=0.015,
        ha="left",
        color=INK,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_grade_confusion_matrices(cm_df: pd.DataFrame, path: Path) -> None:
    """Grid of 3x3 Grade confusion matrix heatmaps (count and row recall across 3 seeds)."""
    plt.switch_backend("Agg")
    model_names = list(dict.fromkeys(cm_df["model"]))
    ncols = 3 if len(model_names) > 5 else len(model_names)
    nrows = -(-len(model_names) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.9 * ncols, 3.8 * nrows), squeeze=False)
    fig.patch.set_facecolor(SURFACE)

    for ax, mname in zip(axes.flat, model_names):
        sub = cm_df[cm_df["model"] == mname]
        counts = sub.pivot(index="true_grade", columns="pred_grade", values="count_mean").loc[
            [1, 2, 3], [1, 2, 3]
        ]
        recalls = sub.pivot(
            index="true_grade", columns="pred_grade", values="row_recall_mean"
        ).loc[[1, 2, 3], [1, 2, 3]]
        ax.imshow(recalls.to_numpy(), cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(3):
            for j in range(3):
                val = recalls.iloc[i, j]
                cnt = counts.iloc[i, j]
                txt_color = "#ffffff" if val > 0.55 else INK
                ax.text(
                    j,
                    i,
                    f"{cnt:.1f}\n({val:.0%})",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=8.5,
                )
        ax.set_xticks([0, 1, 2], ["Pred 1", "Pred 2", "Pred 3"], fontsize=8.5, color=INK_2)
        ax.set_yticks([0, 1, 2], ["True 1", "True 2", "True 3"], fontsize=8.5, color=INK_2)
        ax.set_title(mname, color=INK, fontsize=9.5)
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in axes.flat[len(model_names) :]:
        ax.set_visible(False)

    fig.suptitle(
        "Held-out GSE81538 3x3 Grade confusion matrices (mean count and row recall across 3 seeds)",
        x=0.015,
        ha="left",
        color=INK,
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.94 if nrows > 1 else 0.90))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_val_vs_test_shift(shift_df: pd.DataFrame, path: Path) -> None:
    """Plot validation vs held-out test 5-target mean ROC-AUC and balanced accuracy."""
    if shift_df.empty:
        return
    plt.switch_backend("Agg")
    mean_df = shift_df[shift_df["target"] == "mean"].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4))
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(len(mean_df))
    w = 0.36
    low = min(
        0.70,
        float(
            min(
                mean_df["val_roc_auc_mean"].min(),
                mean_df["test_roc_auc_mean"].min(),
                mean_df["val_balanced_accuracy_mean"].min(),
                mean_df["test_balanced_accuracy_mean"].min(),
            )
        )
        - 0.03,
    )

    for ax, metric, title in (
        (ax1, "roc_auc", "5-target mean ROC-AUC: Validation vs Test"),
        (ax2, "balanced_accuracy", "5-target mean balanced accuracy: Validation vs Test"),
    ):
        style_axis(ax)
        ax.bar(
            x - w / 2,
            mean_df[f"val_{metric}_mean"],
            w,
            yerr=mean_df[f"val_{metric}_std"],
            capsize=2.5,
            color="#9a9892",
            label="GSE96058 val (n=655)",
        )
        ax.bar(
            x + w / 2,
            mean_df[f"test_{metric}_mean"],
            w,
            yerr=mean_df[f"test_{metric}_std"],
            capsize=2.5,
            color="#2a78d6",
            label="GSE81538 test (n=405)",
        )
        ax.set_xticks(x, mean_df["model"], rotation=28, ha="right", fontsize=8)
        ax.set_ylim(low, 1.01)
        ax.set_title(title, color=INK, fontsize=10.5, loc="left")
    handles, names = ax1.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=2, frameon=False, fontsize=8.5)

    fig.suptitle(
        "Cohort distribution shift: GSE96058 validation vs GSE81538 consensus test",
        x=0.015,
        ha="left",
        color=INK,
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_ablations(abl_df: pd.DataFrame, path: Path) -> None:
    """Plot key controlled one-factor-at-a-time MTL validation ablations."""
    if abl_df.empty:
        return
    plt.switch_backend("Agg")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))
    fig.patch.set_facecolor(SURFACE)
    for ax in (ax1, ax2):
        style_axis(ax)

    # Panel 1: Feature set (all vs wilcoxon1000 vs pca500) holding softmax/do0.3/lr0.001 fixed
    f_sub = abl_df[
        abl_df["ablation_group"].isin(
            ["feature_set_no_sw_softmax_do0.3_lr0.001", "feature_set_sw_softmax_do0.3_lr0.001"]
        )
    ]
    bases = ["all", "wilcoxon1000", "pca500"]
    x = np.arange(len(bases))
    w = 0.35
    for offset, gname, label, color in (
        (-w / 2, "feature_set_no_sw_softmax_do0.3_lr0.001", "Per-gene z-score only", "#2a78d6"),
        (w / 2, "feature_set_sw_softmax_do0.3_lr0.001", "Sample-wise (_sw) + per-gene", "#1baf7a"),
    ):
        d = f_sub[f_sub["ablation_group"] == gname].set_index("level").reindex(bases)
        ax1.bar(
            x + offset,
            d["val_roc_auc_mean"],
            w,
            yerr=d["val_roc_auc_std"].fillna(0),
            capsize=2.5,
            color=color,
            label=label,
        )
    ax1.set_xticks(x, bases)
    ax1.set_ylim(0.875, 0.902)
    ax1.set_ylabel("Mean 5-target val ROC-AUC", color=INK_2, fontsize=9)
    ax1.set_title(
        "One-factor ablation: input & _sw (softmax, do=0.3, lr=1e-3)",
        color=INK,
        fontsize=10,
        loc="left",
    )
    ax1.legend(frameon=False, fontsize=8.5)

    # Panel 2: Marginal effect across all 96 configs
    m_sub = abl_df[abl_df["ablation_group"].str.startswith("marginal_")]
    labels = [f"{r['factor_varied']}={r['level']}" for _, r in m_sub.iterrows()]
    y_pos = np.arange(len(m_sub))
    ax2.barh(y_pos, m_sub["val_roc_auc_mean"], color="#eb6834", height=0.65)
    ax2.set_yticks(y_pos, labels, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0.880, 0.895)
    ax2.set_xlabel("Matched mean val ROC-AUC across 96-config grid", color=INK_2, fontsize=9)
    ax2.set_title("Matched factorial means by design factor", color=INK, fontsize=10, loc="left")

    fig.suptitle(
        "Controlled MultiTaskMLP validation ablations (extracted from reports/mtl_sweep_results.csv)",
        x=0.015,
        ha="left",
        color=INK,
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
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
    sweep_results_path: Path = SWEEP_RESULTS_PATH,
    xgboost_predictions_path: Path = XGBOOST_PREDICTIONS_PATH,
    xgboost_results_path: Path = XGBOOST_TEST_PATH,
    xgboost_val_path: Path = XGBOOST_VAL_SWEEP_PATH,
    single_task_dir: Annotated[
        Path, typer.Option(help="Folder with the 2.0_mlp_* test and val CSVs.")
    ] = REPORTS_DIR,
    tabpfn_model: Annotated[
        str, typer.Option(help="TabPFN checkpoint whose test run to include (same input).")
    ] = "wide-v2-5k",
    vae_predictions_path: Path = VAE_PREDICTIONS_PATH,
    vae_results_path: Path = VAE_RESULTS_PATH,
    vae_sweep_path: Path = VAE_SWEEP_RESULTS_PATH,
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

    # Secondary metrics, confusion matrices, PR curves, val-vs-test shift, and ablations
    labeled_models = {f"MTL {inp}": mtl[inp] for inp in inputs}
    labeled_models.update(baselines)

    per_class_df = compute_per_class_metrics(labeled_models)
    per_class_df.to_csv(PER_CLASS_PATH, index=False)

    cm_df = compute_grade_confusion_matrices(labeled_models)
    cm_df.to_csv(GRADE_CM_PATH, index=False)
    plot_pr_curves(labeled_models, PR_CURVES_FIGURE_PATH)
    plot_grade_confusion_matrices(cm_df, GRADE_CM_FIGURE_PATH)

    tabpfn_val_path = REPORTS_DIR / f"4.0_tabpfn_{tabpfn_model}_{top_input}_val.csv"
    shift_df = compute_val_vs_test_shift(
        results_path,
        sweep_results_path,
        xgboost_val_path,
        xgboost_results_path,
        single_task_dir,
        gene_set,
        tabpfn_val_path=tabpfn_val_path,
        tabpfn_test_path=tabpfn_results_path,
        vae_sweep_path=vae_sweep_path,
        vae_test_path=vae_results_path,
        vae_input=vae_input,
    )
    shift_df.to_csv(VAL_TEST_SHIFT_PATH, index=False)
    plot_val_vs_test_shift(shift_df, SHIFT_FIGURE_PATH)

    abl_df = extract_mtl_ablations(sweep_results_path)
    abl_df.to_csv(ABLATIONS_PATH, index=False)
    plot_ablations(abl_df, ABLATIONS_FIGURE_PATH)

    logger.success(
        f"saved {COMPARISON_PATH.name}, {COMPARISON_MD_PATH.name}, secondary metrics, and plots"
    )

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

    if not shift_df.empty:
        print("\nValidation vs Held-Out Test 5-target mean shift:")
        print(
            shift_df[shift_df["target"] == "mean"][
                [
                    "model",
                    "val_roc_auc_mean",
                    "test_roc_auc_mean",
                    "shift_roc_auc",
                    "val_balanced_accuracy_mean",
                    "test_balanced_accuracy_mean",
                    "shift_balanced_accuracy",
                ]
            ]
            .round(4)
            .to_string(index=False)
        )


if __name__ == "__main__":
    app()
