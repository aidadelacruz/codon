"""Compare every model scored on the held-out test set (GSE81538, 405 tumors).

    make compare_test_mtl            # after held_out_test_mtl.py and notebooks 1.0 / 2.0
    uv run python breast_cancer_mlp/modeling/compare_test_mtl.py --top-input wilcoxon1000

Two figures, five metrics each: test ROC-AUC, balanced accuracy, macro F1, sensitivity and
specificity, per biomarker (ER, PgR, HER2, Ki67, grade).

1. MTL inputs (line chart, like notebook 1.0's 1.0_test_results_finalists.png): every input
   in reports/mtl_test_predictions.csv (all, all_sw, wilcoxon1000), each at its best
   validation setting.

2. MTL vs XGBoost vs single-task MLP (bar chart): the top MTL input against XGBoost
   (notebook 1.0) and the five single-task MLPs (2.0 notebooks) on the same gene set. The
   default is wilcoxon1000: it was the MTL input chosen on validation, and the single-task
   MLPs only used the Wilcoxon top-1,000 genes, so all three models see the same genes.
   Every bar is labelled with its value.

Inputs are the per-tumor test probabilities each model saved, 3 seeds per model:
    reports/mtl_test_predictions.csv          held_out_test_mtl.py
    reports/1.0_test_predictions.csv          notebook 1.0 (XGBoost finalists)
    reports/2.0_mlp_<target>_test_predictions.csv   notebooks 2.0 (single-task MLPs)
    reports/4.0_tabpfn_<model>_<input>_test_predictions.csv   tabpfn_wide.py (TabPFN-Wide;
        optional: left out with a warning until its one held-out run exists)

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
    reports/mtl_test_vs_baselines.csv           model x target x metric: estimate, 95% CI
    reports/mtl_test_vs_baselines_differences.csv   paired 95% CI of each model difference
    reports/figures/mtl_test_inputs.png         line chart, MTL inputs
    reports/figures/mtl_test_vs_baselines.png   bar chart, MTL vs XGBoost vs single-task MLP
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
BASELINES_PATH = REPORTS_DIR / "mtl_test_vs_baselines.csv"
BASELINE_DIFFS_PATH = REPORTS_DIR / "mtl_test_vs_baselines_differences.csv"
INPUTS_FIGURE_PATH = FIGURES_DIR / "mtl_test_inputs.png"
BASELINES_FIGURE_PATH = FIGURES_DIR / "mtl_test_vs_baselines.png"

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
MODELS = ["MTL MLP", "XGBoost", "Single-task MLP", "TabPFN-Wide"]
# TabPFN-Wide takes the violet slot of the same palette (checked with the dataviz validator
# alongside the other model colors); every model keeps its color in every figure.
MODEL_COLORS = {
    "MTL MLP": "#2a78d6",
    "XGBoost": "#eda100",
    "Single-task MLP": "#e87ba4",
    "TabPFN-Wide": "#6a4ce2",
}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

app = typer.Typer()


# ---------------------------------------------------------------------------------------
# metrics on arrays (fast enough to run inside the bootstrap)
# ---------------------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------------------
# loading: every model becomes {seed: {target: (y, probs)}} on the same tumors
# ---------------------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------------------
# paired bootstrap
# ---------------------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------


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
    table: pd.DataFrame, models: list[str], gene_set: str, n_boot: int, path: Path
) -> None:
    """One panel per metric; groups = biomarkers; bars = models, each labelled with its value."""
    plt.switch_backend("Agg")
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(12, 3.3 * len(METRICS)))
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(len(TARGETS))
    width = 0.8 / len(models)
    for ax, m in zip(axes, METRICS):
        style_axis(ax)
        for j, model in enumerate(models):
            pos = x + (j - (len(models) - 1) / 2) * width
            d = table[(table["model"] == model) & (table["metric"] == m)].set_index("target")
            d = d.loc[TARGETS]
            ax.bar(
                pos, d["estimate"], width * 0.92, color=MODEL_COLORS[model],
                edgecolor=SURFACE, linewidth=1, label=model,
                yerr=[d["estimate"] - d["ci_low"], d["ci_high"] - d["estimate"]],
                error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 2},
            )  # fmt: skip
            for p, (_, r) in zip(pos, d.iterrows()):
                ax.text(p, r["ci_high"] + 0.015, f"{r['estimate']:.3f}", ha="center",
                        va="bottom", fontsize=8, color=INK, rotation=90)  # fmt: skip
        ax.set_title(METRIC_LABELS[m], color=INK, fontsize=11, loc="left")
        ax.set_xticks(x, [TARGET_LABELS[tg] for tg in TARGETS])
        ax.set_ylim(0, 1.25)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlim(-0.5, len(TARGETS) - 0.5)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=len(models), frameon=False, fontsize=9)
    fig.suptitle(
        f"Held-out test set (GSE81538, n = 405): {' vs '.join(models)}, "
        f"all on {gene_set}\nBars: mean over 3 seeds (value on top). Error bars: 95% bootstrap "
        f"CI over test tumors ({n_boot:,} resamples, the same draws for every model).",
        x=0.01, ha="left", color=INK, fontsize=11,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------------------


@app.command()
def main(
    top_input: Annotated[
        str, typer.Option(help="MTL input compared with XGBoost and the single-task MLP.")
    ] = "wilcoxon1000",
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
    models = [m for m in MODELS if m in model_names.values()]
    plot_baselines(table, models, gene_set, n_boot, BASELINES_FIGURE_PATH)
    logger.success(f"saved {INPUTS_FIGURE_PATH.name} and {BASELINES_FIGURE_PATH.name}")

    show = table[table["target"] == "mean"].pivot(index="model", columns="metric")
    print(f"\nMean of the five biomarkers, {gene_set} (estimate [95% CI]):")
    for model in models:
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
