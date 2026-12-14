"""Slide- and report-sized figures comparing every model, built from the CSVs each model saves.

    uv run python breast_cancer_mlp/comparison_plots.py

Three figures (each skipped with a warning if its inputs are missing):

1. Validation ROC-AUC, all models (GSE96058 validation, n = 310-642 labeled per target).
   Dots = mean over seeds 42/43/44, error bars = SD over seeds. Each model at the setting it
   selected on validation:
     XGBoost          1.0_gene_sweep_results.csv, Wilcoxon top 1,000 genes
     Single-task MLP  2.0_mlp_er_val_results.csv (wilcoxon_1000) and the best setting, by mean
                      validation ROC-AUC, of each 2.0_mlp_<target>_val_grid.csv
     MTL MLP          mtl_sweep_results.csv at the top row of mtl_sweep_summary.csv
     Supervised AE    3.1_sae_experiments.csv, the fine-tuned run logged in experiments/README.md
     TabPFN-Wide      4.0_tabpfn_wide-v2-5k_wilcoxon1000_val.csv (or the earlier 3.0_ name)
   Writes reports/model_comparison_val.csv (the table behind the figure).

2. Test ROC-AUC (GSE81538, n = 405): dots = mean over 3 seeds, error bars = 95% bootstrap CI
   over test tumors. From compare_test_mtl.py's reports/mtl_test_vs_baselines.csv.

3. Difference from XGBoost on the test set: each model minus XGBoost, with the paired 95%
   bootstrap CI from reports/mtl_test_vs_baselines_differences.csv. A CI that crosses 0 means
   no clear difference on these 405 tumors. Filled dot = CI excludes 0.

Figures go to reports/figures/model_comparison_*.png. Colors follow compare_test_mtl.py's
MODEL_COLORS (one fixed color per model everywhere); marker shapes repeat the identity so the
figures read without color.

Drafted with Claude (Anthropic); reviewed and edited by Brandon. See docs/ai-usage.md.
"""

from pathlib import Path

from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

from breast_cancer_mlp.config import FIGURES_DIR, REPORTS_DIR

TARGETS = ["er", "pgr", "her2", "ki67", "grade"]
TARGET_LABELS = {"er": "ER", "pgr": "PgR", "her2": "HER2", "ki67": "Ki67", "grade": "Grade",
                 "mean": "Mean of 5"}  # fmt: skip
SEEDS = (42, 43, 44)

# Baselines first, then the deep models. Colors: the same values as compare_test_mtl.py's
# MODEL_COLORS plus aqua for the autoencoder, validated together (dataviz validate_palette.js,
# light mode: all hard checks pass; contrast WARN for the lighter hues, hence the shapes and
# the values table).
MODEL_ORDER = ["XGBoost", "Single-task MLP", "MTL MLP", "Supervised AE", "TabPFN-Wide"]
MODEL_STYLE = {
    "XGBoost": ("#eda100", "s"),
    "Single-task MLP": ("#e87ba4", "D"),
    "MTL MLP": ("#2a78d6", "o"),
    "Supervised AE": ("#00b894", "^"),
    "TabPFN-Wide": ("#6a4ce2", "h"),
}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

SAE_LABEL = "rec=0.1 genes=5000 hidden=256 z=64 drop=0.0 mask=0.2 lr=0.0001 stop=auc init=ae64"
MLP_SETTING = ["grad_clip_norm", "k_reg", "learning_rate"]
MTL_SETTING = ["features", "grade_head", "pam50", "dropout", "lr", "shared"]

app = typer.Typer()


# ---------------------------------------------------------------------------------------
# validation scores: one long table, model x target x seed -> roc_auc
# ---------------------------------------------------------------------------------------


def long_rows(model: str, df: pd.DataFrame, target_col="target", auc_col="roc_auc"):
    out = df[[target_col, "seed", auc_col]].rename(
        columns={target_col: "target", auc_col: "roc_auc"}
    )
    return out.assign(model=model)


def val_xgboost(reports: Path) -> pd.DataFrame:
    d = pd.read_csv(reports / "1.0_gene_sweep_results.csv")
    return long_rows("XGBoost", d[(d["ranking"] == "wilcoxon") & (d["n_genes"] == 1000)])


def val_single_task(reports: Path) -> pd.DataFrame:
    er = pd.read_csv(reports / "2.0_mlp_er_val_results.csv")
    parts = [long_rows("Single-task MLP", er[er["gene_set"] == "wilcoxon_1000"])]
    for t in ["pgr", "her2", "ki67", "grade"]:
        grid = pd.read_csv(reports / f"2.0_mlp_{t}_val_grid.csv")
        best = grid.groupby(MLP_SETTING)["roc_auc"].mean().idxmax()
        chosen = grid[(grid[MLP_SETTING] == pd.Series(best, index=MLP_SETTING)).all(axis=1)]
        parts.append(long_rows("Single-task MLP", chosen.assign(target=t)))
    return pd.concat(parts)


def val_mtl(reports: Path) -> pd.DataFrame:
    top = pd.read_csv(reports / "mtl_sweep_summary.csv").sort_values("roc_auc_mean").iloc[-1]
    runs = pd.read_csv(reports / "mtl_sweep_results.csv")
    keep = np.ones(len(runs), dtype=bool)
    for col in MTL_SETTING:
        keep &= runs[col].astype(str).to_numpy() == str(top[col])
    return long_rows("MTL MLP", runs[keep])


def val_supervised_ae(reports: Path) -> pd.DataFrame:
    d = pd.read_csv(reports / "3.1_sae_experiments.csv")
    d = d[d["label"] == SAE_LABEL]
    wide = d.melt(id_vars="seed", value_vars=[f"auc_{t}" for t in TARGETS], value_name="roc_auc")
    return wide.assign(target=wide["variable"].str[4:], model="Supervised AE")[
        ["target", "seed", "roc_auc", "model"]
    ]


def val_tabpfn(reports: Path) -> pd.DataFrame:
    for name in ("4.0_tabpfn_wide-v2-5k_wilcoxon1000_val.csv",
                 "3.0_tabpfn_wide-v2-5k_wilcoxon1000_val.csv"):  # fmt: skip
        if (reports / name).exists():
            return long_rows("TabPFN-Wide", pd.read_csv(reports / name))
    raise FileNotFoundError("no 4.0_tabpfn_wide-v2-5k_wilcoxon1000_val.csv in reports/")


def validation_table(reports: Path) -> pd.DataFrame:
    """mean, sd and n_seeds of validation ROC-AUC per model and target, plus the 5-target mean."""
    parts = []
    for loader in (val_xgboost, val_single_task, val_mtl, val_supervised_ae, val_tabpfn):
        try:
            part = loader(reports)
        except FileNotFoundError as err:
            logger.warning(f"{loader.__name__}: {err}; left out")
            continue
        if set(part["seed"]) != set(SEEDS) or part.groupby("target").size().ne(3).any():
            raise ValueError(f"{loader.__name__}: expected seeds {SEEDS} for every target")
        parts.append(part)
    runs = pd.concat(parts)
    per_seed_mean = runs.groupby(["model", "seed"], as_index=False)["roc_auc"].mean()
    runs = pd.concat([runs, per_seed_mean.assign(target="mean")])
    table = runs.groupby(["model", "target"])["roc_auc"].agg(["mean", "std", "count"])
    return table.rename(columns={"std": "sd", "count": "n_seeds"}).reset_index()


# ---------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------


def style_axis(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def dot_plot(table: pd.DataFrame, lo: str, hi: str, title: str, note: str, path: Path) -> None:
    """x = biomarkers + 'Mean of 5'; one dot per model with its error bar; zoomed y-axis."""
    models = [m for m in MODEL_ORDER if m in set(table["model"])]
    groups = [*TARGETS, "mean"]
    x = np.r_[np.arange(len(TARGETS)), len(TARGETS) + 0.35]  # small gap before the mean
    offsets = np.linspace(-0.3, 0.3, len(models)) if len(models) > 1 else [0.0]
    ymin = np.floor((table[lo].min() - 0.01) * 50) / 50

    plt.switch_backend("Agg")
    fig, ax = plt.subplots(figsize=(11, 5.2))
    fig.patch.set_facecolor(SURFACE)
    style_axis(ax)
    for off, model in zip(offsets, models):
        d = table[table["model"] == model].set_index("target").loc[groups]
        color, marker = MODEL_STYLE[model]
        ax.errorbar(
            x + off, d["estimate"], yerr=[d["estimate"] - d[lo], d[hi] - d["estimate"]],
            fmt=marker, color=color, markersize=9, elinewidth=1.4, capsize=3,
            markeredgecolor=SURFACE, markeredgewidth=1.2, label=model, linestyle="none",
        )  # fmt: skip
        mean = d.loc["mean"]  # selective direct labels: the summary column only
        ax.annotate(f"{mean['estimate']:.3f}", (x[-1] + off, mean[hi]), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8,
                    color=INK_2, rotation=90)  # fmt: skip
    ax.axvline(len(TARGETS) - 0.5 + 0.175, color=GRID, linewidth=1)
    ax.set_xticks(x, [TARGET_LABELS[g] for g in groups])
    ax.set_xlim(-0.5, x[-1] + 0.5)
    ax.set_ylim(ymin, 1.02)
    ax.set_ylabel("ROC-AUC", color=INK_2, fontsize=10)
    ax.legend(loc="lower left", ncol=len(models), frameon=False, fontsize=9,
              bbox_to_anchor=(0, 1.0), handletextpad=0.3, columnspacing=1.2)  # fmt: skip
    fig.suptitle(title, x=0.01, y=0.99, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.01, note, ha="left", va="bottom", color=INK_2, fontsize=8.5, wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def forest_plot(diffs: pd.DataFrame, path: Path) -> None:
    """One panel per model: (model - XGBoost) test ROC-AUC per biomarker, paired 95% CI."""
    models = [m for m in MODEL_ORDER if m in set(diffs["model"])]
    rows = [*TARGETS, "mean"]
    y = np.arange(len(rows))[::-1]
    span = max(diffs["ci_high"].abs().max(), diffs["ci_low"].abs().max()) * 1.15

    plt.switch_backend("Agg")
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models) + 1.2, 4.6),
                             sharey=True, squeeze=False)  # fmt: skip
    fig.patch.set_facecolor(SURFACE)
    for ax, model in zip(axes[0], models):
        style_axis(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.axvline(0, color=INK_2, linewidth=1)
        color, marker = MODEL_STYLE[model]
        d = diffs[diffs["model"] == model].set_index("target").loc[rows]
        for yi, (_, r) in zip(y, d.iterrows()):
            ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=color, linewidth=2,
                    solid_capstyle="round")  # fmt: skip
            ax.plot(r["difference"], yi, marker=marker, markersize=9, color=color,
                    markerfacecolor=color if r["excludes_zero"] else SURFACE,
                    markeredgewidth=1.6)  # fmt: skip
            ax.annotate(f"{r['difference']:+.3f}", (span, yi), ha="right", va="center",
                        fontsize=8.5, color=INK_2)  # fmt: skip
        ax.set_title(f"{model} - XGBoost", color=INK, fontsize=10.5, loc="left")
        ax.set_xlim(-span, span)
        ax.set_xlabel("Difference in test ROC-AUC", color=INK_2, fontsize=9)
    axes[0][0].set_yticks(y, [TARGET_LABELS[r] for r in rows])
    fig.suptitle(
        "Held-out test set (GSE81538, n = 405): each model minus XGBoost, same tumors",
        x=0.01, ha="left", color=INK, fontsize=12,
    )  # fmt: skip
    fig.text(
        0.01, 0.01,
        "Lines: paired 95% bootstrap CI of the difference (2,000 resamples of test tumors). "
        "\nFilled dot: CI excludes 0. Hollow dot: no clear difference. Right of 0 = better "
        "than XGBoost.",
        ha="left", va="bottom", color=INK_2, fontsize=8.5,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def differences_vs_xgboost(diffs: pd.DataFrame) -> pd.DataFrame:
    """Rows 'A - XGBoost' as is; rows 'XGBoost - B' flipped to 'B - XGBoost'."""
    d = diffs[diffs["metric"] == "roc_auc"]
    parts = d["comparison"].str.split(" - ", expand=True)
    a_first = d[parts[1] == "XGBoost"].assign(model=parts[0])
    flipped = d[parts[0] == "XGBoost"].assign(model=parts[1])
    flipped = flipped.assign(
        difference=-flipped["difference"], ci_low=-flipped["ci_high"], ci_high=-flipped["ci_low"]
    )
    return pd.concat([a_first, flipped])


@app.command()
def main(reports: Path = REPORTS_DIR, figures: Path = FIGURES_DIR):
    # 1. validation, every model
    val = validation_table(reports)
    val.to_csv(reports / "model_comparison_val.csv", index=False)
    val_fig = val.assign(estimate=val["mean"], lo=val["mean"] - val["sd"],
                         hi=val["mean"] + val["sd"])  # fmt: skip
    dot_plot(
        val_fig, "lo", "hi",
        "Validation ROC-AUC by biomarker (GSE96058 validation split, 310-642 labeled tumors)",
        "Dots: mean over seeds 42/43/44; error bars: SD over seeds. TabPFN-Wide's weights are "
        "frozen, so its SD reflects inference randomness only. Inputs: Wilcoxon top-1,000 genes, "
        "except the single-task grade MLP (Kruskal-Wallis top 1,000) and the supervised AE "
        "(5,000 genes).",
        figures / "model_comparison_val_auc.png",
    )  # fmt: skip
    logger.info("saved model_comparison_val_auc.png and model_comparison_val.csv")

    # 2 and 3. test set, from compare_test_mtl.py's paired bootstrap
    test_path = reports / "mtl_test_vs_baselines.csv"
    diff_path = reports / "mtl_test_vs_baselines_differences.csv"
    if not (test_path.exists() and diff_path.exists()):
        logger.warning("run compare_test_mtl.py first: test figures skipped")
        return
    test = pd.read_csv(test_path)
    test = test[test["metric"] == "roc_auc"]
    dot_plot(
        test, "ci_low", "ci_high",
        "Held-out test ROC-AUC by biomarker (GSE81538, n = 405)",
        "Dots: mean over 3 seeds; error bars: 95% bootstrap CI over test tumors (2,000 "
        "resamples, the same draws for every model). All models on the Wilcoxon top-1,000 "
        "genes. Overlapping bars do not settle a comparison: see the paired differences.",
        figures / "model_comparison_test_auc.png",
    )  # fmt: skip
    forest_plot(differences_vs_xgboost(pd.read_csv(diff_path)),
                figures / "model_comparison_test_vs_xgboost.png")  # fmt: skip
    logger.success("saved model_comparison_test_auc.png and model_comparison_test_vs_xgboost.png")


if __name__ == "__main__":
    app()
