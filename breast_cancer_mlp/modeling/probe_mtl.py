"""Representation-level linear probes on MultiTaskMLP shared-trunk embeddings (z).

    make probe_mtl
    uv run python breast_cancer_mlp/modeling/probe_mtl.py --grade-head softmax

Implements the representation-level interpretability check from docs/interpretability_plan.md
and docs/proposal.md §7:
    1. For each of the 6 feature inputs (all, all_sw, wilcoxon1000, wilcoxon1000_sw, pca500,
       pca500_sw), pick the top validation configuration from reports/mtl_sweep_results.csv
       (retraining missing checkpoints on train/val only via held_out_test_mtl.model_for).
    2. Freeze the network in eval mode and extract the 100-unit shared-trunk embedding z for
       training and validation tumors (never touching the held-out GSE81538 test split).
    3. Fit a training-only StandardScaler + L2-regularized LogisticRegression probe per target
       (er, pgr, her2, ki67, grade, pam50) over observed training labels.
    4. Score validation probe ROC-AUC (alongside observed train/val counts, balanced accuracy,
       macro F1, and PR-AUC) and compare probe linear recoverability against each MTL head's
       own nonlinear output.

Outputs:
    reports/mtl_probe_results.csv            per input x seed x target validation metrics
    reports/mtl_probe_summary.csv            mean +/- sd across seeds (plus 5-target mean)
    reports/figures/mtl_probe_comparison.png probe vs MTL head validation ROC-AUC figure

# AI-assisted code notice (per docs/proposal.md §11):
# Drafted with Antigravity AI assistance to wire up the new representation-level linear
# probe deliverable required by docs/interpretability_plan.md and the final assignment
# rubric, including scikit-learn probe APIs and plotting; rewritten to enforce our frozen
# train/val split and training-only StandardScaler fitting without test-set leakage.
"""

from pathlib import Path
from typing import Annotated

from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import typer

from breast_cancer_mlp.config import FIGURES_DIR, RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import FEATURES_DIR, TARGETS, load_features
from breast_cancer_mlp.modeling.held_out_test_mtl import model_for, pick_finalists, setting_name
from breast_cancer_mlp.modeling.mtl import PAM50_CLASSES, MultiTaskMLP, to_probabilities
from breast_cancer_mlp.modeling.sweep_mtl import RESULTS_PATH
from breast_cancer_mlp.modeling.train_mtl import (
    MTL_MODELS_DIR,
    SCORED_TARGETS,
    TrainConfig,
    evaluate_biomarkers,
    pick_device,
    predict_logits,
)

ALL_INPUTS = ["all", "all_sw", "wilcoxon1000", "wilcoxon1000_sw", "pca500", "pca500_sw"]
PROBE_RESULTS_PATH = REPORTS_DIR / "mtl_probe_results.csv"
PROBE_SUMMARY_PATH = REPORTS_DIR / "mtl_probe_summary.csv"
PROBE_FIGURE_PATH = FIGURES_DIR / "mtl_probe_comparison.png"

INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
PROBE_COLOR, MTL_COLOR = "#2a78d6", "#eb6834"
TARGET_LABELS = {
    "er": "ER",
    "pgr": "PgR",
    "her2": "HER2",
    "ki67": "Ki67",
    "grade": "Grade",
    "pam50": "PAM50",
}

app = typer.Typer()


def encode_target(series: pd.Series, target: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (observed_mask, integer_encoded_labels) for one biomarker or PAM50."""
    known = series.notna().to_numpy()
    if target == "pam50":
        mapping = {c: i for i, c in enumerate(PAM50_CLASSES)}
        y = series.loc[known].map(mapping).astype(int).to_numpy()
    elif target == "grade":
        y = series.loc[known].astype(int).to_numpy() - 1
    else:
        y = series.loc[known].astype(int).to_numpy()
    return known, y


@torch.no_grad()
def extract_embeddings(
    model: MultiTaskMLP,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract frozen shared-trunk embeddings z and MTL probabilities without gradients."""
    model.eval()
    X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
    emb_chunks = []
    for i in range(0, len(X_t), batch_size):
        _, z = model(X_t[i : i + batch_size])
        emb_chunks.append(z.float().cpu().numpy())
    embeddings = np.concatenate(emb_chunks, axis=0)
    logits = predict_logits(model, X_t, batch_size=batch_size)
    probs = to_probabilities(logits, model.tasks)
    return embeddings, probs


def fit_linear_probes(
    z_train: np.ndarray,
    y_train: pd.DataFrame,
    targets: list[str] = TARGETS,
    c_reg: float = 1.0,
    balanced: bool = True,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, Pipeline], dict[str, int]]:
    """Fit one training-only StandardScaler + L2 LogisticRegression probe per target."""
    probes: dict[str, Pipeline] = {}
    train_counts: dict[str, int] = {}
    weight_mode = "balanced" if balanced else None
    for target in targets:
        known, y_obs = encode_target(y_train[target], target)
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c_reg,
                max_iter=2000,
                class_weight=weight_mode,
                random_state=seed,
            ),
        )
        pipe.fit(z_train[known], y_obs)
        probes[target] = pipe
        train_counts[target] = int(known.sum())
    return probes, train_counts


def score_linear_probes(
    probes: dict[str, Pipeline],
    z_eval: np.ndarray,
    y_eval: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Score fitted linear probes on held-out embeddings; returns metrics DataFrame and probs."""
    rows = []
    probs_out: dict[str, np.ndarray] = {}
    for target, pipe in probes.items():
        all_probs = pipe.predict_proba(z_eval)
        if target in ("grade", "pam50"):
            probs_out[target] = all_probs
        else:
            probs_out[target] = all_probs[:, 1]

        known, y_true = encode_target(y_eval[target], target)
        p_obs = all_probs[known]
        if target in ("grade", "pam50"):
            auc = roc_auc_score(y_true, p_obs, multi_class="ovr", average="macro")
            n_classes = p_obs.shape[1]
            pr_auc = float(
                np.mean(
                    [
                        average_precision_score((y_true == c).astype(int), p_obs[:, c])
                        for c in range(n_classes)
                    ]
                )
            )
            y_pred = p_obs.argmax(axis=1)
        else:
            p_pos = p_obs[:, 1]
            auc = roc_auc_score(y_true, p_pos)
            pr_auc = average_precision_score(y_true, p_pos)
            y_pred = (p_pos >= 0.5).astype(int)

        rows.append(
            {
                "target": target,
                "n_eval": int(known.sum()),
                "probe_roc_auc": float(auc),
                "probe_pr_auc": float(pr_auc),
                "probe_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "probe_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            }
        )
    return pd.DataFrame(rows).set_index("target"), probs_out


def select_input_configs(
    sweep: pd.DataFrame,
    inputs: list[str],
    grade_head: str = "",
) -> list[TrainConfig]:
    """Pick the top validation setting per input from sweep_mtl results."""
    filtered = sweep
    if grade_head:
        if grade_head not in ("softmax", "ordinal"):
            raise typer.BadParameter("--grade-head must be '', 'softmax', or 'ordinal'")
        filtered = filtered[filtered["grade_head"] == grade_head]
        if filtered.empty:
            raise ValueError(f"No sweep rows match grade_head={grade_head!r}")
    return pick_finalists(filtered, top=1, features=inputs)


def summarize_probes(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed probe and MTL metrics per input x setting x target, plus 5-target mean."""
    metric_cols = [
        "probe_roc_auc",
        "mtl_roc_auc",
        "delta_roc_auc",
        "probe_pr_auc",
        "probe_balanced_accuracy",
        "mtl_balanced_accuracy",
        "probe_macro_f1",
        "mtl_macro_f1",
    ]
    per_target = results.groupby(["input", "setting", "target"], as_index=False).agg(
        n_train=("n_train", "first"),
        n_val=("n_val", "first"),
        n_seeds=("seed", "nunique"),
        **{f"{c}_mean": (c, "mean") for c in metric_cols},
        **{f"{c}_std": (c, "std") for c in metric_cols},
    )

    scored = results[results["target"].isin(SCORED_TARGETS)]
    per_seed_mean = scored.groupby(["input", "setting", "seed"], as_index=False)[
        metric_cols
    ].mean()
    five_mean = per_seed_mean.groupby(["input", "setting"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        **{f"{c}_mean": (c, "mean") for c in metric_cols},
        **{f"{c}_std": (c, "std") for c in metric_cols},
    )
    five_mean["target"] = "mean_5"
    five_mean["n_train"] = np.nan
    five_mean["n_val"] = np.nan

    combined = pd.concat([per_target, five_mean], ignore_index=True)
    target_order = {t: i for i, t in enumerate([*TARGETS, "mean_5"])}
    combined["_order"] = combined["target"].map(target_order)
    combined = combined.sort_values(["input", "_order"]).drop(columns="_order")
    return combined.reset_index(drop=True)


def plot_probe_comparison(summary: pd.DataFrame, inputs: list[str], path: Path) -> None:
    """Plot validation linear probe ROC-AUC vs MTL nonlinear head ROC-AUC across all 6 inputs."""
    plt.switch_backend("Agg")
    cols = [*TARGETS, "mean_5"]
    titles = {**TARGET_LABELS, "mean_5": "Mean (5 primary)"}
    nrows, ncols = 2, int(np.ceil(len(cols) / 2))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 8.0), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(len(inputs))
    width = 0.36

    for ax, target in zip(axes.flat, cols):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)

        sub = summary[summary["target"] == target].set_index("input").reindex(inputs)
        p_vals = sub["probe_roc_auc_mean"].to_numpy()
        p_err = sub["probe_roc_auc_std"].fillna(0.0).to_numpy()
        m_vals = sub["mtl_roc_auc_mean"].to_numpy()
        m_err = sub["mtl_roc_auc_std"].fillna(0.0).to_numpy()

        ax.bar(
            x - width / 2,
            p_vals,
            width,
            yerr=p_err,
            capsize=2.5,
            color=PROBE_COLOR,
            edgecolor=SURFACE,
            label="Linear probe (z)",
        )
        valid_mtl = ~np.isnan(m_vals)
        if valid_mtl.any():
            ax.bar(
                x[valid_mtl] + width / 2,
                m_vals[valid_mtl],
                width,
                yerr=m_err[valid_mtl],
                capsize=2.5,
                color=MTL_COLOR,
                edgecolor=SURFACE,
                label="MTL head (nonlinear)",
            )
        ax.set_title(titles[target], color=INK, fontsize=11, loc="left")
        ax.set_xticks(x, inputs, rotation=25, ha="right", fontsize=8.5, color=INK_MUTED)
        ax.set_ylim(0.75, 1.01)
        ax.tick_params(axis="y", colors=INK_MUTED, labelsize=8.5)
        if target in ("er", "ki67"):
            ax.set_ylabel("Validation ROC-AUC", color=INK_MUTED, fontsize=9)

    for ax in list(axes.flat)[len(cols) :]:
        ax.set_visible(False)

    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle(
        "Representation-level linear probes on MultiTaskMLP shared trunk (z ∈ ℝ¹⁰⁰)\n"
        "GSE96058 validation split (n = 655): mean ± SD across 3 training seeds",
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
    inputs: Annotated[
        str,
        typer.Option(help="Comma-separated inputs from features.py."),
    ] = ",".join(ALL_INPUTS),
    grade_head: Annotated[
        str,
        typer.Option(help="Optional filter: 'softmax', 'ordinal', or '' for top overall."),
    ] = "",
    c_reg: Annotated[
        float,
        typer.Option(help="Inverse L2 regularization C for LogisticRegression."),
    ] = 1.0,
    balanced: Annotated[
        bool,
        typer.Option(help="Use class_weight='balanced' on linear probes."),
    ] = True,
    sweep_results_path: Path = RESULTS_PATH,
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MTL_MODELS_DIR,
    results_path: Path = PROBE_RESULTS_PATH,
    summary_path: Path = PROBE_SUMMARY_PATH,
    figure_path: Path = PROBE_FIGURE_PATH,
):
    """Run training-only L2 linear probes on frozen MTL shared-trunk embeddings across all inputs."""
    if not sweep_results_path.exists():
        raise typer.BadParameter(f"{sweep_results_path} not found: run sweep_mtl.py first")

    chosen_inputs = [item.strip() for item in inputs.split(",") if item.strip()]
    sweep = pd.read_csv(sweep_results_path)
    configs = select_input_configs(sweep, chosen_inputs, grade_head=grade_head)
    device = pick_device()

    rows = []
    cached_features: dict[str, dict] = {}
    for cfg in configs:
        if cfg.features not in cached_features:
            cached_features[cfg.features] = load_features(cfg.features, features_dir)
        data = cached_features[cfg.features]
        X_train, y_train = data["train"]
        X_val, y_val = data["val"]

        model, tasks, _ = model_for(cfg, features_dir, models_dir, device)
        z_train, _ = extract_embeddings(model, X_train, device)
        z_val, val_mtl_probs = extract_embeddings(model, X_val, device)

        mtl_val_df = evaluate_biomarkers(val_mtl_probs, y_val, tasks)
        probes, train_counts = fit_linear_probes(
            z_train,
            y_train,
            targets=TARGETS,
            c_reg=c_reg,
            balanced=balanced,
            seed=RANDOM_SEED,
        )
        probe_val_df, _ = score_linear_probes(probes, z_val, y_val)

        sname = setting_name(cfg.name())
        for target in TARGETS:
            p_row = probe_val_df.loc[target]
            has_mtl_head = target in mtl_val_df.index
            m_auc = float(mtl_val_df.loc[target, "roc_auc"]) if has_mtl_head else np.nan
            m_bacc = float(mtl_val_df.loc[target, "balanced_accuracy"]) if has_mtl_head else np.nan
            m_f1 = float(mtl_val_df.loc[target, "macro_f1"]) if has_mtl_head else np.nan
            rows.append(
                {
                    "input": cfg.features,
                    "setting": sname,
                    "seed": cfg.seed,
                    "run_name": cfg.name(),
                    "target": target,
                    "n_train": train_counts[target],
                    "n_val": int(p_row["n_eval"]),
                    "probe_roc_auc": float(p_row["probe_roc_auc"]),
                    "mtl_roc_auc": m_auc,
                    "delta_roc_auc": float(p_row["probe_roc_auc"] - m_auc)
                    if has_mtl_head
                    else np.nan,
                    "probe_pr_auc": float(p_row["probe_pr_auc"]),
                    "probe_balanced_accuracy": float(p_row["probe_balanced_accuracy"]),
                    "mtl_balanced_accuracy": m_bacc,
                    "probe_macro_f1": float(p_row["probe_macro_f1"]),
                    "mtl_macro_f1": m_f1,
                }
            )
        mean_probe = probe_val_df.loc[SCORED_TARGETS, "probe_roc_auc"].mean()
        mean_mtl = mtl_val_df.loc[SCORED_TARGETS, "roc_auc"].mean()
        logger.info(
            f"{cfg.name()} | mean 5-target val AUC: probe={mean_probe:.4f} vs MTL={mean_mtl:.4f}"
        )

    results = pd.DataFrame(rows)
    summary = summarize_probes(results)

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    summary.to_csv(summary_path, index=False)
    plot_probe_comparison(summary, chosen_inputs, figure_path)
    logger.success(f"Saved probe results to {results_path}, {summary_path}, and {figure_path}")

    display = summary[summary["target"] == "mean_5"][
        [
            "input",
            "setting",
            "probe_roc_auc_mean",
            "probe_roc_auc_std",
            "mtl_roc_auc_mean",
            "delta_roc_auc_mean",
        ]
    ]
    print("\nMean 5-target linear probe vs MTL nonlinear head (validation ROC-AUC):")
    print(display.round(4).to_string(index=False))

    pam50 = summary[summary["target"] == "pam50"][
        [
            "input",
            "setting",
            "n_train",
            "n_val",
            "probe_roc_auc_mean",
            "probe_roc_auc_std",
            "mtl_roc_auc_mean",
        ]
    ]
    print("\nPAM50 linear recoverability from shared trunk z (validation ROC-AUC):")
    print(pam50.round(4).to_string(index=False))


if __name__ == "__main__":
    app()
