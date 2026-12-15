"""Explanation sanity checks for MultiTaskMLP Integrated Gradients on validation.

    make sanity_checks_mtl
    uv run python breast_cancer_mlp/modeling/sanity_checks_mtl.py --grade-head softmax

Implements the two sanity checks specified in docs/interpretability_plan.md and
docs/proposal.md §7 strictly on the GSE96058 validation split (n = 655):
    1. Weight randomization: Deep-copy each fitted MultiTaskMLP, keep its training-fit
       StandardScaler/PCA pipeline fixed, re-initialize all neural weights (Kaiming/normal),
       recompute Integrated Gradients (IG) on validation, and report Spearman rank
       correlation and top-k gene overlap against the fitted model (plus ROC-AUC collapse).
    2. Top-k gene deletion test: Mask the top 1%, 5%, and 10% of IG-ranked genes back to
       their training-set mean (0 in z-scored gene space, projected through GeneSpaceModel
       for pca500), measure mean |delta logit|, probability shift, and validation ROC-AUC
       drop, and compare against repeated size-matched random-gene deletions.

Outputs:
    reports/mtl_sanity_weight_randomization.csv
    reports/mtl_sanity_deletion_test.csv
    reports/mtl_sanity_summary.csv
    reports/figures/mtl_sanity_checks.png

# AI-assisted code notice (per docs/proposal.md §11):
# Drafted with Antigravity AI assistance to implement the pre-registered weight
# randomization and top-k gene deletion sanity checks for the final deliverables;
# rewritten to reuse GeneSpaceModel/integrated_gradients and enforce validation-only
# evaluation with fixed training-fit preprocessing.
"""

import copy
from pathlib import Path
from typing import Annotated

import joblib
from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
import typer

from breast_cancer_mlp.config import FIGURES_DIR, MODELS_DIR, RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import FEATURES_DIR, sample_normalize
from breast_cancer_mlp.modeling.gene_analysis_mtl import (
    TARGETS,
    GeneSpaceModel,
    integrated_gradients,
)
from breast_cancer_mlp.modeling.held_out_test_mtl import model_for, setting_name
from breast_cancer_mlp.modeling.mtl import MultiTaskMLP, OrdinalOutput
from breast_cancer_mlp.modeling.probe_mtl import ALL_INPUTS, select_input_configs
from breast_cancer_mlp.modeling.sweep_mtl import RESULTS_PATH
from breast_cancer_mlp.modeling.train_mtl import MTL_MODELS_DIR, pick_device
from breast_cancer_mlp.split import column_groups, load_split

DELETION_FRACTIONS = (0.01, 0.05, 0.10)
WEIGHT_RAND_PATH = REPORTS_DIR / "mtl_sanity_weight_randomization.csv"
DELETION_PATH = REPORTS_DIR / "mtl_sanity_deletion_test.csv"
SANITY_SUMMARY_PATH = REPORTS_DIR / "mtl_sanity_summary.csv"
SANITY_FIGURE_PATH = FIGURES_DIR / "mtl_sanity_checks.png"

INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TOP_COLOR, RAND_COLOR, ALT_COLOR = "#2a78d6", "#9a9892", "#eb6834"

app = typer.Typer()


def randomize_model_weights(model: MultiTaskMLP, seed: int) -> MultiTaskMLP:
    """Copy a fitted MultiTaskMLP and re-initialize all neural weights (Kaiming/normal)."""
    rand_model = copy.deepcopy(model)
    cpu_gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for module in rand_model.modules():
            if isinstance(module, nn.Linear):
                w = torch.empty_like(module.weight, device="cpu")
                nn.init.kaiming_normal_(w, nonlinearity="relu", generator=cpu_gen)
                module.weight.copy_(w.to(module.weight.device))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, OrdinalOutput):
                w = torch.empty_like(module.score.weight, device="cpu")
                nn.init.kaiming_normal_(w, nonlinearity="linear", generator=cpu_gen)
                module.score.weight.copy_(w.to(module.score.weight.device))
                nn.init.zeros_(module.bias)
    return rand_model.eval()


def target_groups(y: pd.DataFrame, target: str) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (group A, group B) for Beebe-Wang signed IG ranking."""
    if target == "grade":
        a = (y["grade"] == 3).fillna(False).to_numpy(dtype=bool)
        b = (y["grade"] == 1).fillna(False).to_numpy(dtype=bool)
        return a, b
    a = (y[target] == 1).fillna(False).to_numpy(dtype=bool)
    b = (y[target] == 0).fillna(False).to_numpy(dtype=bool)
    return a, b


def target_auc(probs: np.ndarray, y: pd.DataFrame, target: str) -> float:
    """Validation ROC-AUC for one target on its observed rows."""
    known = y[target].notna().to_numpy()
    if target == "grade":
        y_true = y.loc[known, "grade"].astype(int).to_numpy() - 1
        return float(roc_auc_score(y_true, probs[known], multi_class="ovr", average="macro"))
    y_true = y.loc[known, target].astype(int).to_numpy()
    return float(roc_auc_score(y_true, probs[known]))


def top_k_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Fraction of top-k indices shared between two score vectors."""
    k = min(k, len(a))
    top_a = set(np.argsort(-a)[:k].tolist())
    top_b = set(np.argsort(-b)[:k].tolist())
    return float(len(top_a & top_b) / k)


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation handling constant vectors cleanly."""
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    stat = float(spearmanr(a, b).statistic)
    return 0.0 if np.isnan(stat) else stat


def eval_prob_shift(p_orig: np.ndarray, p_masked: np.ndarray, target: str) -> float:
    """Mean probability shift (|dp| for binary, 0.5 * L1 TV distance for 3-class grade)."""
    if target == "grade":
        return float(0.5 * np.abs(p_masked - p_orig).sum(axis=1).mean())
    return float(np.abs(p_masked - p_orig).mean())


@torch.no_grad()
def predict_scores_and_probs(
    f: GeneSpaceModel, genes: torch.Tensor
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return ({target: scalar_logit_score}, {target: probabilities}) from gene-space input."""
    scores_t = f.predict_scores(genes)
    probs = f.predict_probs(genes)
    scores = {t: v.float().cpu().numpy() for t, v in scores_t.items()}
    return scores, probs


def run_sanity_for_model(
    cfg,
    model: MultiTaskMLP,
    fitted: dict,
    x_val: torch.Tensor,
    y_val: pd.DataFrame,
    steps: int,
    n_random: int,
    device: torch.device,
) -> tuple[list[dict], list[dict]]:
    """Run weight randomization and top-k gene deletion sanity checks for one fitted model."""
    sname = setting_name(cfg.name())
    n_genes = x_val.shape[1]

    fitted_f = GeneSpaceModel(model, fitted["pipeline"], device).eval()
    rand_model = randomize_model_weights(model, RANDOM_SEED + cfg.seed).to(device)
    rand_f = GeneSpaceModel(rand_model, fitted["pipeline"], device).eval()
    baseline = fitted_f.mean

    orig_scores, orig_probs = predict_scores_and_probs(fitted_f, x_val)
    _, rand_probs = predict_scores_and_probs(rand_f, x_val)

    rand_rows, del_rows = [], []
    rng = np.random.default_rng(RANDOM_SEED + cfg.seed)

    for target in TARGETS:
        group_a, group_b = target_groups(y_val, target)
        known = y_val[target].notna().to_numpy()

        ig_fit_t, _ = integrated_gradients(fitted_f, x_val, baseline, target, steps)
        ig_rnd_t, _ = integrated_gradients(rand_f, x_val, baseline, target, steps)
        ig_fit = ig_fit_t.cpu().numpy()
        ig_rnd = ig_rnd_t.cpu().numpy()

        fit_signed = ig_fit[group_a].mean(axis=0) - ig_fit[group_b].mean(axis=0)
        rnd_signed = ig_rnd[group_a].mean(axis=0) - ig_rnd[group_b].mean(axis=0)
        fit_abs = np.abs(ig_fit).mean(axis=0)
        rnd_abs = np.abs(ig_rnd).mean(axis=0)

        fit_auc = target_auc(orig_probs[target], y_val, target)
        rnd_auc = target_auc(rand_probs[target], y_val, target)
        k_5pct = max(1, round(0.05 * n_genes))

        rand_rows.append(
            {
                "input": cfg.features,
                "setting": sname,
                "seed": cfg.seed,
                "run_name": cfg.name(),
                "target": target,
                "n_genes": n_genes,
                "fitted_val_auc": fit_auc,
                "random_val_auc": rnd_auc,
                "spearman_signed": safe_spearman(fit_signed, rnd_signed),
                "spearman_abs": safe_spearman(fit_abs, rnd_abs),
                "top20_overlap_signed": top_k_overlap(fit_signed, rnd_signed, 20),
                "top50_overlap_signed": top_k_overlap(fit_signed, rnd_signed, 50),
                "top5pct_overlap_signed": top_k_overlap(fit_signed, rnd_signed, k_5pct),
                "top20_overlap_abs": top_k_overlap(fit_abs, rnd_abs, 20),
                "top50_overlap_abs": top_k_overlap(fit_abs, rnd_abs, 50),
                "top5pct_overlap_abs": top_k_overlap(fit_abs, rnd_abs, k_5pct),
            }
        )

        order_abs = np.argsort(-fit_abs)
        for frac in DELETION_FRACTIONS:
            k_del = max(1, round(frac * n_genes))
            top_idx = torch.tensor(order_abs[:k_del], dtype=torch.long, device=device)

            x_top = x_val.clone()
            x_top[:, top_idx] = baseline[top_idx]
            top_scores, top_probs = predict_scores_and_probs(fitted_f, x_top)

            top_dlogit_vec = top_scores[target] - orig_scores[target]
            top_abs_dlogit = float(np.abs(top_dlogit_vec[known]).mean())
            top_dprob = eval_prob_shift(
                orig_probs[target][known], top_probs[target][known], target
            )
            top_auc_masked = target_auc(top_probs[target], y_val, target)
            top_auc_drop = fit_auc - top_auc_masked
            top_dir_shift = float(top_dlogit_vec[group_a].mean() - top_dlogit_vec[group_b].mean())

            rnd_dlogits, rnd_dprobs, rnd_auc_drops = [], [], []
            for _ in range(n_random):
                r_idx = torch.tensor(
                    rng.choice(n_genes, size=k_del, replace=False),
                    dtype=torch.long,
                    device=device,
                )
                x_rnd = x_val.clone()
                x_rnd[:, r_idx] = baseline[r_idx]
                r_scores, r_probs = predict_scores_and_probs(fitted_f, x_rnd)
                rnd_dlogits.append(
                    float(np.abs((r_scores[target] - orig_scores[target])[known]).mean())
                )
                rnd_dprobs.append(
                    eval_prob_shift(orig_probs[target][known], r_probs[target][known], target)
                )
                rnd_auc_drops.append(fit_auc - target_auc(r_probs[target], y_val, target))

            del_rows.append(
                {
                    "input": cfg.features,
                    "setting": sname,
                    "seed": cfg.seed,
                    "run_name": cfg.name(),
                    "target": target,
                    "n_genes": n_genes,
                    "fraction": frac,
                    "k_deleted": k_del,
                    "orig_val_auc": fit_auc,
                    "top_masked_auc": top_auc_masked,
                    "top_auc_drop": top_auc_drop,
                    "rand_auc_drop_mean": float(np.mean(rnd_auc_drops)),
                    "rand_auc_drop_std": float(np.std(rnd_auc_drops, ddof=1))
                    if n_random > 1
                    else 0.0,
                    "excess_auc_drop": float(top_auc_drop - np.mean(rnd_auc_drops)),
                    "top_abs_delta_logit": top_abs_dlogit,
                    "rand_abs_delta_logit_mean": float(np.mean(rnd_dlogits)),
                    "delta_logit_ratio": float(top_abs_dlogit / max(np.mean(rnd_dlogits), 1e-12)),
                    "top_abs_delta_prob": top_dprob,
                    "rand_abs_delta_prob_mean": float(np.mean(rnd_dprobs)),
                    "signed_group_delta_logit": top_dir_shift,
                }
            )
    return rand_rows, del_rows


def summarize_sanity(rand_df: pd.DataFrame, del_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-input x target summary across seeds combining randomization and 5% deletion."""
    r_sum = rand_df.groupby(["input", "setting", "target"], as_index=False).agg(
        fitted_val_auc=("fitted_val_auc", "mean"),
        random_val_auc=("random_val_auc", "mean"),
        spearman_signed_mean=("spearman_signed", "mean"),
        spearman_abs_mean=("spearman_abs", "mean"),
        top5pct_overlap_signed=("top5pct_overlap_signed", "mean"),
        top5pct_overlap_abs=("top5pct_overlap_abs", "mean"),
    )
    d5 = del_df[del_df["fraction"] == 0.05]
    d_sum = d5.groupby(["input", "setting", "target"], as_index=False).agg(
        top5pct_auc_drop=("top_auc_drop", "mean"),
        rand5pct_auc_drop=("rand_auc_drop_mean", "mean"),
        top5pct_abs_dlogit=("top_abs_delta_logit", "mean"),
        rand5pct_abs_dlogit=("rand_abs_delta_logit_mean", "mean"),
        top5pct_dlogit_ratio=("delta_logit_ratio", "mean"),
    )
    return r_sum.merge(d_sum, on=["input", "setting", "target"])


def plot_sanity_checks(
    rand_df: pd.DataFrame, del_df: pd.DataFrame, inputs: list[str], path: Path
) -> None:
    """Two-panel summary: weight randomization collapse (left) and deletion AUC drop (right)."""
    plt.switch_backend("Agg")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    fig.patch.set_facecolor(SURFACE)
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    r_agg = (
        rand_df.groupby(["input", "seed"])[
            ["spearman_signed", "spearman_abs", "top5pct_overlap_abs"]
        ]
        .mean()
        .groupby("input")
        .agg(["mean", "std"])
        .reindex(inputs)
    )
    x = np.arange(len(inputs))
    w = 0.25
    ax1.bar(
        x - w,
        r_agg[("spearman_signed", "mean")],
        w,
        yerr=r_agg[("spearman_signed", "std")].fillna(0),
        capsize=2.5,
        color=TOP_COLOR,
        label="Spearman ρ (signed IG)",
    )
    ax1.bar(
        x,
        r_agg[("spearman_abs", "mean")],
        w,
        yerr=r_agg[("spearman_abs", "std")].fillna(0),
        capsize=2.5,
        color=ALT_COLOR,
        label="Spearman ρ (|IG|)",
    )
    ax1.bar(
        x + w,
        r_agg[("top5pct_overlap_abs", "mean")],
        w,
        yerr=r_agg[("top5pct_overlap_abs", "std")].fillna(0),
        capsize=2.5,
        color=RAND_COLOR,
        label="Top-5% overlap (|IG|)",
    )
    ax1.axhline(0.0, color=INK_MUTED, linewidth=0.8, linestyle="--")
    ax1.set_xticks(x, inputs, rotation=25, ha="right", fontsize=8.5, color=INK_MUTED)
    ax1.set_ylabel("Correlation / overlap with fitted IG", color=INK_MUTED, fontsize=9)
    ax1.set_title("Weight randomization check (validation)", color=INK, fontsize=11, loc="left")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax1.set_ylim(-0.15, 0.35)

    d_agg = (
        del_df.groupby(["fraction", "input", "seed"])[["top_auc_drop", "rand_auc_drop_mean"]]
        .mean()
        .groupby(["fraction", "input"])
        .mean()
    )
    fracs = list(DELETION_FRACTIONS)
    palette = ["#2a78d6", "#1baf7a", "#eb6834", "#9b59b6", "#eda100", "#e87ba4"]
    for idx, inp in enumerate(inputs):
        top_drops = [d_agg.loc[(f, inp), "top_auc_drop"] for f in fracs]
        rnd_drops = [d_agg.loc[(f, inp), "rand_auc_drop_mean"] for f in fracs]
        c = palette[idx % len(palette)]
        ax2.plot(
            [f * 100 for f in fracs],
            top_drops,
            marker="o",
            linewidth=2,
            color=c,
            label=f"{inp} (top IG)",
        )
        ax2.plot(
            [f * 100 for f in fracs],
            rnd_drops,
            marker="x",
            linewidth=1.2,
            linestyle="--",
            color=c,
            alpha=0.55,
            label=f"{inp} (rand)" if idx == 0 else None,
        )
    ax2.set_xticks([1, 5, 10], ["1%", "5%", "10%"])
    ax2.set_xlabel("% of genes masked to training mean", color=INK_MUTED, fontsize=9)
    ax2.set_ylabel("Mean validation ROC-AUC drop", color=INK_MUTED, fontsize=9)
    ax2.set_title("Top-k IG deletion vs size-matched random", color=INK, fontsize=11, loc="left")
    ax2.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper left")

    fig.suptitle(
        "Integrated Gradients explanation sanity checks on GSE96058 validation (n = 655)",
        x=0.015,
        ha="left",
        color=INK,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


@app.command()
def main(
    inputs: Annotated[
        str, typer.Option(help="Comma-separated inputs from features.py.")
    ] = ",".join(ALL_INPUTS),
    grade_head: Annotated[
        str, typer.Option(help="Optional filter: 'softmax', 'ordinal', or '' for top overall.")
    ] = "",
    steps: Annotated[int, typer.Option(help="IG integration steps.")] = 50,
    n_random: Annotated[int, typer.Option(help="Random-deletion repeats per fraction.")] = 10,
    sweep_results_path: Path = RESULTS_PATH,
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MTL_MODELS_DIR,
    feature_models_dir: Path = MODELS_DIR / "features",
    weight_rand_path: Path = WEIGHT_RAND_PATH,
    deletion_path: Path = DELETION_PATH,
    summary_path: Path = SANITY_SUMMARY_PATH,
    figure_path: Path = SANITY_FIGURE_PATH,
):
    """Run weight randomization and top-k gene deletion sanity checks on validation."""
    if not sweep_results_path.exists():
        raise typer.BadParameter(f"{sweep_results_path} not found: run sweep_mtl.py first")

    chosen_inputs = [item.strip() for item in inputs.split(",") if item.strip()]
    sweep = pd.read_csv(sweep_results_path)
    configs = select_input_configs(sweep, chosen_inputs, grade_head=grade_head)
    device = pick_device()

    _, val_df, _ = load_split()
    _, _, all_genes = column_groups(val_df)
    y_val = val_df[TARGETS]

    fitted_inputs: dict[str, dict] = {}
    x_val_cache: dict[str, torch.Tensor] = {}
    rand_rows, del_rows = [], []

    for cfg in configs:
        if cfg.features not in fitted_inputs:
            fpath = feature_models_dir / f"{cfg.features}.joblib"
            if not fpath.exists():
                raise FileNotFoundError(f"{fpath} missing. Run `make features` first.")
            fitted = joblib.load(fpath)
            fitted_inputs[cfg.features] = fitted
            if cfg.features.endswith("_sw"):
                genes_df = sample_normalize(val_df[all_genes])[fitted["genes"]]
            else:
                genes_df = val_df[fitted["genes"]]
            x_val_cache[cfg.features] = torch.tensor(
                genes_df.to_numpy(), dtype=torch.float32, device=device
            )

        model, _, _ = model_for(cfg, features_dir, models_dir, device)
        r_rows, d_rows = run_sanity_for_model(
            cfg,
            model,
            fitted_inputs[cfg.features],
            x_val_cache[cfg.features],
            y_val,
            steps,
            n_random,
            device,
        )
        rand_rows.extend(r_rows)
        del_rows.extend(d_rows)
        logger.info(
            f"{cfg.name()} | sanity checks complete (mean |rho_signed|="
            f"{np.mean([abs(r['spearman_signed']) for r in r_rows]):.3f})"
        )

    rand_df = pd.DataFrame(rand_rows)
    del_df = pd.DataFrame(del_rows)
    summary = summarize_sanity(rand_df, del_df)

    weight_rand_path.parent.mkdir(parents=True, exist_ok=True)
    rand_df.to_csv(weight_rand_path, index=False)
    del_df.to_csv(deletion_path, index=False)
    summary.to_csv(summary_path, index=False)
    plot_sanity_checks(rand_df, del_df, chosen_inputs, figure_path)
    logger.success(
        f"Saved sanity check outputs to {weight_rand_path.parent} and {figure_path.name}"
    )

    print("\nWeight randomization summary (mean across targets & seeds):")
    print(
        rand_df.groupby("input")[
            [
                "fitted_val_auc",
                "random_val_auc",
                "spearman_signed",
                "spearman_abs",
                "top5pct_overlap_abs",
            ]
        ]
        .mean()
        .reindex(chosen_inputs)
        .round(4)
        .to_string()
    )
    print("\nTop-k IG deletion vs random deletion (mean across targets & seeds):")
    print(
        del_df.groupby(["input", "fraction"])[
            [
                "top_auc_drop",
                "rand_auc_drop_mean",
                "excess_auc_drop",
                "top_abs_delta_logit",
                "rand_abs_delta_logit_mean",
                "delta_logit_ratio",
            ]
        ]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    app()
