"""Latent-space analysis of the VAE finalists (plan: Procedure, step 5; Questions, 3).

    make latent_analysis_vae                 # after held_out_test_vae.py (reuses its models)
    uv run python breast_cancer_mlp/modeling/latent_analysis_vae.py --features wilcoxon1000

Question: does the latent space mostly separate tumors by cohort (GSE96058, RNAlater,
train + val) versus GSE81538 (flash-frozen, the held-out test cohort), or by biology?
Run after every setting is frozen: it encodes the GSE81538 tumors.

1. Cohort separability (the result). A logistic regression predicts cohort from each
   embedding, scored by 5-fold stratified cross-validated ROC-AUC over all 3,678 tumors.
   0.5 = no cohort signal. Embeddings: mu of the arm A, B and Blinear finalists (every seed),
   and PCA of the same input with the same number of components, fit on training tumors
   only. The question is whether the cohort signal is smaller in mu than in PCA.

2. t-SNE plots (illustration only). One figure per input: rows = arm A, B and Blinear mu
   (seed 42) and the PCA control at each finalist's latent size; columns = colored by cohort,
   PAM50 and ER. Same t-SNE settings as notebooks 3.0/3.1 (perplexity 30, PCA init, seed
   42), so the figures can be compared with the separate autoencoder models'. t-SNE
   distances between clusters are not meaningful; the cohort AUC in each panel title is.

Models come from models/vae/<run_name>/ (saved by held_out_test_vae.py); a missing one is
retrained with the same settings and seed, as there.

Outputs:
    reports/vae_cohort_separability.csv          one row per embedding and seed: fold AUCs
    reports/vae_cohort_separability_summary.csv  per embedding: mean and sd over seeds
    reports/figures/vae_tsne_<input>.png         one figure per input
"""

from pathlib import Path
from typing import Annotated

from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import typer

from breast_cancer_mlp.config import FIGURES_DIR, RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import FEATURES_DIR, SPLITS, load_features
from breast_cancer_mlp.modeling.compare_test_all_models import INK, INK_2, SURFACE
from breast_cancer_mlp.modeling.held_out_test_vae import (
    INPUT_ORDER,
    configs_for,
    pca_label,
    pick_finalists,
    vae_for,
    vae_label,
)
from breast_cancer_mlp.modeling.mtl import PAM50_CLASSES
from breast_cancer_mlp.modeling.sweep_vae import RESULTS_PATH
from breast_cancer_mlp.modeling.train_mtl import pick_device
from breast_cancer_mlp.modeling.train_vae import VAE_ARMS, VAE_MODELS_DIR
from breast_cancer_mlp.modeling.vae import encode_mu

SEPARABILITY_PATH = REPORTS_DIR / "vae_cohort_separability.csv"
SEPARABILITY_SUMMARY_PATH = REPORTS_DIR / "vae_cohort_separability_summary.csv"
N_FOLDS = 5
TSNE_SEED = RANDOM_SEED

COHORTS = {0: "GSE96058 (RNAlater)", 1: "GSE81538 (flash-frozen)"}
# validated categorical palette (dataviz reference instance), fixed order per legend
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MISSING = "#c9c8c3"

app = typer.Typer()


def all_tumors(features: str, features_dir: Path) -> tuple[dict, pd.DataFrame]:
    """({split: X}, labels of every tumor with a cohort column: 1 = GSE81538, the test split)."""
    data = load_features(features, features_dir)
    X = {s: data[s][0] for s in SPLITS}
    # cohort = 1 for the flash-frozen test tumors, 0 for the rest
    labels = pd.concat([data[s][1].assign(cohort=int(s == "test")) for s in SPLITS])
    return X, labels


def cohort_auc(Z: np.ndarray, cohort: np.ndarray) -> np.ndarray:
    """Fold ROC-AUCs of a logistic regression predicting cohort from Z (stratified 5-fold)."""
    # simple linear probe: if a linear model can tell the cohorts apart, the signal is there
    clf = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")
    )
    # stratified so each fold keeps the same cohort mix (405 test vs ~3.3k others)
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    return cross_val_score(clf, Z, cohort, cv=folds, scoring="roc_auc")


def tsne(Z: np.ndarray) -> np.ndarray:
    """2-D t-SNE with the settings of notebooks 3.0/3.1."""
    # same t-SNE settings as the earlier notebooks so the plots line up
    return TSNE(2, perplexity=30, random_state=TSNE_SEED, init="pca").fit_transform(Z)


def scatter_by(ax, E: np.ndarray, values: pd.Series, classes: list, names: list) -> None:
    """Points colored by class in fixed palette order; unlabelled tumors in gray underneath."""
    missing = values.isna().to_numpy()
    # draw unlabeled tumors first, in gray, so they sit underneath
    if missing.any():
        ax.scatter(E[missing, 0], E[missing, 1], s=3, c=MISSING, linewidths=0,
                   label=f"missing ({missing.sum()})", zorder=1)  # fmt: skip
    for k, (cls, name) in enumerate(zip(classes, names)):
        m = (values == cls).to_numpy()
        ax.scatter(E[m, 0], E[m, 1], s=4, c=CATEGORICAL[k], linewidths=0, alpha=0.75,
                   label=f"{name} ({m.sum()})", zorder=2 + k)  # fmt: skip


def plot_tsne(
    features: str,
    rows: list[tuple[str, np.ndarray, float]],
    labels: pd.DataFrame,
    path: Path,
) -> None:
    """rows: (embedding name, t-SNE coordinates, cohort AUC)."""
    plt.switch_backend("Agg")
    columns = [
        ("cohort", "cohort", [0, 1], list(COHORTS.values())),
        ("PAM50 subtype", "pam50", PAM50_CLASSES, PAM50_CLASSES),
        ("ER status", "er", [1.0, 0.0], ["ER positive", "ER negative"]),
    ]
    fig, axes = plt.subplots(len(rows), 3, figsize=(15, 4.6 * len(rows)), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for r, (name, E, auc) in enumerate(rows):
        for c, (title, col, classes, names) in enumerate(columns):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            scatter_by(ax, E, labels[col], classes, names)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#e4e3df")
            if c == 0:
                ax.set_ylabel(f"{name}\ncohort AUC {auc:.2f}", color=INK, fontsize=10)
            if r == 0:
                ax.set_title(f"Colored by {title}", color=INK, fontsize=11)
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.0), frameon=False,
                          fontsize=8, markerscale=3, ncol=2)  # fmt: skip
    fig.suptitle(
        f"t-SNE of the latent space, input {features} (all 3,678 tumors)\n"
        "Rows: VAE latent mean mu (seed 42) and the PCA control of the same size. "
        "Cohort AUC: 5-fold cross-validated logistic regression\npredicting cohort from the "
        "embedding, mean over seeds (0.5 = no cohort signal). t-SNE: perplexity 30, "
        "PCA init, seed 42; distances between clusters are not meaningful.",
        x=0.01, ha="left", color=INK_2, fontsize=10,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


@app.command()
def main(
    features: Annotated[
        list[str] | None, typer.Option(help="Only these inputs (default: every finalist input).")
    ] = None,
    plots: Annotated[bool, typer.Option(help="Draw the t-SNE figures.")] = True,
    sweep_results_path: Path = RESULTS_PATH,
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = VAE_MODELS_DIR,
    separability_path: Path = SEPARABILITY_PATH,
    summary_path: Path = SEPARABILITY_SUMMARY_PATH,
    figures_dir: Path = FIGURES_DIR,
):
    if not sweep_results_path.exists():
        raise typer.BadParameter(f"{sweep_results_path} not found: run sweep_vae.py first")
    sweep = pd.read_csv(sweep_results_path)
    finalists = pick_finalists(sweep)
    inputs = [f for f in INPUT_ORDER if f in set(finalists["features"])]
    if features:
        inputs = [f for f in inputs if f in features]
    device = pick_device()

    rows = []
    for f in inputs:
        X, labels = all_tumors(f, features_dir)
        X_all = np.concatenate([X[s] for s in SPLITS])
        cohort = labels["cohort"].to_numpy()
        X_all_t = torch.from_numpy(X_all).to(device)
        fin = finalists[finalists["features"] == f].set_index("arm")
        embeddings_42 = {}

        for arm in VAE_ARMS:
            for cfg in configs_for(sweep, fin.loc[arm, "runs"]):
                model, _ = vae_for(cfg, features_dir, models_dir, device)
                # use mu, not a sampled z, so the embedding is deterministic
                Z = encode_mu(model.to(device), X_all_t)
                aucs = cohort_auc(Z, cohort)
                rows.append({"embedding": vae_label(arm, f), "arm": arm, "features": f,
                             "latent": cfg.latent, "beta": cfg.beta, "seed": cfg.seed,
                             "auc_mean": aucs.mean(), "auc_std": aucs.std(),
                             **{f"fold{i + 1}": a for i, a in enumerate(aucs)}})  # fmt: skip
                # only seed 42 gets plotted; the AUC still averages all seeds
                if cfg.seed == RANDOM_SEED:
                    embeddings_42[vae_label(arm, f)] = Z

        for z in sorted(set(fin["latent"])):
            # PCA control with the same number of dims, fit on training tumors only
            pca = PCA(int(z), random_state=RANDOM_SEED).fit(X["train"])
            Z = pca.transform(X_all)
            aucs = cohort_auc(Z, cohort)
            rows.append({"embedding": pca_label(int(z), f), "arm": "C", "features": f,
                         "latent": int(z), "beta": np.nan, "seed": RANDOM_SEED,
                         "auc_mean": aucs.mean(), "auc_std": aucs.std(),
                         **{f"fold{i + 1}": a for i, a in enumerate(aucs)}})  # fmt: skip
            embeddings_42[pca_label(int(z), f)] = Z
        logger.info(f"{f}: cohort separability done")

        if plots:
            per = pd.DataFrame(rows)
            mean_auc = per[per["features"] == f].groupby("embedding")["auc_mean"].mean()
            tsne_rows = []
            for name, Z in embeddings_42.items():
                logger.info(f"t-SNE of {name}")
                tsne_rows.append((name, tsne(Z), mean_auc[name]))
            path = figures_dir / f"vae_tsne_{f}.png"
            plot_tsne(f, tsne_rows, labels, path)
            logger.info(f"saved {path.name}")

    results = pd.DataFrame(rows)
    summary = (
        results.groupby(["features", "arm", "embedding", "latent"], dropna=False)["auc_mean"]
        .agg(cohort_auc_mean="mean", cohort_auc_sd_over_seeds="std", n_seeds="size")
        .reset_index()
    )
    separability_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(separability_path, index=False)
    summary.to_csv(summary_path, index=False)
    logger.success(f"saved {separability_path.name} and {summary_path.name}")
    print("\nCohort separability (cross-validated ROC-AUC; 0.5 = no cohort signal):")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    app()
