"""Integrated Gradients, GSEA, and validation-first -> post-freeze error debugging.

    # Validation-first confirmatory debugging (default; never touches GSE81538 test):
    make gene_analysis_mtl_val
    uv run python breast_cancer_mlp/modeling/gene_analysis_mtl.py --mode val

    # Post-freeze held-out test analysis (run ONCE after validation model choice is frozen):
    make gene_analysis_mtl_test
    uv run python breast_cancer_mlp/modeling/gene_analysis_mtl.py --mode test --confirm-freeze

    # Exploratory 5-fold cross-fitted IG + GSEA on GSE96058 (reuses survival_analysis_mtl):
    make gene_analysis_mtl
    uv run python breast_cancer_mlp/modeling/gene_analysis_mtl.py --mode crossfit

Follows Beebe-Wang 2021 (MD-AD) and docs/interpretability_plan.md:
    - Cross-fit mode (--mode crossfit): 5-fold out-of-fold IG + MSigDB Hallmark/Reactome GSEA
      with gseapy (lazy-imported so IG and probe error analyses do not require gseapy).
    - Validation mode (--mode val):
      1. Resolves OrdinalOutput Grade-2 collapse vs softmax on GSE96058 validation (n = 655),
         logging per-class Grade predictions and CORAL bias separation (b0 - b1 vs 2*ln(2)).
      2. Runs confirmatory IG + training-only linear probes on validation for the frozen
         selection (default: all_softmax_do0.3_lr0.001) and compares against _sw normalization.
      3. Debugs FP, FN, and Grade confusion pairs using gene-level IG drivers, probe scores,
         and training-fit cohort PCA coordinates.
    - Test mode (--mode test --confirm-freeze):
      Runs once on held-out GSE81538 (n = 405), linking FP/FN/Grade errors and attributions
      to cohort PCA shift, raw consensus label cutoffs (er_consensus > 0, ki67_consensus > 20%),
      and _sw vs unnormalized inputs.

# AI-assisted code notice (per docs/proposal.md §11):
# The gseapy enrichment workflow and confirmatory validation/test error-analysis extension
# were drafted with Antigravity AI assistance. I had to look up gseapy because I was unaware
# of what that package was for; AI assistance on that portion was needed because the package
# was new to me and was required to adhere to the final assignment's deliverables. All split
# handling, PCA fitting, and linear probes were rewritten/verified to fit strictly on training
# data without test-set leakage.
"""

from pathlib import Path
from typing import Annotated

import joblib
from loguru import logger
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
import typer

from breast_cancer_mlp.config import (
    EXTERNAL_DATA_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
)
from breast_cancer_mlp.features import FEATURES_DIR, load_features, sample_normalize
from breast_cancer_mlp.features import TARGETS as ALL_TARGETS
from breast_cancer_mlp.modeling.held_out_test_mtl import model_for, setting_name
from breast_cancer_mlp.modeling.mtl import to_probabilities
from breast_cancer_mlp.modeling.probe_mtl import (
    extract_embeddings,
    fit_linear_probes,
    score_linear_probes,
)
from breast_cancer_mlp.modeling.survival_analysis_mtl import (
    CROSSFIT_DIR,
    N_FOLDS,
    THRESHOLD,
    crossfit,
    fold_dir,
    load_cohort,
    resolve_setting,
    with_input,
)
from breast_cancer_mlp.modeling.sweep_mtl import RESULTS_PATH
from breast_cancer_mlp.modeling.train_mtl import (
    MTL_MODELS_DIR,
    load_model,
    pick_device,
    predict_logits,
)
from breast_cancer_mlp.split import column_groups, load_split

GENE_SETS_DIR = EXTERNAL_DATA_DIR / "gene_sets"
# Enrichr library names: Hallmark is the primary collection, Reactome the secondary
COLLECTIONS = {"hallmark": "MSigDB_Hallmark_2020", "reactome": "Reactome_Pathways_2024"}
ATTRIBUTIONS_PATH = REPORTS_DIR / "mtl_gene_attributions.csv"
MARKERS_PATH = REPORTS_DIR / "mtl_marker_ranks.csv"
COMPLETENESS_PATH = REPORTS_DIR / "mtl_ig_completeness.csv"
GSEA_PATH = REPORTS_DIR / "mtl_gsea_results.csv"
HEATMAP_PATH = FIGURES_DIR / "mtl_gsea_hallmark.png"
TOP_GENES_PATH = FIGURES_DIR / "mtl_top_genes.png"
N_TOP_GENES = 15

DEFAULT_FROZEN_SETTING = "all_softmax_do0.3_lr0.001"
DEFAULT_SW_COMPARE_SETTING = "all_sw_softmax_do0.3_lr0.001"
GRADE_COLLAPSE_CHECK_CANDIDATES = [
    "wilcoxon1000_ordinal_do0.1_lr0.001",
    "wilcoxon1000_softmax_do0.1_lr0.0001",
    "all_sw_ordinal_do0.3_lr0.001",
    "all_sw_softmax_do0.3_lr0.001",
    "all_softmax_do0.3_lr0.001",
]
COHORT_PCA_FIGURE_PATH = FIGURES_DIR / "cohort_pca_shift.png"

TARGETS = ["er", "pgr", "her2", "ki67", "grade"]
MARKERS = {
    "er": ["ESR1", "GATA3", "FOXA1"],
    "pgr": ["PGR", "ESR1"],
    "her2": ["ERBB2", "GRB7", "STARD3", "PGAP3"],
    "ki67": ["MKI67", "TOP2A", "BIRC5"],
    "grade": ["MKI67", "TOP2A", "BIRC5"],
}
NES_CMAP = LinearSegmentedColormap.from_list("nes", ["#1c5cab", "#f0efec", "#c23a39"])
INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
HIGHER, LOWER = "#c23a39", "#1c5cab"
RANKING_TITLES = {
    "er": "ER (ER+ vs ER−)",
    "pgr": "PgR (PgR+ vs PgR−)",
    "her2": "HER2 (HER2+ vs HER2−)",
    "ki67": "Ki67 (high vs low)",
    "grade": "Grade (3 vs 1)",
    "hormone_discordant": "Hormone call, ER+PgR+ tumors\n(model-discordant vs concordant)",
}

app = typer.Typer()


def _require_gseapy():
    """Lazy-import gseapy only when GSEA is actually executed."""
    try:
        import gseapy

        return gseapy
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "gseapy is required for GSEA (--run-gsea / --mode crossfit). "
            "Run `make requirements` to install it into .venv."
        ) from exc


def as_tensor(a, device: torch.device) -> torch.Tensor:
    return torch.tensor(np.asarray(a), dtype=torch.float32, device=device)


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation returning NaN when fewer than 2 samples or zero variance."""
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    valid = ~(np.isnan(a_arr) | np.isnan(b_arr))
    if valid.sum() < 2 or np.std(a_arr[valid]) == 0 or np.std(b_arr[valid]) == 0:
        return float("nan")
    return float(np.corrcoef(a_arr[valid], b_arr[valid])[0, 1])


class GeneSpaceModel(nn.Module):
    """Fold input pipeline (scaler, optional PCA) as fixed linear layers + the trained MTL.

    Takes gene values (after per-tumor z-scoring for "_sw" inputs) and returns one score per
    target, so IG attributes to genes even when the network itself sees PCs.
    """

    def __init__(self, model: nn.Module, pipeline, device: torch.device):
        super().__init__()
        self.model = model
        steps = dict(pipeline.steps)
        scaler = steps["standardscaler"]
        self.mean, self.scale = as_tensor(scaler.mean_, device), as_tensor(scaler.scale_, device)
        pca = steps.get("pca")
        self.pca_mean = as_tensor(pca.mean_, device) if pca is not None else None
        self.components = as_tensor(pca.components_, device) if pca is not None else None

    def to_model_input(self, genes: torch.Tensor) -> torch.Tensor:
        """Transform raw/sample-normalized genes into the MultiTaskMLP input space."""
        x = (genes - self.mean) / self.scale
        if self.components is not None:
            x = (x - self.pca_mean) @ self.components.T
        return x

    def forward(self, genes: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.to_model_input(genes)
        logits, _ = self.model(x)
        scores = {t: logits[t][:, 0] for t in ["er", "pgr", "her2", "ki67"]}
        kind = self.model.tasks["grade"][0]
        # ordinal: both thresholds share one score; softmax: grade 3 vs grade 1
        scores["grade"] = (
            logits["grade"][:, 0]
            if kind == "ordinal"
            else logits["grade"][:, 2] - logits["grade"][:, 0]
        )
        return scores

    @torch.no_grad()
    def predict_scores(
        self, genes: torch.Tensor, batch_size: int = 256
    ) -> dict[str, torch.Tensor]:
        """Batched forward pass returning target scalar scores without gradients."""
        self.eval()
        chunks = [self(genes[i : i + batch_size]) for i in range(0, len(genes), batch_size)]
        return {t: torch.cat([c[t] for c in chunks]) for t in TARGETS}

    @torch.no_grad()
    def predict_probs(self, genes: torch.Tensor, batch_size: int = 256) -> dict[str, np.ndarray]:
        """Batched forward pass returning full class probabilities from gene inputs."""
        self.eval()
        model_in = self.to_model_input(genes)
        logits = predict_logits(self.model, model_in, batch_size=batch_size)
        return to_probabilities(logits, self.model.tasks)


def integrated_gradients(
    f: GeneSpaceModel,
    x: torch.Tensor,
    baseline: torch.Tensor,
    target: str,
    steps: int,
    batch: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """IG of one target score for each tumor in x (midpoint Riemann sum over `steps`).

    Returns (attributions with x's shape, completeness gap: sum(IG) - (f(x) - f(baseline))).
    """
    alphas = (torch.arange(steps, device=x.device, dtype=torch.float32) + 0.5) / steps
    out = []
    for chunk in x.split(batch):
        diff = chunk - baseline
        path = (
            (baseline + alphas[:, None, None] * diff).reshape(-1, x.shape[1]).requires_grad_(True)
        )
        (grad,) = torch.autograd.grad(f(path)[target].sum(), path)
        out.append(diff * grad.reshape(steps, len(chunk), -1).mean(0))
    ig = torch.cat(out)
    with torch.no_grad():
        gap = ig.sum(1) - (f(x)[target] - f(baseline[None])[target])
    return ig, gap


def attribute(
    configs, setting_dir: Path, steps: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(IG rankings, expression differences, completeness summary); genes x rankings."""
    X, labels, _ = load_cohort()
    oof = pd.read_csv(setting_dir / "oof_predictions.csv", index_col="sample").loc[labels.index]
    folds = pd.read_csv(setting_dir / "folds.csv", index_col="sample")["fold"].loc[labels.index]
    device = pick_device()
    hormone_pos = (labels["er"] == 1) & (labels["pgr"] == 1)
    model_hormone = (oof["er"] >= THRESHOLD) & (oof["pgr"] >= THRESHOLD)
    groups = {t: (labels[t] == 1, labels[t] == 0) for t in ["er", "pgr", "her2", "ki67"]}
    groups["grade"] = (labels["grade"] == 3, labels["grade"] == 1)
    groups["hormone_discordant"] = (hormone_pos & ~model_hormone, hormone_pos & model_hormone)
    score_of = {**{t: t for t in TARGETS}, "hormone_discordant": "hormone"}

    sums, counts, gaps = {}, {}, {t: [] for t in TARGETS}
    for k in range(N_FOLDS):
        fitted = joblib.load(fold_dir(setting_dir, k) / "input.joblib")
        ids = folds.index[folds == k]
        genes_raw = X.loc[ids]
        if fitted["sample_norm"]:
            genes_raw = sample_normalize(genes_raw)
        x = torch.tensor(genes_raw[fitted["genes"]].to_numpy(), dtype=torch.float32, device=device)
        for cfg in configs:
            model, _ = load_model(fold_dir(setting_dir, k) / f"seed{cfg.seed}", device)
            f = GeneSpaceModel(model, fitted["pipeline"], device).eval()
            baseline = f.mean
            logger.info(
                f"fold {k}, seed {cfg.seed}: IG over {len(ids)} tumors x {x.shape[1]} genes"
            )
            igs = {}
            for t in TARGETS:
                ig, gap = integrated_gradients(f, x, baseline, t, steps)
                gaps[t].append(gap.abs().cpu().numpy())
                igs[t] = pd.DataFrame(ig.cpu().numpy(), index=ids, columns=fitted["genes"])
            igs["hormone"] = igs["er"] + igs["pgr"]
            for ranking, score in score_of.items():
                for side, mask in zip("AB", groups[ranking]):
                    rows = igs[score].loc[mask.loc[ids].fillna(False).to_numpy(dtype=bool)]
                    key = (ranking, side)
                    sums[key] = sums.get(key, 0) + rows.sum().reindex(X.columns, fill_value=0.0)
                    counts[key] = counts.get(key, 0) + len(rows)

    rankings = pd.DataFrame(
        {
            r: sums[r, "A"] / max(counts[r, "A"], 1) - sums[r, "B"] / max(counts[r, "B"], 1)
            for r in score_of
        }
    )
    rankings = rankings.loc[(rankings != 0).any(axis=1)]

    fitted = joblib.load(fold_dir(setting_dir, 0) / "input.joblib")
    X_in = sample_normalize(X) if fitted["sample_norm"] else X
    direction = pd.DataFrame(
        {
            r: X_in[a.fillna(False).to_numpy(dtype=bool)].mean()
            - X_in[b.fillna(False).to_numpy(dtype=bool)].mean()
            for r, (a, b) in groups.items()
        }
    ).loc[rankings.index]
    completeness = pd.DataFrame(
        {s: {"median_abs_gap": np.median(np.concatenate(g))} for s, g in gaps.items()}
    ).T
    logger.info(
        "IG completeness |sum(IG) - (f(x) - f(baseline))|:\n" + completeness.round(4).to_string()
    )
    return rankings, direction, completeness


def gene_sets(collection: str) -> dict[str, list[str]]:
    """Enrichr gene-set library, downloaded once and cached as a GMT file."""
    path = GENE_SETS_DIR / f"{COLLECTIONS[collection]}.gmt"
    if not path.exists():
        gseapy = _require_gseapy()
        logger.info(f"downloading {COLLECTIONS[collection]} from Enrichr")
        sets = gseapy.get_library(name=COLLECTIONS[collection], organism="Human")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{name}\t\t" + "\t".join(g) + "\n" for name, g in sets.items()))
    return {
        parts[0]: [g for g in parts[2:] if g]
        for parts in (line.rstrip("\n").split("\t") for line in path.read_text().splitlines())
    }


def run_gsea(rankings: pd.DataFrame, permutations: int, threads: int) -> pd.DataFrame:
    """Preranked GSEA of every ranking against every collection."""
    gseapy = _require_gseapy()
    rows = []
    for collection in COLLECTIONS:
        sets = gene_sets(collection)
        for ranking in rankings:
            rnk = rankings[ranking].sort_values(ascending=False)
            res = gseapy.prerank(
                rnk=rnk,
                gene_sets=sets,
                permutation_num=permutations,
                min_size=15,
                max_size=500,
                seed=RANDOM_SEED,
                threads=threads,
                outdir=None,
                verbose=False,
            ).res2d
            rows.append(res.assign(ranking=ranking, collection=collection))
            logger.info(
                f"GSEA {ranking} x {collection}: {(res['FDR q-val'] < 0.05).sum()} sets FDR < 0.05"
            )
    out = pd.concat(rows, ignore_index=True)
    for c in ["ES", "NES", "NOM p-val", "FDR q-val"]:
        out[c] = pd.to_numeric(out[c])
    return out[["ranking", "collection", "Term", "NES", "NOM p-val", "FDR q-val", "Lead_genes"]]


def marker_ranks(rankings: pd.DataFrame) -> pd.DataFrame:
    """Rank (1 = top, out of all ranked genes) of each known marker in its target's ranking."""
    rows = []
    for t, genes in MARKERS.items():
        order = rankings[t].rank(ascending=False)
        for g in genes:
            rows.append({"ranking": t, "gene": g, "rank": order.get(g, np.nan), "of": len(order)})
    return pd.DataFrame(rows)


def plot_hallmark(gsea: pd.DataFrame, path: Path, fdr: float = 0.05) -> None:
    """NES heatmap: Hallmark sets with FDR < fdr in any ranking; dot = FDR < fdr in that cell."""
    plt.switch_backend("Agg")
    h = gsea[gsea["collection"] == "hallmark"]
    keep = h.loc[h["FDR q-val"] < fdr, "Term"].unique()
    if len(keep) == 0:
        logger.warning("no Hallmark set passes FDR; heatmap skipped")
        return
    nes = h.pivot_table(index="Term", columns="ranking", values="NES").loc[keep]
    sig = h.pivot_table(index="Term", columns="ranking", values="FDR q-val").loc[keep] < fdr
    cols = [c for c in TARGETS + ["hormone_discordant"] if c in nes.columns]
    nes, sig = nes[cols], sig[cols]
    order = nes.abs().max(axis=1).sort_values(ascending=False).index
    nes, sig = nes.loc[order], sig.loc[order]

    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 4, 0.32 * len(nes) + 1.8))
    fig.patch.set_facecolor(SURFACE)
    lim = np.nanmax(np.abs(nes.to_numpy()))
    im = ax.imshow(nes.to_numpy(), cmap=NES_CMAP, vmin=-lim, vmax=lim, aspect="auto")
    ys, xs = np.nonzero(sig.to_numpy())
    ax.scatter(xs, ys, s=10, color=INK, marker="o")
    ax.set_xticks(range(len(cols)), [c.replace("_", "\n") for c in cols], color=INK, fontsize=9)
    ax.set_yticks(
        range(len(nes)), [t.replace("HALLMARK_", "") for t in nes.index], color=INK, fontsize=8
    )
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(im, ax=ax, shrink=0.6)
    bar.set_label("NES", color=INK_MUTED)
    ax.set_title(
        f"Hallmark GSEA of IG gene rankings (dot = FDR < {fdr})\n"
        "5 targets: NES > 0 = set helps the model's correct calls\n"
        "hormone_discordant: NES < 0 = set lowered the hormone call in discordant tumors",
        color=INK,
        fontsize=10,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_top_genes(
    rankings: pd.DataFrame, direction: pd.DataFrame, path: Path, n: int = N_TOP_GENES
) -> None:
    """One panel per ranking: its n top genes by IG score."""
    plt.switch_backend("Agg")
    cols = [c for c in TARGETS + ["hormone_discordant"] if c in rankings.columns]
    ncols = 3
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 0.26 * n * nrows + 2.2))
    fig.patch.set_facecolor(SURFACE)
    for ax, col in zip(axes.flat, cols):
        sign = -1 if col == "hormone_discordant" else 1
        top = (sign * rankings[col]).nlargest(n)[::-1]
        colors = [HIGHER if direction.loc[g, col] > 0 else LOWER for g in top.index]
        ax.set_facecolor(SURFACE)
        ax.barh(range(len(top)), top.to_numpy(), color=colors, height=0.72)
        ax.set_yticks(range(len(top)), top.index, fontsize=8, color=INK)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", colors=INK_MUTED, labelsize=8)
        ax.tick_params(axis="y", length=0)
        ax.set_title(RANKING_TITLES.get(col, col), color=INK, fontsize=10)
        ax.set_xlabel(
            "lowered hormone call by (−IG score)" if sign < 0 else "IG score",
            color=INK_MUTED,
            fontsize=8,
        )
    for ax in list(axes.flat)[len(cols) :]:
        ax.set_visible(False)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=HIGHER),
        plt.Rectangle((0, 0), 1, 1, color=LOWER),
    ]
    fig.legend(
        handles,
        [
            "expression higher in the first-named group",
            "expression lower in the first-named group",
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=INK_MUTED,
    )
    fig.suptitle(f"Top {n} genes per ranking (Integrated Gradients)", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Confirmatory validation-first error debugging -> post-freeze test analysis
# ---------------------------------------------------------------------------------------


def check_grade_collapse_on_val(
    sweep_results_path: Path,
    features_dir: Path,
    models_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    """Resolve OrdinalOutput Grade-2 collapse vs softmax strictly on GSE96058 validation."""
    sweep = pd.read_csv(sweep_results_path)
    rows = []
    cached_val: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
    for cand in GRADE_COLLAPSE_CHECK_CANDIDATES:
        sub = sweep[sweep["run_name"].map(setting_name) == cand]
        if sub.empty:
            continue
        configs = resolve_setting(sweep_results_path, cand)
        for cfg in configs:
            if cfg.features not in cached_val:
                cached_val[cfg.features] = load_features(cfg.features, features_dir)["val"]
            X_val, y_val = cached_val[cfg.features]
            model, tasks, _ = model_for(cfg, features_dir, models_dir, device)
            X_t = torch.from_numpy(X_val).to(device)
            probs = to_probabilities(predict_logits(model, X_t), tasks)["grade"]
            known = y_val["grade"].notna().to_numpy()
            y_true = y_val.loc[known, "grade"].astype(int).to_numpy() - 1
            p_obs = probs[known]
            y_pred = p_obs.argmax(axis=1)
            counts = np.bincount(y_pred, minlength=3)

            bias_gap = np.nan
            if tasks["grade"][0] == "ordinal":
                bias = model.heads["grade"][-1].bias.detach().cpu().numpy()
                bias_gap = float(bias[0] - bias[1])

            rows.append(
                {
                    "setting": cand,
                    "features": cfg.features,
                    "grade_head": cfg.grade_head,
                    "seed": cfg.seed,
                    "val_grade_auc": float(
                        roc_auc_score(y_true, p_obs, multi_class="ovr", average="macro")
                    ),
                    "val_grade_bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
                    "val_grade_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
                    "pred_grade1": int(counts[0]),
                    "pred_grade2": int(counts[1]),
                    "pred_grade3": int(counts[2]),
                    "coral_bias_gap_b0_minus_b1": bias_gap,
                }
            )
    return pd.DataFrame(rows)


def compute_cohort_pca(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    genes: list[str],
    fig_path: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Fit StandardScaler + 2-PC PCA strictly on GSE96058 training tumors and project all splits."""
    scaler = StandardScaler().fit(train_df[genes])
    pca = PCA(n_components=2, random_state=RANDOM_SEED).fit(scaler.transform(train_df[genes]))
    out = {}
    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        coords = pca.transform(scaler.transform(df[genes]))
        out[name] = pd.DataFrame(
            {
                "pc1": coords[:, 0],
                "pc2": coords[:, 1],
                "pc_dist": np.hypot(coords[:, 0], coords[:, 1]),
            },
            index=df.index,
        )

    if fig_path is not None:
        plt.switch_backend("Agg")
        fig, ax = plt.subplots(figsize=(6.8, 5.4))
        fig.patch.set_facecolor(SURFACE)
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)

        gse96058 = pd.concat([out["train"], out["val"]])
        ax.scatter(
            gse96058["pc1"],
            gse96058["pc2"],
            s=8,
            alpha=0.45,
            color="#eb6834",
            label=f"GSE96058 train+val (n={len(gse96058)})",
        )
        ax.scatter(
            out["test"]["pc1"],
            out["test"]["pc2"],
            s=12,
            alpha=0.65,
            color="#2a78d6",
            label=f"GSE81538 held-out test (n={len(out['test'])})",
        )
        evr = pca.explained_variance_ratio_
        ax.set_xlabel(f"PC1 ({evr[0]:.1%} train variance)", color=INK_MUTED, fontsize=9.5)
        ax.set_ylabel(f"PC2 ({evr[1]:.1%} train variance)", color=INK_MUTED, fontsize=9.5)
        ax.set_title(
            "Cohort expression alignment in training-fit gene PCA space\n"
            "(StandardScaler + PCA fit strictly on GSE96058 train, n = 2,618)",
            color=INK,
            fontsize=11,
            loc="left",
        )
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        fig.tight_layout()
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_path, dpi=150, facecolor=SURFACE)
        plt.close(fig)

    return out


def analyze_single_setting(
    configs,
    split_name: str,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    all_genes: list[str],
    pca_coords: pd.DataFrame,
    steps: int,
    features_dir: Path,
    models_dir: Path,
    feature_models_dir: Path,
    device: torch.device,
) -> dict:
    """Run ensembled IG + training-only linear probes + error debugging for one setting."""
    inp = configs[0].features
    data = load_features(inp, features_dir)
    X_train_in, y_train = data["train"]
    X_eval_in, y_eval = data[split_name]

    fitted = joblib.load(feature_models_dir / f"{inp}.joblib")
    model_genes = fitted["genes"]
    raw_eval = (
        sample_normalize(eval_df[all_genes])[model_genes]
        if inp.endswith("_sw")
        else eval_df[model_genes]
    )
    x_eval_gene = torch.tensor(raw_eval.to_numpy(), dtype=torch.float32, device=device)

    mtl_probs_seeds = {t: [] for t in TARGETS}
    probe_probs_seeds = {t: [] for t in ALL_TARGETS}
    ig_seeds = {t: np.zeros((len(eval_df), len(model_genes)), dtype=np.float32) for t in TARGETS}
    gaps = {t: [] for t in TARGETS}

    for cfg in configs:
        model, _, _ = model_for(cfg, features_dir, models_dir, device)
        z_train, _ = extract_embeddings(model, X_train_in, device)
        z_eval, eval_mtl_probs = extract_embeddings(model, X_eval_in, device)
        probes, _ = fit_linear_probes(z_train, y_train, targets=ALL_TARGETS, seed=RANDOM_SEED)
        _, eval_probe_probs = score_linear_probes(probes, z_eval, y_eval)

        for t in TARGETS:
            mtl_probs_seeds[t].append(eval_mtl_probs[t])
        for t in ALL_TARGETS:
            probe_probs_seeds[t].append(eval_probe_probs[t])

        f = GeneSpaceModel(model, fitted["pipeline"], device).eval()
        baseline = f.mean
        logger.info(
            f"[{split_name}] {cfg.name()}: IG on {len(eval_df)} tumors x {len(model_genes)} genes"
        )
        for t in TARGETS:
            ig_t, gap = integrated_gradients(f, x_eval_gene, baseline, t, steps)
            ig_seeds[t] += ig_t.cpu().numpy() / len(configs)
            gaps[t].append(gap.abs().cpu().numpy())

    mtl_probs = {t: np.mean(mtl_probs_seeds[t], axis=0) for t in TARGETS}
    probe_probs = {t: np.mean(probe_probs_seeds[t], axis=0) for t in ALL_TARGETS}

    # Overall signed Beebe-Wang rankings & expression differences on the target split
    groups = {t: (y_eval[t] == 1, y_eval[t] == 0) for t in ["er", "pgr", "her2", "ki67"]}
    groups["grade"] = (y_eval["grade"] == 3, y_eval["grade"] == 1)

    rankings_dict, dir_dict = {}, {}
    for t in TARGETS:
        a = groups[t][0].fillna(False).to_numpy(dtype=bool)
        b = groups[t][1].fillna(False).to_numpy(dtype=bool)
        rankings_dict[t] = pd.Series(
            ig_seeds[t][a].mean(axis=0) - ig_seeds[t][b].mean(axis=0), index=model_genes
        )
        dir_dict[t] = raw_eval.loc[a].mean() - raw_eval.loc[b].mean()

    rankings = pd.DataFrame(rankings_dict)
    direction = pd.DataFrame(dir_dict)
    completeness = pd.DataFrame(
        {t: {"median_abs_gap": float(np.median(np.concatenate(gaps[t])))} for t in TARGETS}
    ).T
    markers = marker_ranks(rankings)

    # Error breakdown: TP/TN/FP/FN and Grade confusion pairs
    summary_rows, driver_rows, case_rows = [], [], []
    eval_ids = eval_df.index

    for t in TARGETS:
        known = y_eval[t].notna().to_numpy()
        obs_ids = eval_ids[known]
        ig_df = pd.DataFrame(ig_seeds[t], index=eval_ids, columns=model_genes)
        pc_sub = pca_coords.loc[obs_ids]

        if t == "grade":
            y_true = y_eval.loc[known, "grade"].astype(int).to_numpy()
            p_mtl = mtl_probs["grade"][known]
            p_prb = probe_probs["grade"][known]
            y_pred = p_mtl.argmax(axis=1) + 1
            prb_pred = p_prb.argmax(axis=1) + 1
            residual = 1.0 - p_mtl[np.arange(len(y_true)), y_true - 1]
            labels_cat = np.array([f"true{yt}_pred{yp}" for yt, yp in zip(y_true, y_pred)])

            for yt in (1, 2, 3):
                for yp in (1, 2, 3):
                    cat = f"true{yt}_pred{yp}"
                    mask = labels_cat == cat
                    if not mask.any():
                        continue
                    summary_rows.append(
                        {
                            "split": split_name,
                            "input": inp,
                            "target": t,
                            "category": cat,
                            "is_error": yt != yp,
                            "count": int(mask.sum()),
                            "mean_mtl_prob": float(p_mtl[mask, yp - 1].mean()),
                            "mean_probe_prob": float(p_prb[mask, yp - 1].mean()),
                            "probe_agrees_with_true_rate": float((prb_pred[mask] == yt).mean()),
                            "mean_pc1": float(pc_sub.iloc[mask]["pc1"].mean()),
                            "mean_pc2": float(pc_sub.iloc[mask]["pc2"].mean()),
                            "mean_pc_dist": float(pc_sub.iloc[mask]["pc_dist"].mean()),
                            "residual_pc_dist_corr": safe_corr(residual, pc_sub["pc_dist"]),
                        }
                    )
                    if yt != yp:
                        corr_mask = labels_cat == f"true{yt}_pred{yt}"
                        if corr_mask.any():
                            diff_ig = (
                                ig_df.loc[obs_ids[mask]].mean()
                                - ig_df.loc[obs_ids[corr_mask]].mean()
                            )
                            for direction_tag, s in (
                                ("pos_driver", diff_ig.nlargest(5)),
                                ("neg_driver", diff_ig.nsmallest(5)),
                            ):
                                for rank_idx, (gname, val) in enumerate(s.items(), 1):
                                    driver_rows.append(
                                        {
                                            "split": split_name,
                                            "input": inp,
                                            "target": t,
                                            "comparison": f"{cat}_vs_true{yt}_pred{yt}",
                                            "driver_side": direction_tag,
                                            "rank": rank_idx,
                                            "gene": gname,
                                            "ig_diff": float(val),
                                        }
                                    )

            for idx_pos, sample_id in enumerate(obs_ids):
                if y_true[idx_pos] == y_pred[idx_pos]:
                    continue
                row_ig = ig_df.loc[sample_id]
                case_rows.append(
                    {
                        "split": split_name,
                        "input": inp,
                        "sample": sample_id,
                        "target": t,
                        "true_label": int(y_true[idx_pos]),
                        "pred_label": int(y_pred[idx_pos]),
                        "error_type": labels_cat[idx_pos],
                        "mtl_prob_pos_or_pred": float(p_mtl[idx_pos, y_pred[idx_pos] - 1]),
                        "probe_prob_pos_or_pred": float(p_prb[idx_pos, y_pred[idx_pos] - 1]),
                        "probe_pred": int(prb_pred[idx_pos]),
                        "pc1": float(pc_sub.loc[sample_id, "pc1"]),
                        "pc2": float(pc_sub.loc[sample_id, "pc2"]),
                        "pc_dist": float(pc_sub.loc[sample_id, "pc_dist"]),
                        "top_pos_ig_genes": ";".join(row_ig.nlargest(5).index),
                        "top_neg_ig_genes": ";".join(row_ig.nsmallest(5).index),
                        "pam50": eval_df.loc[sample_id, "pam50"],
                        "raw_consensus": eval_df.loc[sample_id, "nhg_consensus"]
                        if "nhg_consensus" in eval_df.columns
                        else np.nan,
                    }
                )
        else:
            y_true = y_eval.loc[known, t].astype(int).to_numpy()
            p_mtl = mtl_probs[t][known]
            p_prb = probe_probs[t][known]
            y_pred = (p_mtl >= THRESHOLD).astype(int)
            prb_pred = (p_prb >= THRESHOLD).astype(int)
            residual = np.abs(p_mtl - y_true)
            cat_map = {
                "TP": (y_true == 1) & (y_pred == 1),
                "TN": (y_true == 0) & (y_pred == 0),
                "FP": (y_true == 0) & (y_pred == 1),
                "FN": (y_true == 1) & (y_pred == 0),
            }
            for cat, mask in cat_map.items():
                if not mask.any():
                    continue
                summary_rows.append(
                    {
                        "split": split_name,
                        "input": inp,
                        "target": t,
                        "category": cat,
                        "is_error": cat in ("FP", "FN"),
                        "count": int(mask.sum()),
                        "mean_mtl_prob": float(p_mtl[mask].mean()),
                        "mean_probe_prob": float(p_prb[mask].mean()),
                        "probe_agrees_with_true_rate": float(
                            (prb_pred[mask] == y_true[mask]).mean()
                        ),
                        "mean_pc1": float(pc_sub.iloc[mask]["pc1"].mean()),
                        "mean_pc2": float(pc_sub.iloc[mask]["pc2"].mean()),
                        "mean_pc_dist": float(pc_sub.iloc[mask]["pc_dist"].mean()),
                        "residual_pc_dist_corr": safe_corr(residual, pc_sub["pc_dist"]),
                    }
                )
            for err_cat, base_cat in (("FP", "TN"), ("FN", "TP")):
                em, bm = cat_map[err_cat], cat_map[base_cat]
                if em.any() and bm.any():
                    diff_ig = ig_df.loc[obs_ids[em]].mean() - ig_df.loc[obs_ids[bm]].mean()
                    for direction_tag, s in (
                        ("pos_driver", diff_ig.nlargest(5)),
                        ("neg_driver", diff_ig.nsmallest(5)),
                    ):
                        for rank_idx, (gname, val) in enumerate(s.items(), 1):
                            driver_rows.append(
                                {
                                    "split": split_name,
                                    "input": inp,
                                    "target": t,
                                    "comparison": f"{err_cat}_vs_{base_cat}",
                                    "driver_side": direction_tag,
                                    "rank": rank_idx,
                                    "gene": gname,
                                    "ig_diff": float(val),
                                }
                            )

            raw_col = f"{t}_consensus"
            for idx_pos, sample_id in enumerate(obs_ids):
                if y_true[idx_pos] == y_pred[idx_pos]:
                    continue
                err_type = "FP" if y_pred[idx_pos] == 1 else "FN"
                row_ig = ig_df.loc[sample_id]
                case_rows.append(
                    {
                        "split": split_name,
                        "input": inp,
                        "sample": sample_id,
                        "target": t,
                        "true_label": int(y_true[idx_pos]),
                        "pred_label": int(y_pred[idx_pos]),
                        "error_type": err_type,
                        "mtl_prob_pos_or_pred": float(p_mtl[idx_pos]),
                        "probe_prob_pos_or_pred": float(p_prb[idx_pos]),
                        "probe_pred": int(prb_pred[idx_pos]),
                        "pc1": float(pc_sub.loc[sample_id, "pc1"]),
                        "pc2": float(pc_sub.loc[sample_id, "pc2"]),
                        "pc_dist": float(pc_sub.loc[sample_id, "pc_dist"]),
                        "top_pos_ig_genes": ";".join(row_ig.nlargest(5).index),
                        "top_neg_ig_genes": ";".join(row_ig.nsmallest(5).index),
                        "pam50": eval_df.loc[sample_id, "pam50"],
                        "raw_consensus": eval_df.loc[sample_id, raw_col]
                        if raw_col in eval_df.columns
                        else np.nan,
                    }
                )

    return {
        "input": inp,
        "rankings": rankings,
        "direction": direction,
        "completeness": completeness,
        "markers": markers,
        "mtl_probs": mtl_probs,
        "probe_probs": probe_probs,
        "error_summary": pd.DataFrame(summary_rows),
        "error_drivers": pd.DataFrame(driver_rows),
        "error_cases": pd.DataFrame(case_rows),
    }


def analyze_test_cutoffs(
    eval_df: pd.DataFrame, mtl_probs: dict, probe_probs: dict, inp: str
) -> pd.DataFrame:
    """Link GSE81538 test predictions and errors to consensus IHC / Ki67% / Grade cutoffs."""
    rows = []
    # ER and PgR IHC consensus scores (0 vs 1/2/3 where score > 0 = positive)
    for t, col in (("er", "er_consensus"), ("pgr", "pgr_consensus")):
        y_true = (eval_df[col] > 0).astype(int).to_numpy()
        p_m, p_p = mtl_probs[t], probe_probs[t]
        y_pred = (p_m >= THRESHOLD).astype(int)
        for score in sorted(eval_df[col].dropna().unique()):
            mask = (eval_df[col] == score).to_numpy()
            rows.append(
                {
                    "input": inp,
                    "target": t,
                    "cutoff_rule": f"{col} > 0",
                    "bin": f"score={int(score)}",
                    "n": int(mask.sum()),
                    "true_positive_rate": float(y_true[mask].mean()),
                    "error_rate": float((y_pred[mask] != y_true[mask]).mean()),
                    "mean_mtl_prob": float(p_m[mask].mean()),
                    "mean_probe_prob": float(p_p[mask].mean()),
                }
            )

    # Ki67 % consensus around Brueffer 2018 > 20% cutoff
    ki_vals = eval_df["ki67_consensus"].astype(float).to_numpy()
    ki_valid = ~np.isnan(ki_vals)
    y_ki = (ki_vals > 20).astype(int)
    p_m, p_p = mtl_probs["ki67"], probe_probs["ki67"]
    y_pred = (p_m >= THRESHOLD).astype(int)
    ki_bins = [
        ("<=10%", ki_valid & (ki_vals <= 10)),
        ("11-20% (low, near cutoff)", ki_valid & (ki_vals > 10) & (ki_vals <= 20)),
        ("21-30% (high, near cutoff)", ki_valid & (ki_vals > 20) & (ki_vals <= 30)),
        (">30%", ki_valid & (ki_vals > 30)),
    ]
    for label, mask in ki_bins:
        if not mask.any():
            continue
        rows.append(
            {
                "input": inp,
                "target": "ki67",
                "cutoff_rule": "ki67_consensus > 20",
                "bin": label,
                "n": int(mask.sum()),
                "true_positive_rate": float(y_ki[mask].mean()),
                "error_rate": float((y_pred[mask] != y_ki[mask]).mean()),
                "mean_mtl_prob": float(p_m[mask].mean()),
                "mean_probe_prob": float(p_p[mask].mean()),
            }
        )

    # Grade consensus 1, 2, 3
    y_gr = eval_df["nhg_consensus"].astype(int).to_numpy()
    p_gr_m, p_gr_p = mtl_probs["grade"], probe_probs["grade"]
    y_gr_pred = p_gr_m.argmax(axis=1) + 1
    for g in (1, 2, 3):
        mask = y_gr == g
        rows.append(
            {
                "input": inp,
                "target": "grade",
                "cutoff_rule": "nhg_consensus in {1,2,3}",
                "bin": f"grade={g}",
                "n": int(mask.sum()),
                "true_positive_rate": np.nan,
                "error_rate": float((y_gr_pred[mask] != y_gr[mask]).mean()),
                "mean_mtl_prob": float(p_gr_m[mask, g - 1].mean()),
                "mean_probe_prob": float(p_gr_p[mask, g - 1].mean()),
            }
        )
    return pd.DataFrame(rows)


def compare_sw_attributions(primary: dict, sw_res: dict, split_name: str) -> pd.DataFrame:
    """Compare unnormalized vs _sw attributions, marker ranks, and error rates."""
    rows = []
    for t in TARGETS:
        r_base = primary["rankings"][t]
        r_sw = sw_res["rankings"][t]
        common = r_base.index.intersection(r_sw.index)
        rho = float(spearmanr(r_base.loc[common], r_sw.loc[common]).statistic)

        e_base = primary["error_summary"]
        e_sw = sw_res["error_summary"]
        err_cnt_base = int(e_base[(e_base["target"] == t) & e_base["is_error"]]["count"].sum())
        err_cnt_sw = int(e_sw[(e_sw["target"] == t) & e_sw["is_error"]]["count"].sum())
        tot_cnt = int(e_base[e_base["target"] == t]["count"].sum())

        m_base = primary["markers"][primary["markers"]["ranking"] == t]
        m_sw = sw_res["markers"][sw_res["markers"]["ranking"] == t]
        top_marker = MARKERS[t][0]
        rank_base = float(m_base.loc[m_base["gene"] == top_marker, "rank"].iloc[0])
        rank_sw = float(m_sw.loc[m_sw["gene"] == top_marker, "rank"].iloc[0])

        rows.append(
            {
                "split": split_name,
                "target": t,
                "base_input": primary["input"],
                "sw_input": sw_res["input"],
                "ig_spearman_base_vs_sw": rho,
                "lead_marker": top_marker,
                "lead_marker_rank_base": rank_base,
                "lead_marker_rank_sw": rank_sw,
                "n_eval": tot_cnt,
                "errors_base": err_cnt_base,
                "errors_sw": err_cnt_sw,
                "error_rate_base": float(err_cnt_base / max(tot_cnt, 1)),
                "error_rate_sw": float(err_cnt_sw / max(tot_cnt, 1)),
            }
        )
    return pd.DataFrame(rows)


def plot_error_analysis(
    res: dict,
    pca_coords: pd.DataFrame,
    split_name: str,
    cutoff_df: pd.DataFrame | None,
    path: Path,
) -> None:
    """Plot error diagnostics: probe vs MTL error probs (left), PCA errors (mid), drivers/cutoffs (right)."""
    plt.switch_backend("Agg")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    fig.patch.set_facecolor(SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)

    # Panel 1: Error rate per target + linear probe agreement on MTL errors
    ax = axes[0]
    es = res["error_summary"]
    err_rates, probe_agree = [], []
    for t in TARGETS:
        sub = es[es["target"] == t]
        tot = sub["count"].sum()
        errs = sub[sub["is_error"]]
        ecnt = errs["count"].sum()
        err_rates.append(ecnt / max(tot, 1))
        if ecnt > 0:
            agree = (errs["count"] * errs["probe_agrees_with_true_rate"]).sum() / ecnt
        else:
            agree = 0.0
        probe_agree.append(agree)
    x = np.arange(len(TARGETS))
    w = 0.36
    ax.bar(x - w / 2, err_rates, w, color="#eb6834", label="MTL error rate")
    ax.bar(
        x + w / 2,
        probe_agree,
        w,
        color="#2a78d6",
        label="Linear probe right on MTL errors",
    )
    ax.set_xticks(x, ["ER", "PgR", "HER2", "Ki67", "Grade"])
    ax.set_ylabel("Rate", color=INK_MUTED, fontsize=9)
    ax.set_title(
        f"Error rate & trunk probe recovery ({split_name})", color=INK, fontsize=10.5, loc="left"
    )
    ax.legend(frameon=False, fontsize=8)

    # Panel 2: Cohort PCA coordinates with any-target MTL errors highlighted
    ax = axes[1]
    cases = res["error_cases"]
    err_samples = set(cases["sample"].unique()) if not cases.empty else set()
    is_err = pca_coords.index.isin(err_samples)
    ax.scatter(
        pca_coords.loc[~is_err, "pc1"],
        pca_coords.loc[~is_err, "pc2"],
        s=12,
        alpha=0.5,
        color="#9a9892",
        label=f"All-correct ({(~is_err).sum()})",
    )
    ax.scatter(
        pca_coords.loc[is_err, "pc1"],
        pca_coords.loc[is_err, "pc2"],
        s=20,
        alpha=0.8,
        color="#c23a39",
        label=f"≥1 target error ({is_err.sum()})",
    )
    ax.set_xlabel("PC1 (train-fit gene PCA)", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("PC2 (train-fit gene PCA)", color=INK_MUTED, fontsize=9)
    ax.set_title(
        f"Errors in cohort PCA space ({split_name})", color=INK, fontsize=10.5, loc="left"
    )
    ax.legend(frameon=False, fontsize=8)

    # Panel 3: Cutoff error rates on GSE81538 test OR Grade confusion breakdown on val
    ax = axes[2]
    if cutoff_df is not None and not cutoff_df.empty:
        ki = cutoff_df[cutoff_df["target"] == "ki67"]
        ax.bar(range(len(ki)), ki["error_rate"], color="#1baf7a", width=0.55)
        ax.set_xticks(range(len(ki)), ki["bin"], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Error rate", color=INK_MUTED, fontsize=9)
        ax.set_title(
            "GSE81538 Ki67 error rate near >20% cutoff", color=INK, fontsize=10.5, loc="left"
        )
    else:
        gr = es[es["target"] == "grade"].sort_values("count", ascending=False).head(7)
        colors = ["#eb6834" if e else "#2a78d6" for e in gr["is_error"]]
        ax.barh(range(len(gr)), gr["count"], color=colors)
        ax.set_yticks(range(len(gr)), gr["category"], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Tumors", color=INK_MUTED, fontsize=9)
        ax.set_title("Validation Grade confusion pairs", color=INK, fontsize=10.5, loc="left")

    fig.suptitle(
        f"Confirmatory error analysis ({res['input']}, split={split_name}, n={len(pca_coords)})",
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
    mode: Annotated[
        str,
        typer.Option(
            help="Analysis mode: 'val' (default), 'test' (requires --confirm-freeze), or 'crossfit'."
        ),
    ] = "val",
    confirm_freeze: Annotated[
        bool,
        typer.Option(help="Required safety flag for --mode test after validation model freeze."),
    ] = False,
    setting: Annotated[
        str | None,
        typer.Option(
            help="Sweep setting (defaults to all_softmax_do0.3_lr0.001 for val/test, top validation setting for crossfit)."
        ),
    ] = None,
    compare_sw_setting: Annotated[
        str,
        typer.Option(help="Optional _sw setting compared in val/test mode (empty to skip)."),
    ] = DEFAULT_SW_COMPARE_SETTING,
    steps: Annotated[int, typer.Option(help="IG integration steps.")] = 50,
    run_gsea_flag: Annotated[
        bool,
        typer.Option(
            "--run-gsea/--skip-gsea",
            help="Run preranked GSEA (crossfit defaults to on; val/test defaults to skip unless enabled).",
        ),
    ] = False,
    permutations: Annotated[int, typer.Option(help="GSEA permutations.")] = 1000,
    threads: Annotated[int, typer.Option(help="GSEA threads.")] = 4,
    sweep_results_path: Path = RESULTS_PATH,
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MTL_MODELS_DIR,
    feature_models_dir: Path = MODELS_DIR / "features",
    crossfit_dir: Path = CROSSFIT_DIR,
):
    """Run confirmatory validation/test IG + probe error analysis, or cross-fitted IG + GSEA."""
    if mode not in ("val", "test", "crossfit"):
        raise typer.BadParameter("--mode must be 'val', 'test', or 'crossfit'")

    if mode == "crossfit":
        configs = resolve_setting(sweep_results_path, setting)
        setting_dir = crossfit_dir / setting_name(configs[0].name())
        if not (setting_dir / "oof_predictions.csv").exists():
            logger.info("no cross-fitted models yet: running the cross-fitting first")
            crossfit(configs, setting_dir)

        tag = configs[0].features
        rankings, direction, completeness = attribute(configs, setting_dir, steps)
        markers = marker_ranks(rankings)
        gsea = run_gsea(rankings, permutations, threads)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        rankings.join(direction.add_suffix("_expr_diff")).to_csv(
            with_input(ATTRIBUTIONS_PATH, tag), index_label="gene"
        )
        markers.to_csv(with_input(MARKERS_PATH, tag), index=False)
        completeness.to_csv(with_input(COMPLETENESS_PATH, tag), index_label="target")
        gsea.to_csv(with_input(GSEA_PATH, tag), index=False)
        plot_hallmark(gsea, with_input(HEATMAP_PATH, tag))
        plot_top_genes(rankings, direction, with_input(TOP_GENES_PATH, tag))
        logger.success(f"saved gene attributions, marker ranks and GSEA results to {REPORTS_DIR}")
        return

    if mode == "test" and not confirm_freeze:
        raise typer.BadParameter(
            "Held-out GSE81538 test analysis is gated: run `--mode val` first to debug errors "
            "and resolve model selection, then pass `--mode test --confirm-freeze`."
        )

    device = pick_device()
    frozen_setting = setting or DEFAULT_FROZEN_SETTING
    configs = resolve_setting(sweep_results_path, frozen_setting)
    tag = configs[0].features

    train_df, val_df, test_df = load_split()
    _, _, all_genes = column_groups(train_df)
    pca_all = compute_cohort_pca(
        train_df, val_df, test_df, all_genes, fig_path=COHORT_PCA_FIGURE_PATH
    )

    if mode == "val":
        collapse_df = check_grade_collapse_on_val(
            sweep_results_path, features_dir, models_dir, device
        )
        collapse_path = REPORTS_DIR / "mtl_grade_collapse_val_check.csv"
        collapse_path.parent.mkdir(parents=True, exist_ok=True)
        collapse_df.to_csv(collapse_path, index=False)
        logger.info(f"Saved validation Grade-2 collapse check to {collapse_path}")
        print("\nValidation Grade-2 collapse check (mean across seeds):")
        print(
            collapse_df.groupby(["setting", "grade_head"])[
                [
                    "val_grade_auc",
                    "val_grade_macro_f1",
                    "pred_grade1",
                    "pred_grade2",
                    "pred_grade3",
                    "coral_bias_gap_b0_minus_b1",
                ]
            ]
            .mean()
            .round(3)
            .to_string()
        )

    eval_df = val_df if mode == "val" else test_df
    res = analyze_single_setting(
        configs,
        mode,
        train_df,
        eval_df,
        all_genes,
        pca_all[mode],
        steps,
        features_dir,
        models_dir,
        feature_models_dir,
        device,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"{mode}_{tag}"
    res["rankings"].join(res["direction"].add_suffix("_expr_diff")).to_csv(
        REPORTS_DIR / f"mtl_confirmatory_gene_attributions_{suffix}.csv", index_label="gene"
    )
    res["markers"].to_csv(REPORTS_DIR / f"mtl_confirmatory_marker_ranks_{suffix}.csv", index=False)
    res["completeness"].to_csv(
        REPORTS_DIR / f"mtl_confirmatory_ig_completeness_{suffix}.csv", index_label="target"
    )
    res["error_summary"].to_csv(REPORTS_DIR / f"mtl_error_summary_{suffix}.csv", index=False)
    res["error_drivers"].to_csv(REPORTS_DIR / f"mtl_error_drivers_{suffix}.csv", index=False)
    res["error_cases"].to_csv(REPORTS_DIR / f"mtl_error_cases_{suffix}.csv", index=False)

    cutoff_df = None
    if mode == "test":
        cutoff_df = analyze_test_cutoffs(eval_df, res["mtl_probs"], res["probe_probs"], tag)
        cutoff_df.to_csv(REPORTS_DIR / f"mtl_cutoff_error_analysis_{suffix}.csv", index=False)

    if compare_sw_setting:
        sw_configs = resolve_setting(sweep_results_path, compare_sw_setting)
        sw_res = analyze_single_setting(
            sw_configs,
            mode,
            train_df,
            eval_df,
            all_genes,
            pca_all[mode],
            steps,
            features_dir,
            models_dir,
            feature_models_dir,
            device,
        )
        sw_cmp = compare_sw_attributions(res, sw_res, mode)
        sw_cmp.to_csv(REPORTS_DIR / f"mtl_sw_comparison_{mode}.csv", index=False)
        print(f"\nUnnormalized vs _sw comparison ({mode}):")
        print(sw_cmp.round(4).to_string(index=False))

    if run_gsea_flag:
        gsea_df = run_gsea(res["rankings"], permutations, threads)
        gsea_df.to_csv(REPORTS_DIR / f"mtl_confirmatory_gsea_{suffix}.csv", index=False)

    plot_error_analysis(
        res,
        pca_all[mode],
        mode,
        cutoff_df,
        FIGURES_DIR / f"mtl_error_analysis_{suffix}.png",
    )
    logger.success(f"Saved confirmatory {mode} interpretability & error outputs to {REPORTS_DIR}")
    print(f"\nCanonical marker ranks ({mode}, {tag}):")
    print(res["markers"].to_string(index=False))
    print(f"\nError summary ({mode}, {tag}):")
    print(res["error_summary"][res["error_summary"]["is_error"]].round(4).to_string(index=False))


if __name__ == "__main__":
    app()
