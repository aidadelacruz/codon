"""Which genes drive each biomarker prediction: Integrated Gradients, then GSEA.

    make gene_analysis_mtl                  # after survival_analysis_mtl.py (reuses its models)
    uv run python breast_cancer_mlp/modeling/gene_analysis_mtl.py --setting <name> --steps 50

Follows Beebe-Wang 2021 (MD-AD): Integrated Gradients (IG; Sundararajan et al. 2017)
gives every tumor a score per gene per output; scores are aggregated over tumors
and over many trained models; the resulting gene ranking goes into GSEA.

Models. The cross-fitted models from survival_analysis_mtl.py (5 folds x the setting's
seeds). Each tumor is attributed only by the models of the fold that held it out, so, as in
the survival analysis, no model explains a tumor it was trained on. Averaging over 15
models steadies the ranking: correlated genes share credit somewhat arbitrarily in any
one model (Beebe-Wang averaged over 100 re-trainings for the same reason).

Gene space. Attributions are always per gene, also for pca500: the fold's fitted scaler
(and PCA) are linear, so they are put in front of the network as fixed layers and IG runs
from the genes. For "_sw" inputs the genes are the per-tumor z-scored values. For
wilcoxon1000 only the 1,000 genes each fold selected can be ranked: GSEA on that list
tests "which pathways among genes already picked for association", so read it with care.

IG details. Baseline = the fold's mean training tumor (the scaler's mean). Outputs
explained: each binary head's logit; for grade, the ordinal score (both CORAL thresholds
share it) or, for a softmax head, logit(grade 3) - logit(grade 1). The completeness check
(attributions sum to f(x) - f(baseline)) is logged per target as a sanity check on the
number of steps.

Ranking per target (Beebe-Wang's signed weighting): mean IG over pathology-positive tumors
minus mean IG over pathology-negative tumors (grade: grade 3 minus grade 1). A gene ranks
high when it pushes positive tumors toward "positive" and negative tumors toward
"negative", i.e. when it helps the model make the right call. The score says nothing about
the direction of expression: a proliferation gene helps the ER head by being LOW in ER+
tumors. So each ranking also records the expression difference between the two groups
(mean of the model's gene input, positive minus negative), which gives that direction.
A sixth ranking links to the survival analysis: among pathology ER+PgR+
tumors, mean IG on the hormone score (ER + PgR logits) in model-discordant minus
model-concordant tumors; the most negative genes are those that most lowered the model's
hormone call in the discordant group.

GSEA: preranked GSEA (gseapy) on each ranking, MSigDB Hallmark (primary: 50 sets) and
Reactome (secondary), 1,000 permutations, sets of 15-500 genes. Gene sets are downloaded
from Enrichr once and cached in data/external/gene_sets/.

Built-in check: known markers should rank near the top (ESR1/GATA3/FOXA1 for ER, PGR for
PgR, ERBB2/GRB7 for HER2, MKI67/TOP2A for Ki67 and grade), and Hallmark estrogen response
and proliferation (E2F targets, G2M checkpoint) should be enriched. Their ranks are saved.

Outputs (<input> is the setting's input, e.g. all or wilcoxon1000, so runs on different
inputs sit side by side instead of overwriting each other):
    reports/mtl_gene_attributions_<input>.csv
        gene x ranking: IG score, and <ranking>_expr_diff
    reports/mtl_marker_ranks_<input>.csv
        rank of the known marker genes in each ranking
    reports/mtl_ig_completeness_<input>.csv
        median |sum(IG) - (f(x) - f(baseline))| per target
    reports/mtl_gsea_results_<input>.csv
        ranking x collection x gene set: NES, p, FDR, leading genes
    reports/figures/mtl_gsea_hallmark_<input>.png
        Hallmark NES heatmap (sets with FDR < 0.05 anywhere)
    reports/figures/mtl_top_genes_<input>.png
        per ranking, top genes by IG score, colored by expression
"""

from pathlib import Path
from typing import Annotated

import gseapy
import joblib
from loguru import logger
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import typer

from breast_cancer_mlp.config import EXTERNAL_DATA_DIR, FIGURES_DIR, RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.features import sample_normalize
from breast_cancer_mlp.modeling.held_out_test_mtl import setting_name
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
from breast_cancer_mlp.modeling.train_mtl import load_model, pick_device

GENE_SETS_DIR = EXTERNAL_DATA_DIR / "gene_sets"
# Enrichr library names: Hallmark is the primary collection, Reactome the secondary
COLLECTIONS = {"hallmark": "MSigDB_Hallmark_2020", "reactome": "Reactome_Pathways_2024"}
ATTRIBUTIONS_PATH = REPORTS_DIR / "mtl_gene_attributions.csv"
MARKERS_PATH = REPORTS_DIR / "mtl_marker_ranks.csv"
COMPLETENESS_PATH = REPORTS_DIR / "mtl_ig_completeness.csv"
GSEA_PATH = REPORTS_DIR / "mtl_gsea_results.csv"
HEATMAP_PATH = FIGURES_DIR / "mtl_gsea_hallmark.png"
TOP_GENES_PATH = FIGURES_DIR / "mtl_top_genes.png"
# genes per direction in the top-genes bar charts
N_TOP_GENES = 15

TARGETS = ["er", "pgr", "her2", "ki67", "grade"]
# positive controls: genes every ranking should put near the top
MARKERS = {
    "er": ["ESR1", "GATA3", "FOXA1"],
    "pgr": ["PGR", "ESR1"],
    "her2": ["ERBB2", "GRB7", "STARD3", "PGAP3"],
    "ki67": ["MKI67", "TOP2A", "BIRC5"],
    "grade": ["MKI67", "TOP2A", "BIRC5"],
}
# diverging blue <-> red with a neutral gray midpoint (NES < 0 blue, NES > 0 red)
NES_CMAP = LinearSegmentedColormap.from_list("nes", ["#1c5cab", "#f0efec", "#c23a39"])
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# bar colors: the two poles of NES_CMAP; red = expression higher in the first-named group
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


def as_tensor(a, device: torch.device) -> torch.Tensor:
    return torch.tensor(np.asarray(a), dtype=torch.float32, device=device)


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

    def forward(self, genes: torch.Tensor) -> dict[str, torch.Tensor]:
        x = (genes - self.mean) / self.scale
        if self.components is not None:
            x = (x - self.pca_mean) @ self.components.T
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
        # (steps, batch, genes) points on the straight line from baseline to each tumor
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
    # (tumor group A, tumor group B): ranking = mean IG in A - mean IG in B
    groups = {t: (labels[t] == 1, labels[t] == 0) for t in ["er", "pgr", "her2", "ki67"]}
    groups["grade"] = (labels["grade"] == 3, labels["grade"] == 1)
    groups["hormone_discordant"] = (hormone_pos & ~model_hormone, hormone_pos & model_hormone)
    # which IG each ranking uses; IG is linear in the explained function, so the hormone
    # score's (ER + PgR logits) attributions are exactly IG(ER) + IG(PgR)
    score_of = {**{t: t for t in TARGETS}, "hormone_discordant": "hormone"}

    # running sums of IG per ranking and group, over genes (union across folds for wilcoxon)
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
                    # missing labels compare as NA: those tumors join neither group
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
    # genes no fold could rank (wilcoxon inputs) are dropped, not ranked as 0
    rankings = rankings.loc[(rankings != 0).any(axis=1)]

    # direction: mean gene input (per-tumor z-scored for "_sw") in group A minus group B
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
    fig.patch.set_facecolor("#fcfcfb")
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
    """One panel per ranking: its n top genes by IG score.

    For the five targets, "top" = highest score (genes that most help the right call). For
    hormone_discordant, "top" = most negative score (genes that most lowered the hormone
    call in discordant tumors), drawn as positive bar lengths. Color gives the direction of
    expression: red = higher in the group named first in the panel title, blue = lower.
    Each panel has its own x-scale (score sizes differ between heads): compare the genes
    and colors across panels, not bar lengths.
    """
    plt.switch_backend("Agg")
    cols = [c for c in TARGETS + ["hormone_discordant"] if c in rankings.columns]
    ncols = 3
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 0.26 * n * nrows + 2.2))
    fig.patch.set_facecolor("#fcfcfb")
    for ax, col in zip(axes.flat, cols):
        sign = -1 if col == "hormone_discordant" else 1
        top = (sign * rankings[col]).nlargest(n)[::-1]  # largest at the top of the panel
        colors = [HIGHER if direction.loc[g, col] > 0 else LOWER for g in top.index]
        ax.set_facecolor("#fcfcfb")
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


@app.command()
def main(
    setting: Annotated[
        str | None, typer.Option(help="Sweep setting (default: best on validation).")
    ] = None,
    steps: Annotated[int, typer.Option(help="IG integration steps.")] = 50,
    permutations: Annotated[int, typer.Option(help="GSEA permutations.")] = 1000,
    threads: Annotated[int, typer.Option(help="GSEA threads.")] = 4,
    sweep_results_path: Path = RESULTS_PATH,
    crossfit_dir: Path = CROSSFIT_DIR,
):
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

    print("\nKnown markers (rank 1 = top):")
    print(markers.to_string(index=False))
    top = gsea[(gsea["collection"] == "hallmark") & (gsea["FDR q-val"] < 0.05)]
    print("\nHallmark sets with FDR < 0.05:")
    print(
        top.sort_values(["ranking", "NES"])[["ranking", "Term", "NES", "FDR q-val"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    app()
