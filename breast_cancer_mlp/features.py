"""Model inputs for the multi-task MLP, made once and shared with the single-task MLPs.

    make features        # or: uv run python breast_cancer_mlp/features.py

Builds six gene inputs, each with and without per-tumor normalization (12 files):

    | Input        | Features                                        |
    |--------------|-------------------------------------------------|
    | all          | every gene kept by split.py (~16k), per-gene z-scored |
    | wilcoxon1000 | top 1,000 genes by association with the targets, z-scored |
    | wilcoxon5000 | top 5,000 genes by the same ranking (contains wilcoxon1000), z-scored |
    | var1000      | top 1,000 genes by variance across training tumors, z-scored |
    | var5000      | top 5,000 genes by variance (as the 3.0/3.1 autoencoders), z-scored |
    | pca500       | first 500 principal components of the z-scored genes |

    wilcoxon5000, var1000 and var5000 were added for the VAE (docs/vae_experiment_plan.md).

    A "_sw" suffix (sample-wise, e.g. pca500_sw) means each tumor was first z-scored across its own genes, similar to the method used in Zhang 2026.

Every fitted step (gene ranking, scaler, PCA) learns from training tumors only (training split resulting from split.py), then is
applied unchanged to val and test, so no held-out information leaks into the inputs.

Outputs (ignored by git, like the rest of data/ and models/):
    data/processed/features/<input>.npz   X_train, X_val, X_test, feature names
    data/processed/features/labels.csv    targets + split, rows in the same order as X
    models/features/<input>.joblib        fitted genes + pipeline, to transform new samples

    from breast_cancer_mlp.features import load_features
    data = load_features("pca500")      # {"train": (X, y), "val": (X, y), "test": (X, y)}
"""

from pathlib import Path

import joblib
from loguru import logger
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import typer

from breast_cancer_mlp.config import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED
from breast_cancer_mlp.split import column_groups, load_split

FEATURES_DIR = PROCESSED_DATA_DIR / "features"
SPLITS = ["train", "val", "test"]
BINARY_TARGETS = ["er", "pgr", "her2", "ki67"]
# pam50 is saved as an optional auxiliary target (Qiu 2026 used subtype as a joint head)
TARGETS = BINARY_TARGETS + ["grade", "pam50"]

N_TOP = 1000  # Wilcoxon top-1k: a finalist in our XGBoost baseline (notebook 1.0)
# gene-set sizes for the Wilcoxon and variance inputs; 5,000 matches the 3.0/3.1 autoencoders
TOP_SIZES = (N_TOP, 5000)
N_PCA = 500  # 500 PCA components as model input (Beebe-Wang 2021, MD-AD)

app = typer.Typer()


def sample_normalize(X: pd.DataFrame) -> pd.DataFrame:
    """Z-score each tumor across its own genes (Zhang 2026, Supp. 1.2).

    Matches GEX-nils preprocess_scanb_merge_geo.py: StandardScaler().fit_transform(X.T).T
    on log2(FPKM + 0.1), which our GEO files already hold. Each row uses only its own
    values, so there is nothing to fit and nothing can leak between splits.
    """
    return X.sub(X.mean(axis=1), axis=0).div(X.std(axis=1, ddof=0), axis=0)


def rank_genes(X: pd.DataFrame, y: pd.DataFrame) -> list[str]:
    """Genes ordered by their strongest association with any biomarker, best first.

    Same ranking as the XGBoost baseline (notebook 1.0) so the two models share gene sets.
    Wilcoxon rank-sum for the binary targets (Zhang 2026 selected genes with Wilcoxon
    rank-sum) and Kruskal-Wallis for 3-class grade. Tumors missing a label are skipped
    for that target only.
    """
    # values and ranks are numpy arrays for speed, but ranks are returned as a DataFrame to keep gene names
    values, ranks = X.to_numpy(), {}
    # for each target, compute the effect size of each gene and rank genes by effect size
    for t in BINARY_TARGETS:
        # seen is a boolean array indicating which samples have a non-null label for target t
        seen = y[t].notna().to_numpy()
        # lab is the label for target t, converted to int and then to numpy array
        lab = y.loc[seen, t].astype(int).to_numpy()
        # pos and neg are the values of the genes for the positive and negative samples, respectively
        pos, neg = values[seen][lab == 1], values[seen][lab == 0]
        # effect size |AUC - 0.5|: how well the gene alone separates positives from negatives
        auc = mannwhitneyu(pos, neg, axis=0).statistic / (len(pos) * len(neg))
        ranks[t] = pd.Series(np.abs(auc - 0.5), index=X.columns).rank(ascending=False)
    # seen, is the grade column not null
    seen = y["grade"].notna().to_numpy()
    # g is the grade column converted to int and then to numpy array
    g = y.loc[seen, "grade"].astype(int).to_numpy()
    # h is the Kruskal-Wallis test statistic for the grade column
    h = kruskal(*[values[seen][g == k] for k in (1, 2, 3)], axis=0).statistic
    # rank the genes by the Kruskal-Wallis test statistic
    ranks["grade"] = pd.Series(h, index=X.columns).rank(ascending=False)

    ranks = pd.DataFrame(ranks)
    # best rank across targets first (keeps genes specific to one biomarker), mean rank breaks ties
    order = ranks.assign(best=ranks.min(axis=1), mean=ranks.mean(axis=1)).sort_values(
        ["best", "mean"]
    )
    return order.index.tolist()


def rank_by_variance(X: pd.DataFrame) -> list[str]:
    """Genes ordered by variance across the given (training) tumors, highest first.

    Label-free, unlike rank_genes. Computed on the values before z-scoring (log2(FPKM + 0.1),
    or the sample-normalized values for "_sw"), since z-scoring sets every variance to 1.
    Same selection as prepare_inputs in modeling/autoencoder.py.
    """
    return X.var().sort_values(ascending=False, kind="stable").index.tolist()


def input_recipes(genes: list[str], top: list[str], by_var: list[str]) -> dict:
    """{input name: (gene columns, unfitted pipeline)} for the six inputs, without "_sw".

    top and by_var are full gene orders (rank_genes, rank_by_variance); each input takes the
    first n of them. Per-gene z-score (fit on train) puts genes on one scale; it must come
    before PCA, or PCA would mostly capture the most highly expressed genes.
    """
    recipes = {
        # all genes: our XGBoost baseline did best with all 16,056; Zhang 2026's models
        # handled whole-transcriptome input (their MLP declined above 10k genes for SLNM)
        "all": (genes, make_pipeline(StandardScaler())),
    }
    for n in TOP_SIZES:
        recipes[f"wilcoxon{n}"] = (top[:n], make_pipeline(StandardScaler()))
    for n in TOP_SIZES:
        recipes[f"var{n}"] = (by_var[:n], make_pipeline(StandardScaler()))
    recipes[f"pca{N_PCA}"] = (
        genes,
        make_pipeline(StandardScaler(), PCA(N_PCA, random_state=RANDOM_SEED)),
    )
    return recipes


def fit_input(name: str, X_fit: pd.DataFrame, y_fit: pd.DataFrame) -> dict:
    """Fit one named input (e.g. "pca500_sw") on the given tumors, exactly as main() does.

    For re-fitting the inputs inside cross-validation folds (survival_analysis_mtl.py), so
    held-out tumors never influence gene ranking, scaling or PCA. X_fit holds the raw gene
    columns. Returns {"genes", "pipeline", "sample_norm"}; apply it with transform_input.
    """
    sample_norm = name.endswith("_sw")
    if sample_norm:
        X_fit = sample_normalize(X_fit)
    base = name.removesuffix("_sw")
    # gene ranking is only needed (and slow) for the Wilcoxon inputs
    top = rank_genes(X_fit, y_fit) if base.startswith("wilcoxon") else []
    by_var = rank_by_variance(X_fit) if base.startswith("var") else []
    cols, pipe = input_recipes(list(X_fit.columns), top, by_var)[base]
    pipe.fit(X_fit[cols])
    return {"genes": list(cols), "pipeline": pipe, "sample_norm": sample_norm}


def transform_input(fitted: dict, X: pd.DataFrame) -> np.ndarray:
    """Apply a fit_input() result to raw gene columns -> float32 model input."""
    if fitted["sample_norm"]:
        X = sample_normalize(X)
    return fitted["pipeline"].transform(X[fitted["genes"]]).astype("float32")


# function to load features from the npz file and labels from the csv file
def load_features(name: str, features_dir: Path = FEATURES_DIR) -> dict:
    """{split: (X, y)} for one input, e.g. "pca500" or "all_sw". y keeps NaN for missing labels."""
    # data and labels are loaded
    data = np.load(features_dir / f"{name}.npz")
    labels = pd.read_csv(features_dir / "labels.csv", index_col="sample")
    # returns a dictionary with keys as splits and values as tuples of X and y for each split
    return {s: (data[f"X_{s}"], labels.loc[labels["split"] == s, TARGETS]) for s in SPLITS}


# app comand turns main into command-line interface
@app.command()
# generate features for the multitask mlp model and save them to specified directories
def main(features_dir: Path = FEATURES_DIR, models_dir: Path = MODELS_DIR / "features"):
    # call function from split.py
    train, val, test = load_split()
    # Load the colum groups from the train dataframe, picks out gene names so only expression values used
    _, _, genes = column_groups(train)
    dfs = dict(zip(SPLITS, (train, val, test)))
    features_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Labels saved once; NaN stays NaN so the multi-task loss can mask missing labels (Beebe-Wang 2021)
    labels = pd.concat([dfs[s][TARGETS].assign(split=s) for s in SPLITS])
    labels.to_csv(features_dir / "labels.csv", index_label="sample")

    # for each sample normalization option (f/t
    for sample_norm in (False, True):
        # create a suffix for the feature names based on whether sample normalization is applied
        suffix = "_sw" if sample_norm else ""
        # create a dictionary of dataframes for each split, containing only the selected genes
        X = {s: dfs[s][genes] for s in SPLITS}
        if sample_norm:
            # applied to all ~16k genes before selection, as Zhang 2026 did
            X = {s: sample_normalize(x) for s, x in X.items()}

        # Ranking is fit on training tumors only (Zhang 2026 selected genes on the development set only)
        top = rank_genes(X["train"], train)
        # label-free ranking, also fit on training tumors only
        by_var = rank_by_variance(X["train"])

        inputs = input_recipes(genes, top, by_var)

        # loop through each input item
        for name, (cols, pipe) in inputs.items():
            # add the sample normalization suffix to the name if applicable
            name += suffix
            # fit the pipeline on the training data for the selected columns
            pipe.fit(X["train"][cols])
            # transform the data for each split and store in a dictionary of arrays
            arrays = {f"X_{s}": pipe.transform(X[s][cols]).astype("float32") for s in SPLITS}
            names = [f"PC{i + 1}" for i in range(N_PCA)] if "pca" in name else list(cols)
            # save the transformed arrays and feature names to a .npz file, and save the fitted pipeline and gene list to a .joblib file
            np.savez(features_dir / f"{name}.npz", **arrays, features=np.array(names))
            # save the fitted pipeline and gene list to a .joblib file for later use
            joblib.dump({"genes": list(cols), "pipeline": pipe}, models_dir / f"{name}.joblib")

            # log the number of features and, if PCA was used, the percentage of variance explained by the selected components
            msg = f"{name}: {arrays['X_train'].shape[1]} features"
            if "pca" in name:
                msg += f", {pipe[-1].explained_variance_ratio_.sum():.1%} of variance explained"
            logger.info(msg)

    logger.success(f"Saved inputs to {features_dir}")


if __name__ == "__main__":
    app()
