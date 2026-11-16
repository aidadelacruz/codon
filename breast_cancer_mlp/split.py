"""Frozen train / validation / test split that everyone on the team shares.

    from breast_cancer_mlp.split import load_split
    train, val, test = load_split()

- test:  all of GSE81538 (405 tumors, three-pathologist consensus labels)
- train / val: GSE96058 (3,273 tumors), split 80/20, stratified on the labels
- GSE96058's repeated samples ("...repl") are left out, so each tumor appears once
- Labels are coded the same way in both datasets (see metadata.load_combined):

    | Label | GSE81538 (test)                       | GSE96058 (train/val)             | Result |
    |-------|---------------------------------------|----------------------------------|--------|
    | er    | er_consensus, IHC score 0-3 -> 1 if > 0 | er_status, already 0/1: as is  | 0/1    |
    | pgr   | pgr_consensus, IHC score 0-3 -> 1 if > 0 | pgr_status, already 0/1: as is | 0/1    |
    | her2  | her2_consensus, already 0/1: as is    | her2_status, already 0/1: as is  | 0/1    |
    | ki67  | ki67_consensus, % of cells -> 1 if > 20 (KI67_HIGH_CUTOFF) | ki67_status, already 0/1 (low/high): as is | 0/1 |
    | grade | nhg_consensus, already 1/2/3: as is   | nhg, "G1"/"G2"/"G3" -> 1/2/3     | 1/2/3  |
    | pam50 | pam50_subtype: as is                  | pam50_subtype: as is             | Basal, Her2, LumA, LumB, Normal |

    Missing values stay missing (NA); they are not filled in.
- Genes that are at the "not expressed" floor (ie gene expression is 0)in most training tumors are dropped

Each DataFrame has one row per tumor, joining the gene matrix with the series-matrix
clinical data. Columns, in order:
    1. LABEL_COLUMNS: the targets, coded the same way in both datasets
    2. clinical columns as GEO gives them (the authors' predictions are removed). Each
       dataset reports different ones, so a column only one dataset has is NA in the other.
    3. one column per gene

    labels, clinical, genes = column_groups(train)
    X_train = train[genes]

Only use the gene columns as model inputs: several clinical columns (er_status,
er_consensus, ...) are the raw versions of the targets. Labels can be missing; drop
those rows per target when training.

The split is decided once and saved to data/splits/split_assignments.csv (ignored by
git, like the rest of data/). load_split() always reads that file. Each person makes
their own copy by running this in a terminal from the repo root (the codon/ folder):

    make split

That runs `uv run python breast_cancer_mlp/split.py`. Without uv, run
`.venv/bin/python breast_cancer_mlp/split.py` from the same folder.
"""

import numpy as np
import pandas as pd
import typer
from loguru import logger
from sklearn.model_selection import train_test_split

from breast_cancer_mlp.config import DATA_DIR, RANDOM_SEED, RAW_DATA_DIR
from breast_cancer_mlp.metadata import load_combined, load_metadata

SPLIT_FILE = DATA_DIR / "splits" / "split_assignments.csv"

TEST_DATASET = "GSE81538"
TRAIN_DATASET = "GSE96058"
VAL_FRACTION = 0.2

LABEL_COLUMNS = ["dataset", "pam50", "er", "pgr", "her2", "ki67", "grade"]

# Stratify on these, most important first. ER and HER2 come first because their
# minority classes are the rarest. Ki67 comes next because over half of GSE96058 has
# no Ki67 label: keeping it high in the order keeps the share of missing Ki67 (NA counts
# as its own class) about the same in every split.
STRATIFY_ON = ["er", "her2", "ki67", "pgr", "grade"]
# A stratum smaller than this is merged into a coarser one (fewer labels in its key).
MIN_STRATUM_SIZE = 10

# FPKM 0 becomes log2(0 + 0.1) = -3.32 in these files: the "not expressed" floor.
EXPRESSION_FLOOR = np.log2(0.1)
# Keep a gene only if it is above the floor in at least this share of training tumors.
MIN_EXPRESSED_FRACTION = 0.5

app = typer.Typer()


def stratum_keys(labels: pd.DataFrame, columns: list[str] = STRATIFY_ON,
                 min_size: int = MIN_STRATUM_SIZE) -> pd.Series:
    """One stratum name per tumor, combining as many labels as group sizes allow.

    Each tumor first gets the key of all labels, e.g. "1|0|NA|1|2" for
    er=1, her2=0, ki67 missing, pgr=1, grade=2. Tumors whose key is shared by fewer
    than min_size tumors drop the last label and try again ("1|0|NA|1"), and so on,
    down to ER alone. Missing values count as their own class.
    """
    parts = labels[columns].astype("string").fillna("NA")
    keys = pd.Series(pd.NA, index=labels.index, dtype="string")
    for n in range(len(columns), 0, -1):
        unassigned = keys.isna()
        key_n = parts.loc[unassigned, columns[:n]].agg("|".join, axis=1)
        sizes = key_n.map(key_n.value_counts())
        big_enough = sizes >= min_size
        keys[big_enough[big_enough].index] = key_n[big_enough]
    return keys.fillna("rest")


def make_assignments(labels: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Decide which split each tumor goes in. Returns columns dataset, split."""
    pool = labels[labels["dataset"] == TRAIN_DATASET]
    train_ids, val_ids = train_test_split(
        pool.index, test_size=VAL_FRACTION, stratify=stratum_keys(pool), random_state=seed
    )
    split = pd.Series("test", index=labels.index, name="split")
    split[train_ids] = "train"
    split[val_ids] = "val"
    out = pd.concat([labels["dataset"], split], axis=1)
    out.index.name = "sample"
    return out


def expressed_genes(X_train: pd.DataFrame,
                    min_fraction: float = MIN_EXPRESSED_FRACTION) -> pd.Index:
    """Genes above the not-expressed floor in at least min_fraction of training tumors.

    Decided from the training tumors only, so val and test don't influence the features.
    """
    above_floor = X_train > EXPRESSION_FLOOR + 1e-2
    return X_train.columns[above_floor.mean() >= min_fraction]


def load_clinical(raw_dir=RAW_DATA_DIR) -> pd.DataFrame:
    """Series-matrix clinical data for both datasets, one row per sample.

    Drops:
    - the authors' predicted labels (*_prediction_*), which the model must not see
    - GSE81538's individual pathologist readings (*reading*, plus her2_clinical_status,
      the routine clinical HER2 call); only the *_consensus columns are kept
    - the replicate bookkeeping columns
    """
    clinical = pd.concat([load_metadata(TEST_DATASET, raw_dir),
                          load_metadata(TRAIN_DATASET, raw_dir)])
    drop = [c for c in clinical.columns if "_prediction_" in c or "reading" in c]
    return clinical.drop(columns=drop + ["her2_clinical_status", "is_replicate", "tumor_id"])


def column_groups(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Split a train/val/test DataFrame's columns into (labels, clinical, genes)."""
    genes_start = df.columns.get_loc(df.attrs["first_gene"])
    labels = list(df.columns[: len(LABEL_COLUMNS)])
    clinical = list(df.columns[len(LABEL_COLUMNS) : genes_start])
    genes = list(df.columns[genes_start:])
    return labels, clinical, genes


def load_split(split_file=SPLIT_FILE, raw_dir=RAW_DATA_DIR
               ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The train, val and test DataFrames: labels, clinical data, then genes."""
    if not split_file.exists():
        raise FileNotFoundError(f"{split_file} is missing. Run `make split` first.")
    assignments = pd.read_csv(split_file, index_col="sample")
    X, labels = load_combined(raw_dir)

    unknown = assignments.index.difference(labels.index)
    if len(unknown):
        raise ValueError(f"{len(unknown)} samples in {split_file.name} are not in the data, "
                         f"e.g. {list(unknown[:3])}")

    split = assignments["split"]
    genes = expressed_genes(X.loc[split.index[split == "train"]])
    logger.info(f"Keeping {len(genes)} of {X.shape[1]} genes (expressed in "
                f">= {MIN_EXPRESSED_FRACTION:.0%} of training tumors)")

    clinical = load_clinical(raw_dir)
    clashes = clinical.columns.intersection(genes).union(clinical.columns.intersection(LABEL_COLUMNS))
    if len(clashes):
        raise ValueError(f"Clinical columns share a name with a gene or label: {list(clashes)}")

    table = (labels[LABEL_COLUMNS]
             .join(clinical, how="left")
             .join(X[genes].astype("float32")))
    out = []
    for name in ("train", "val", "test"):
        df = table.loc[split.index[split == name]]  # same columns in all three
        df.attrs["first_gene"] = genes[0]
        out.append(df)
    return tuple(out)


def summarize(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Share of each class per split, to check the stratification worked."""
    rows = {}
    for name, df in (("train", train), ("val", val), ("test", test)):
        stats = {"tumors": len(df)}
        for col in ["er", "pgr", "her2", "ki67", "grade", "pam50"]:
            counts = df[col].value_counts(normalize=True, dropna=False)
            for value, share in counts.items():
                stats[f"{col}={'NA' if pd.isna(value) else value}"] = round(share * 100, 1)
        rows[name] = stats
    return pd.DataFrame(rows).fillna(0)


@app.command()
def main(force: bool = typer.Option(False, help="Overwrite an existing split file.")):
    """Make data/splits/split_assignments.csv (once), then print a summary."""
    if SPLIT_FILE.exists() and not force:
        logger.info(f"{SPLIT_FILE} already exists; keeping it. Use --force to remake it.")
    else:
        _, labels = load_combined()
        assignments = make_assignments(labels)
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        assignments.to_csv(SPLIT_FILE)
        logger.success(f"Wrote {SPLIT_FILE}")

    train, val, test = load_split()
    for name, df in (("train", train), ("val", val), ("test", test)):
        labels, clinical, genes = column_groups(df)
        logger.info(f"{name}: {df.shape[0]} tumors | {len(labels)} label, "
                    f"{len(clinical)} clinical, {len(genes)} gene columns")
    with pd.option_context("display.max_rows", None):
        print("\n% of tumors in each class (NA = label missing):")
        print(summarize(train, val, test).to_string())


if __name__ == "__main__":
    app()
