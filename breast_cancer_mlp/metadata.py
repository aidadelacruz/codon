"""Read sample labels out of GEO series matrix files.

from breast_cancer_mlp.metadata import load_combined, load_metadata
meta = load_metadata("GSE81538")   # one dataset's labels, one row per sample
X, labels = load_combined()        # both datasets joined: expression + matching labels
"""

import csv
import gzip
from pathlib import Path

import pandas as pd

from breast_cancer_mlp.config import RAW_DATA_DIR

# GSE81538 gives Ki67 as % of stained cells; GSE96058 only gives high/low.
# A tumor counts as Ki67-high above this percentage (Brueffer 2018: > 20% = high).
KI67_HIGH_CUTOFF = 20


def parse_series_matrix(path: Path) -> pd.DataFrame:
    """Turn a series matrix into a table with one row per sample.

    GEO stores each label as a row like
        !Sample_characteristics_ch1  "pam50 subtype: LumA"  "pam50 subtype: Basal"  ...
    This turns each of those rows into a column.
    """
    columns = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row:
                continue
            if row[0] == "!series_matrix_table_begin":
                break
            key, values = row[0], row[1:]
            if key == "!Sample_title":
                columns["sample"] = values
            elif key == "!Sample_characteristics_ch1":
                name = values[0].split(":", 1)[0].strip().replace(" ", "_")
                columns[name] = [v.split(":", 1)[1].strip() for v in values]

    df = pd.DataFrame(columns).set_index("sample").replace("NA", pd.NA)
    # Store number-like columns as numbers, e.g. "er consensus: 3".
    for col in df.columns:
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() == df[col].notna().sum():
            df[col] = numeric
    return df


def load_metadata(gse_id: str, raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Labels for every sample in a dataset. Run `make data` first.

    Adds is_replicate and tumor_id: GSE96058 has tumors sequenced twice, and both
    copies must go in the same train/test split (group by tumor_id).
    """
    paths = sorted(raw_dir.glob(f"{gse_id}*series_matrix.txt.gz"))
    if not paths:
        raise FileNotFoundError(f"No series matrix for {gse_id} in {raw_dir}. Run `make data`.")
    df = pd.concat([parse_series_matrix(p) for p in paths])
    df["is_replicate"] = df.index.str.endswith("repl")
    df["tumor_id"] = df.index.str.removesuffix("repl")
    return df


def load_combined(raw_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both datasets joined into one. Run `make data` first.

        X, labels = load_combined()

    X is samples x genes (only the genes both datasets share). labels has the same
    rows in the same order, with columns dataset, pam50, er, pgr, her2, ki67 and grade,
    coded the same way for both datasets (er/pgr/her2/ki67 are 0/1, grade is 1 to 3).
    Some er/pgr/her2/ki67/grade values are missing; drop those rows for that label.
    GSE96058's repeated samples are left out, so each tumor appears once.
    """
    # 1. Expression: keep the genes both files share, then stack the samples.
    small = pd.read_csv(raw_dir / "GSE81538_gene_expression_405_transformed.csv.gz", index_col=0)
    big = pd.read_csv(
        raw_dir / "GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz",
        index_col=0,
    )
    genes = small.index.intersection(big.index)
    X = pd.concat([small.loc[genes], big.loc[genes]], axis=1).T

    # 2. Labels: put both datasets on the same scale.
    meta_small = load_metadata("GSE81538", raw_dir)
    meta_big = load_metadata("GSE96058", raw_dir)
    meta_big = meta_big[~meta_big["is_replicate"]]

    labels = pd.concat(
        [
            pd.DataFrame(
                {
                    "dataset": "GSE81538",
                    "pam50": meta_small["pam50_subtype"],
                    # GSE81538 scores ER and PgR from 0 to 3; any staining counts as positive.
                    "er": (meta_small["er_consensus"] > 0).astype("Int64"),
                    "pgr": (meta_small["pgr_consensus"] > 0).astype("Int64"),
                    "her2": meta_small["her2_consensus"].astype("Int64"),
                    "ki67": (meta_small["ki67_consensus"] > KI67_HIGH_CUTOFF).astype("Int64"),
                    "grade": meta_small["nhg_consensus"].astype("Int64"),
                }
            ),
            pd.DataFrame(
                {
                    "dataset": "GSE96058",
                    "pam50": meta_big["pam50_subtype"],
                    "er": meta_big["er_status"].astype("Int64"),
                    "pgr": meta_big["pgr_status"].astype("Int64"),
                    "her2": meta_big["her2_status"].astype("Int64"),
                    "ki67": meta_big["ki67_status"].astype("Int64"),
                    "grade": meta_big["nhg"].str.removeprefix("G").astype("Int64"),
                }
            ),
        ]
    )

    # 3. Line them up: same samples, same order.
    return X.loc[labels.index], labels
