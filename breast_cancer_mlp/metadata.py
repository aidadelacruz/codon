"""Read sample labels out of GEO series matrix files.

from breast_cancer_mlp.metadata import load_metadata
meta = load_metadata("GSE81538")   # one row per sample, one column per label
"""

import csv
import gzip
from pathlib import Path

import pandas as pd

from breast_cancer_mlp.config import RAW_DATA_DIR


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
