"""Download GSE81538 from NCBI GEO and build a tidy sample metadata table.

GSE81538 is the SCAN-B training cohort: RNA-seq of 405 primary breast tumors, with
consensus pathology scores (ER, PgR, HER2, Ki67, NHG) and PAM50 subtypes per sample.

Outputs:
    data/raw/GSE81538_gene_expression_405_transformed.csv.gz   genes x samples, log2(FPKM + 0.1)
    data/raw/GSE81538_series_matrix.txt.gz                     GEO sample metadata
    data/interim/sample_metadata.csv                           one row per sample, one column
                                                               per characteristic
"""

import csv
import gzip
from pathlib import Path
import urllib.request

from loguru import logger
import pandas as pd
from tqdm import tqdm
import typer

from breast_cancer_mlp.config import INTERIM_DATA_DIR, RAW_DATA_DIR

GSE_ID = "GSE81538"
GEO_BASE_URL = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{GSE_ID[:-3]}nnn/{GSE_ID}"

EXPRESSION_FILE = f"{GSE_ID}_gene_expression_405_transformed.csv.gz"
SERIES_MATRIX_FILE = f"{GSE_ID}_series_matrix.txt.gz"

FILES = {
    EXPRESSION_FILE: f"{GEO_BASE_URL}/suppl/{EXPRESSION_FILE}",
    SERIES_MATRIX_FILE: f"{GEO_BASE_URL}/matrix/{SERIES_MATRIX_FILE}",
}

app = typer.Typer()


def download(url: str, dest: Path, force: bool = False) -> Path:
    """Download url to dest, skipping if it already exists.

    Writes to a .part file first so an interrupted download never leaves a
    truncated file that a later run would mistake for a complete one.
    """
    if dest.exists() and not force:
        logger.info(f"Already downloaded, skipping: {dest.name}")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    logger.info(f"Downloading {url}")
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
        total = int(response.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
                bar.update(len(chunk))

    # Fail loudly on a corrupt archive instead of handing it to the next step.
    with gzip.open(tmp, "rb") as f:
        while f.read(1024 * 1024):
            pass
    tmp.replace(dest)
    return dest


def parse_series_matrix(path: Path) -> pd.DataFrame:
    """Turn the GEO series matrix header into a samples x characteristics table.

    GEO stores per-sample metadata as rows like
        !Sample_characteristics_ch1  "pam50 subtype: LumA"  "pam50 subtype: Basal"  ...
    with one row per characteristic. This pivots them into columns.
    """
    columns: dict[str, list[str]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row:
                continue
            if row[0] == "!series_matrix_table_begin":
                break
            key, values = row[0], row[1:]
            if key == "!Sample_title":
                columns["sample"] = values
            elif key == "!Sample_geo_accession":
                columns["geo_accession"] = values
            elif key == "!Sample_characteristics_ch1":
                name = values[0].split(":", 1)[0].strip()
                columns[name.replace(" ", "_")] = [v.split(":", 1)[1].strip() for v in values]

    df = pd.DataFrame(columns).set_index("sample")
    # Scores like "er consensus: 3" come in as text; store numbers as numbers.
    for col in df.columns:
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().all():
            df[col] = numeric
    return df


@app.command()
def main(
    raw_dir: Path = RAW_DATA_DIR,
    metadata_path: Path = INTERIM_DATA_DIR / "sample_metadata.csv",
    force: bool = typer.Option(False, help="Re-download files even if they exist."),
):
    for name, url in FILES.items():
        download(url, raw_dir / name, force=force)

    metadata = parse_series_matrix(raw_dir / SERIES_MATRIX_FILE)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(metadata_path)
    logger.info(f"Wrote {len(metadata)} samples x {metadata.shape[1]} columns to {metadata_path}")

    # The expression columns (T1..T405) must line up with the metadata rows.
    expr_samples = pd.read_csv(raw_dir / EXPRESSION_FILE, index_col=0, nrows=0).columns
    missing = set(metadata.index) ^ set(expr_samples)
    if missing:
        raise RuntimeError(f"Expression and metadata samples differ: {sorted(missing)[:10]}")
    logger.success(f"{GSE_ID} ready: {len(expr_samples)} samples in both files.")


if __name__ == "__main__":
    app()
