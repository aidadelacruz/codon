"""Download the SCAN-B breast cancer datasets from NCBI GEO into data/raw/.

Each file is downloaded only if it isn't already there.

GSE81538: 405 tumors, three-pathologist consensus labels.
GSE96058: 3,273 tumors plus 136 duplicates (samples named like "F3265repl").
"""

import urllib.request

from breast_cancer_mlp.config import RAW_DATA_DIR

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series"

URLS = [
    f"{GEO}/GSE81nnn/GSE81538/suppl/GSE81538_gene_expression_405_transformed.csv.gz",
    f"{GEO}/GSE81nnn/GSE81538/matrix/GSE81538_series_matrix.txt.gz",
    f"{GEO}/GSE96nnn/GSE96058/suppl/GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz",
    f"{GEO}/GSE96nnn/GSE96058/matrix/GSE96058-GPL11154_series_matrix.txt.gz",
    f"{GEO}/GSE96nnn/GSE96058/matrix/GSE96058-GPL18573_series_matrix.txt.gz",
]


def main():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for url in URLS:
        dest = RAW_DATA_DIR / url.rsplit("/", 1)[1]
        if dest.exists():
            print(f"Already have {dest.name}")
            continue
        print(f"Downloading {dest.name}...")
        # Download to a temporary name first, so a cancelled download isn't
        # mistaken for a finished one next time.
        tmp = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    print(f"Done. Files are in {RAW_DATA_DIR}")


if __name__ == "__main__":
    main()
