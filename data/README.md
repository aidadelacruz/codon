# Data

## Source

The project uses two public gene-expression datasets from the SCAN-B breast cancer
study, hosted by the NCBI Gene Expression Omnibus (GEO):

| Dataset | GEO record | Description |
|---|---|---|
| GSE81538 | [GSE81538](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81538) | 405 tumors with three-pathologist consensus labels |
| GSE96058 | [GSE96058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058) | 3,273 tumors and 136 replicate samples with routine clinical labels |

These are transformed gene-expression matrices and GEO series-matrix metadata,
not raw sequencing reads. The expression values are log2(FPKM + 0.1).

## Download

From the repository root, run:

```bash
make data
```

The downloader saves any missing files under `data/raw/` and skips files already
there. The same files can be downloaded directly from these URLs:

| Dataset | File | Download URL | Size in this checkout |
|---|---|---|---:|
| GSE81538 | `GSE81538_gene_expression_405_transformed.csv.gz` | [Download](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE81nnn/GSE81538/suppl/GSE81538_gene_expression_405_transformed.csv.gz) | 54,838,076 bytes |
| GSE81538 | `GSE81538_series_matrix.txt.gz` | [Download](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE81nnn/GSE81538/matrix/GSE81538_series_matrix.txt.gz) | 33,594 bytes |
| GSE96058 | `GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz` | [Download](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058/suppl/GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz) | 591,676,211 bytes |
| GSE96058 | `GSE96058-GPL11154_series_matrix.txt.gz` | [Download](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058/matrix/GSE96058-GPL11154_series_matrix.txt.gz) | 218,719 bytes |
| GSE96058 | `GSE96058-GPL18573_series_matrix.txt.gz` | [Download](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058/matrix/GSE96058-GPL18573_series_matrix.txt.gz) | 42,307 bytes |

The five files total **646,808,907 bytes** (about 616.8 MiB). These sizes are
from the local downloaded files in this checkout. Their local file timestamps
indicate that the GSE81538 files were downloaded on 2026-11-10 and the GSE96058
files on 2026-11-15. GEO files are not version-pinned by this project; the URLs
refer to the files currently served for these accessions.

## License and reuse

NCBI GEO does not impose restrictions on the use or distribution of GEO data.
However, GEO's [disclaimer](https://trace.ncbi.nlm.nih.gov/geo/info/disclaimer.html)
notes that submitters may claim patent, copyright, or other intellectual-property
rights, and NCBI cannot grant permission on their behalf. The GEO records do not
specify a separate standard open-data license for these files. Check the accession
and submitter terms before redistribution or other reuse, and cite the GEO
accessions and original study. Raw files are downloaded locally and are not
committed to this repository.