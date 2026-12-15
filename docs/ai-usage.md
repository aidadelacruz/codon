# AI Usage Log

This file records significant AI-assisted contributions per [docs/proposal.md](proposal.md) §11 and the course AI-disclosure rules. Every script was reviewed, checked against our frozen `RANDOM_SEED = 42` split and training-only preprocessing rules, and verified with `make check` and local runs.

| Date | Member | Tool | Used for | What we kept | What we changed | Files |
|---|---|---|---|---|---|---|
| 2026-11-24 | Brandon Ram | Claude Code | Copy single-task MLP architecture across biomarkers | Training loop structure and architecture | Adapted per-biomarker targets and configurations | `notebooks/2.0-br-mlp-*.ipynb` |
| 2026-12-13 | Angel Torres | Antigravity | Look up and integrate `gseapy` (unknown package needed for GSEA deliverable) and draft confirmatory MTL deliverables (`probe_mtl.py`, `sanity_checks_mtl.py`, `gene_analysis_mtl.py` val/test error extension, `compare_test_mtl.py` secondary metrics & ablations) | Lazy `gseapy` import pattern, scikit-learn linear probe pipeline, Kaiming weight randomization & deletion loops, PR-AUC/confusion/shift/ablation reporting | Enforced frozen `RANDOM_SEED = 42` split, training-only `StandardScaler`/`PCA`/`LogisticRegression` fitting, validation-first debugging before `--mode test --confirm-freeze`, and repo `typer`/`loguru`/`ruff` conventions | `breast_cancer_mlp/modeling/{probe_mtl,sanity_checks_mtl,gene_analysis_mtl,compare_test_mtl}.py`, `tests/test_deliverables_mtl.py`, `Makefile`, `README.md` |
