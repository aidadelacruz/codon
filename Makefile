#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = codon
PYTHON_INTERPRETER = uv run python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## First-time setup: create the environment, Jupyter kernel and git hooks
.PHONY: setup
setup: requirements kernel
	uv run pre-commit install


## Register this project's environment as the "codon" Jupyter kernel
.PHONY: kernel
kernel:
	uv run python -m ipykernel install --sys-prefix --name codon --display-name "Python (codon)"


## Install Python dependencies (run after every pull that changes uv.lock)
.PHONY: requirements
requirements:
	uv sync


## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Check formatting and lint rules (use `make format` to fix)
.PHONY: lint
lint:
	uv run ruff format --check
	uv run ruff check

## Format source code with ruff
.PHONY: format
format:
	uv run ruff check --fix
	uv run ruff format


## Run tests
.PHONY: test
test:
	uv run pytest tests


## Run everything CI runs
.PHONY: check
check: lint test


#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Make dataset
.PHONY: data
data: requirements
	$(PYTHON_INTERPRETER) breast_cancer_mlp/dataset.py


## Freeze the train/val/test split into data/splits/ (only needed once)
.PHONY: split
split:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/split.py


## Make features from the processed dataset
.PHONY: features
features:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/features.py


## Train the model
.PHONY: train
train:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/train.py


## Run the end-to-end XGBoost baseline and save validation metrics
.PHONY: pipeline
pipeline:
	$(MAKE) data
	$(MAKE) split
	$(MAKE) train


## Train one multi-task MLP (defaults: pca500, seed 42; see train_mtl.py --help)
.PHONY: train_mtl
train_mtl:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/train_mtl.py


## Sweep the multi-task MLP over settings and seeds (see sweep_mtl.py --help)
.PHONY: sweep_mtl
sweep_mtl:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/sweep_mtl.py


## Score the best sweep settings on the held-out test set (run once, after the sweep)
.PHONY: held_out_test_mtl
held_out_test_mtl:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/held_out_test_mtl.py


## Compare test results: MTL inputs, all models, secondary metrics, shift, and ablations
.PHONY: compare_test_all_models
compare_test_all_models:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/compare_test_all_models.py


## Slide- and report-sized model comparison figures (after compare_test_all_models)
.PHONY: comparison_plots
comparison_plots:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/comparison_plots.py


## Representation-level linear probes on frozen MultiTaskMLP shared-trunk embeddings (val only)
.PHONY: probe_mtl
probe_mtl:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/probe_mtl.py


## Weight randomization and top-k gene deletion sanity checks for IG explanations (val only)
.PHONY: sanity_checks_mtl
sanity_checks_mtl:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/sanity_checks_mtl.py


## Survival analysis of model-pathology disagreement (Brueffer 2018), cross-fitted on GSE96058
.PHONY: survival_analysis_mtl
survival_analysis_mtl:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/survival_analysis_mtl.py


## Integrated Gradients + GSEA on the cross-fitted models (run after survival_analysis_mtl)
.PHONY: gene_analysis_mtl
gene_analysis_mtl:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/gene_analysis_mtl.py --mode crossfit


## Confirmatory validation-first IG + probe error debugging (run before freezing test selection)
.PHONY: gene_analysis_mtl_val
gene_analysis_mtl_val:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/gene_analysis_mtl.py --mode val


## Post-freeze held-out GSE81538 IG + probe + cutoff/PCA error analysis (run once after freeze)
.PHONY: gene_analysis_mtl_test
gene_analysis_mtl_test:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/gene_analysis_mtl.py --mode test --confirm-freeze


## Sweep the denoising autoencoder grid on validation (notebook 3.1 runs the supervised AE)
.PHONY: autoencoder
autoencoder:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/autoencoder.py


## Run TabPFN-Wide baseline (requires uv sync --group tabpfn)
.PHONY: tabpfn_wide
tabpfn_wide:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/tabpfn_wide.py


## Train one VAE, or a PCA control with --arm C (defaults: wilcoxon1000, arm A; see train_vae.py --help)
.PHONY: train_vae
train_vae:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/train_vae.py


## Sweep the VAE plan's grid: 144 VAE runs + 12 PCA controls, resumable (see sweep_vae.py --help)
.PHONY: sweep_vae
sweep_vae:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/sweep_vae.py


## Score the VAE finalists on the held-out test set (run once, after sweep_vae)
.PHONY: held_out_test_vae
held_out_test_vae:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/held_out_test_vae.py


## VAE latent space: cohort separability and t-SNE plots (run after held_out_test_vae)
.PHONY: latent_analysis_vae
latent_analysis_vae:
	$(PYTHON_INTERPRETER) breast_cancer_mlp/modeling/latent_analysis_vae.py


#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
