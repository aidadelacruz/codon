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
