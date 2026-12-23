# v3 moving racks: the insertion model's training (this folder's pixi environment: JAX, MJX, Brax) and its
# use in v3 (v3's own simulation-environment, NumPy only). Run `make` to list the targets.

SHELL := /bin/bash
.DEFAULT_GOAL := help

V3 := $(abspath ..)
WORKERS ?= 4
POLICY ?= baseline
SEEDS ?= 0 1 2 3
NAME ?= first
TRIES ?= 1024
V3_PATH := $(CURDIR):$(V3)/simulation-environment:$(V3)/step-0-find:$(V3)/step-1-weigh:$(V3)/step-2-plan:$(V3)/step-3-fill-balance-tube:$(V3)/step-4-load-rotor:$(V3)/step-5-close-and-report:$(V3)/step-6-whole-run
V3_PY := PYTHONPATH=$(V3_PATH) pixi run --manifest-path $(V3)/simulation-environment/pixi.toml python -u -m

.PHONY: help setup test smoke train evaluate v3-step1 v3-whole v3-put-backs

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z0-9_.-]+:.*?##/ { printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)
	@echo "  Settings: POLICY=$(POLICY) SEEDS=\"$(SEEDS)\" WORKERS=$(WORKERS) NAME=$(NAME) TRIES=$(TRIES)"

setup: ## Install the training environment (once)
	pixi install

test: ## The tests (the shared code in NumPy and JAX, the model's NumPy runner, v3's sizes)
	pixi run pytest -q

smoke: ## A tiny training run on the CPU (about 4 min): checks training, saving, going on and the export
	rm -rf runs/smoke && pixi run python -u -m insertion.train --name smoke --smoke

train: ## Train the insertion model (on Kaggle's GPU: kaggle/README.md), into runs/NAME/
	pixi run python -u -m insertion.train --name $(NAME)

evaluate: ## Score POLICY on TRIES training-scene tries, with the test grid (on the CPU: about 1.5 s a try)
	pixi run python -u -m insertion.evaluate --policy $(POLICY) --tries $(TRIES) --out runs/eval/$(notdir $(basename $(POLICY))).json

v3-step1: ## v3's Step 1 with the sample rack moving, put backs by POLICY, on SEEDS (about 4 min a seed)
	$(V3_PY) v3.step1 --policy $(POLICY) --seeds $(SEEDS) --workers $(WORKERS)

v3-put-backs: ## Many put backs from the same v3 moments, the baseline and POLICY, on SEEDS (about 30 min for 3 seeds)
	OMP_NUM_THREADS=1 $(V3_PY) v3.put_backs --players baseline $(POLICY) --seeds $(SEEDS) --copies 1 --workers $(WORKERS)

v3-whole: ## v3's whole job with the sample rack moving in Step 1, put backs by POLICY, on SEEDS (about 8 min a seed)
	$(V3_PY) v3.whole_run --policy $(POLICY) --seeds $(SEEDS) --workers $(WORKERS)
