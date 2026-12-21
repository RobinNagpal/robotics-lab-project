# step-4-failure-recovery — one entry point for everything.
#
# Run `make` on its own to see what is available. Needs what Step 3 needs: Step 0's detector, Step 1's grasp
# network, Step 2's level network and Step 2's saved Step 1b runs (`make starts` there).

SHELL := /bin/bash
.DEFAULT_GOAL := help

WORKERS ?= 6
CASES ?=
START ?= seed150_size200
CASE ?= 4-turn

py = pixi run python -u -m

.PHONY: help test-all videos one test lint spill-data spill-train spill-test lip-data lip-train lip-test placed-test phase2-test pick-test job-test

help: ## Show this help
	@echo ""
	@awk 'BEGIN {FS = ":.*##"} \
		/^##@/ { printf "\n  \033[1m%s\033[0m\n", substr($$0, 5) } \
		/^[a-zA-Z_.-]+:.*?##/ { printf "    \033[36m%-10s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)
	@echo ""
	@echo "  Settings: WORKERS=$(WORKERS), CASE=$(CASE), START=$(START)"
	@echo ""

##@ Runs

test-all: ## Every failure case on the 6 test scenes, recovery on and off, into runs/test/ (about 1.5 hours at 6)
	$(py) recovery.run --workers $(WORKERS) $(if $(CASES),--cases $(CASES),)

videos: ## One video per failure case (recovery on, scene START) into ../docs/failure-recovery/phase-1/videos/
	$(py) recovery.run --workers $(WORKERS) --modes on --starts $(START) --film --out runs/videos $(if $(CASES),--cases $(CASES),)

one: ## One case (CASE) on one scene (START), with its video, into runs/one/
	$(py) recovery.run --workers 1 --modes on --cases $(CASE) --starts $(START) --film --out runs/one

##@ Phase 2: the spill watcher

spill-data: ## Record the spill watcher's dataset: 60 pours filmed by the tray camera, into data/spill/ (about 11 min at 4)
	$(py) spill.record --workers 4

spill-train: ## Train the spill network for 15 minutes, into runs/spill/first/ (the kept run)
	$(py) spill.train --minutes 15 --name first

spill-test: ## Score the spill network on the test pours
	$(py) spill.evaluate --name first

##@ Phase 2: the lip watcher

lip-data: ## Record the lip watcher's dataset: 60 pours filmed by the pour and lip cameras, into data/lip/ (about 7 min at 4)
	$(py) lip.record --workers 4

lip-train: ## Train the lip network, one per camera, 7 minutes each, into runs/lip/first/
	$(py) lip.train --camera pour --minutes 7 --name first
	$(py) lip.train --camera lip --minutes 7 --name first

lip-test: ## Score the lip network and the template rule on the test pours
	$(py) lip.evaluate --name first

##@ Phase 2: the put-back check

placed-test: ## Test the put-back check on 260 quickly built job ends, right and wrong on purpose (about 5 min at 4)
	$(py) placed.evaluate --scenes 20 --workers 4

##@ Phase 2: both watchers in the pour

phase2-test: ## Small live test with the Phase 2 watchers (12 runs, 4 at a time, about 15 min)
	$(py) recovery.run --watchers phase2 --modes on --workers 4 --out runs/phase2 \
		--cases normal --starts seed151_size150 seed153_size150 seed154_size150 seed158_size150
	$(py) recovery.run --watchers phase2 --modes on --workers 4 --out runs/phase2 --starts seed153_size150 \
		--cases 3-spill-small 3-spill-big 4-turn 4-slide 8-drop 5-lip-away
	$(py) recovery.run --watchers phase2 --modes on --workers 2 --out runs/phase2 --starts seed154_size150 \
		--cases 3-spill-big 4-turn

##@ Phase 2: the pick check

pick-test: ## Step 1b picks with the pick check: 8 normal runs, 13 tubes made to drop (4 at a time, about 9 min)
	$(py) pick.run --workers 4

##@ The whole job: Step 0, the pick (pick check), the pour (every watcher), the put back (put-back check)

job-test: ## 7 whole jobs with videos into runs/job/ (4 normal, a pick drop, a big spill, a lip jump; about 20 min at 4)
	$(py) recovery.job --seeds 151 153 154 158 --cases normal --workers 4 --film
	$(py) recovery.job --seeds 153 --cases pick-drop 3-spill-big --workers 2 --film
	$(py) recovery.job --seeds 154 --cases 5-lip-away --workers 1 --film

##@ Project

test: ## Run the fast tests
	pixi run pytest -q

lint: ## Check code style
	pixi run ruff check recovery lip spill grip placed pick tests
	pixi run ruff format --check recovery lip spill grip placed pick tests
