#!/usr/bin/env bash
# The moving-racks folder as one zip, to upload to Kaggle as a dataset (instead of getting it from GitHub).
# Only the code: no .pixi environment, no runs.
set -euo pipefail
cd "$(dirname "$0")/../.."
out="moving-racks/runs/moving-racks.zip"
mkdir -p moving-racks/runs
rm -f "$out"
zip -q -r "$out" moving-racks -x "moving-racks/.pixi/*" "moving-racks/runs/*" "*/__pycache__/*" "*.pyc" "moving-racks/.pytest_cache/*" "moving-racks/.ruff_cache/*" "*/MUJOCO_LOG.TXT"
echo "wrote v3-centrifuge-loading/$out ($(du -h "$out" | cut -f1))"
