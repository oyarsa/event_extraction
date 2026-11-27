#!/usr/bin/env bash
# Build the 2024 environment for the chapter 3 re-runs on the cluster:
# requirements-linux.txt at b667760 (torch 2.3.1, transformers 4.41.2, trl 0.9.4) on
# Python 3.12 (.python-version), plus pytorch-crf for sequence_labelling.
# Usage: VENV=/path/to/venv bash scripts/ch3_setup_env.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
uv venv --clear --python 3.12 "$VENV"
export VIRTUAL_ENV="$VENV"
uv pip sync requirements-linux.txt
uv pip install pytorch-crf==0.7.2
"$VENV/bin/python" -c 'import torch, transformers, trl; print(torch.__version__, transformers.__version__, trl.__version__)'
