#!/usr/bin/env bash
# Install the optional simulator without changing the MuJoCo environment.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
if [[ ! -x .venv-genesis/bin/python ]]; then
    python_bin="${PYTHON:-.venv/bin/python}"
    if [[ ! -x "$python_bin" && -z "${PYTHON:-}" ]]; then
        python_bin=python3.13
    fi
    "$python_bin" -m venv .venv-genesis
fi
.venv-genesis/bin/python -m pip install -r requirements-genesis.txt
.venv-genesis/bin/python -m pip check
.venv-genesis/bin/python -c 'import torch, genesis, uipc, polyscope'
nvidia-smi -L
