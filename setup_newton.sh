#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
if [[ ! -x .venv-newton/bin/python ]]; then
    uv venv --python 3.13 .venv-newton
fi
uv pip install --python .venv-newton/bin/python -r requirements-newton.txt
uv pip check --python .venv-newton/bin/python
