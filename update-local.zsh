#!/bin/zsh
# Run manually between campaigns from this checkout's update script.
set -eu
cd -- "${0:A:h}"

if [[ "$(git branch --show-current)" != main ]]; then
  print -u2 "Switch to main before updating."
  exit 1
fi
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  print -u2 "Tracked files have local changes. Review them before updating."
  exit 1
fi
if [[ ! -x .bootstrap/bin/uv || ! -x .venv/bin/python ]]; then
  print -u2 "The local uv and Python environment must be installed before updating."
  exit 1
fi

git pull --ff-only origin main
.bootstrap/bin/uv pip install --python .venv/bin/python -e '.[examples,validation,dev]'
.bootstrap/bin/uv pip check --python .venv/bin/python
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg .venv/bin/python -m pytest -q
