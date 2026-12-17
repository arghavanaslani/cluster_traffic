#!/bin/bash
# Run ONCE on the cluster, on a machine with internet (login node). Installs everything in ./.venv and
# downloads the game data (a few hundred MB, into ~/.cache), then runs a 1-minute smoke test.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY -c 'import sys; assert sys.version_info >= (3, 10), "need python >= 3.10 (try: module load python, or PYTHON=python3.12 bash setup.sh)"'
$PY -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # the GPU is not needed
.venv/bin/pip install "pystk2-gymnasium==0.10.0" numpy
echo "--- smoke test (downloads the game data the first time) ---"
.venv/bin/python traffic_search.py --hours 0.2 --tracks lighthouse --k 1 --r1 2 --m 1 --r2 2 --rf 2 \
    --max-rounds 1 --workers 2 --out out_smoke
echo "SETUP OK (cores seen: $(.venv/bin/python -c 'import os; print(len(os.sched_getaffinity(0)))'))"
