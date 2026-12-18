#!/bin/bash
# Like job_split.slurm, but everything the game touches at run time is on the node's RAM disk instead of
# the NFS home: game data (XDG_CACHE_HOME), STK config/log files (XDG_CONFIG_HOME, XDG_DATA_HOME; otherwise all
# workers on all nodes write to the same ~/.config/supertuxkart folder over NFS), the venv and the container.
# Math libraries get 1 thread per worker. The code, v4m.pt and the arguments are unchanged.
# usage: sbatch -w NODE -c NCPU split/job_split_fast.slurm HOURS OUT track1,track2,...  [extra traffic_search args]
#SBATCH --job-name=stk-traffic
#SBATCH --partition=cpu-1jour
#SBATCH --mem=40G
#SBATCH --time=14:00:00
#SBATCH --output=split/slurm-%j.out
cd "$SLURM_SUBMIT_DIR"
unset VIRTUAL_ENV PYTHONPATH
L=/dev/shm/stk_$SLURM_JOB_ID
trap 'rm -rf "$L"' EXIT
trap 'rm -rf "$L"; exit 143' TERM
mkdir -p "$L/cache/PySuperTuxKart2" "$L/config" "$L/data"
t0=$(date +%s)
cp -a ~/.cache/PySuperTuxKart2/1.5 "$L/cache/PySuperTuxKart2/"
cp -a .venv "$L/venv"
cp /home/saeedpour/RL_proj_asl/containers/py311.sif "$L/py311.sif"
echo "copied to $L in $(( $(date +%s) - t0 )) s"
export SINGULARITYENV_TZ=Europe/Paris SINGULARITYENV_XDG_CACHE_HOME=$L/cache \
       SINGULARITYENV_XDG_CONFIG_HOME=$L/config SINGULARITYENV_XDG_DATA_HOME=$L/data \
       SINGULARITYENV_OMP_NUM_THREADS=1 SINGULARITYENV_MKL_NUM_THREADS=1 \
       SINGULARITYENV_OPENBLAS_NUM_THREADS=1 SINGULARITYENV_NUMBA_NUM_THREADS=1
H=$1; O=$2; T=$3; shift 3
singularity exec --cleanenv -B /dev/shm "$L/py311.sif" \
    "$L/venv/bin/python" traffic_search.py --hours "$H" --out "$O" --tracks "$T" "$@"
