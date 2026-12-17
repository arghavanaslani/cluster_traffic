# Traffic search for the per-track settings (v4m → v4t)

Instructions for the person or AI agent who runs this on the cluster. Read everything once before starting.

## What this is (30 seconds)

Our SuperTuxKart agent (`v4m.pt` + `stk_actor/`) has a table of drift / nitro settings for each of the 17
race tracks. Those settings were tuned with the kart racing **alone**. `traffic_search.py` re-tunes them in
races **with other karts**: in each race, a candidate setting and the current setting drive in the same race,
together with 2 game bots (4 karts, 1 lap, difficulty 2, like the competition platform). A new setting is
accepted only if it finishes ahead clearly more often, and at the end it must again beat the original v4m
setting on 800 fresh races. If nothing is clearly better, nothing changes (that is a normal outcome).

**Output:** `out/final.json` (per track: switched or not, and how often it beat v4m) and `out/v4t.pt`
(the same checkpoint with the kept settings). The code and the neural network do not change.

**It uses CPU cores, not the GPU.** Each race is the game running on one CPU core; the network is tiny.
More cores = more races at the same time = more search in the same time. A GPU node is fine if it has many
CPU cores; ask for many CPUs, the GPU stays idle.

## Rules for the agent

- Do **not** edit `traffic_search.py`, `stk_actor/`, or `v4m.pt`. Results are only valid with this exact code.
- Only change: `--hours`, `--workers` (if needed), and the SLURM header (partition, CPUs, memory, time).
- Do **not** commit `.venv/`, `out/` (except the files listed in "Bring the results back") or any credentials.
- Run the long job on a compute node (SLURM job or an interactive allocation), not on the login node.
- Never run two copies with the same `--out` folder at the same time.
- **Deadline:** results must be back in git by **Friday 18 December 2026, 12:00 Paris time (CET)**, so that
  they can be checked and deployed before the competition closes at 23:59. Choose `--hours` so the job ends
  in time (the budget includes the final check; the program stops by itself).
- If something fails and the fix is not covered below, stop and report the exact error. Don't improvise
  changes to the code.

## Step 1: setup (once, on a node with internet, usually the login node)

```bash
cd cluster_traffic          # the folder with this README
bash setup.sh
```

This creates `./.venv` (CPU PyTorch + `pystk2-gymnasium==0.10.0`), downloads the game data (a few hundred MB,
into `~/.cache/PySuperTuxKart2`, so the compute nodes must see the same home directory), and runs a smoke
test of about a minute.

**Success:** the last line is `SETUP OK (cores seen: N)`. The smoke test writes into `out_smoke/` (ignore it).

If it fails:
- `need python >= 3.10`: load a newer Python first (`module avail python`, then e.g. `module load python/3.11`)
  or `PYTHON=python3.11 bash setup.sh`. Python 3.10 to 3.12 are the safest choice.
- `pip` cannot find `pystk2-gymnasium` / `PySuperTuxKart2` for your Python version: try another Python
  version (3.11 or 3.12). Delete `.venv` before retrying: `rm -rf .venv`.
- Errors about OpenGL / EGL / `libGL` / display when the game starts: try `module load mesa` (or the
  cluster's equivalent) and rerun; otherwise report the error.
- No internet on the node: run `setup.sh` on the login node; the compute job does not need internet.

## Step 2: start the search

**With SLURM** (most clusters): open `job.slurm` and adapt the header:
- `--cpus-per-task`: as many as one node allows (16 to 64 is good). Memory: about 0.5 GB per CPU.
- `--time`: at least 1 hour more than `--hours` in the last line.
- If only GPU partitions exist, add the partition (`#SBATCH --partition=...`) and uncomment the `--gres=gpu:1`
  line (the GPU is not used, it only gets you onto the node).

Then:
```bash
sbatch job.slurm
squeue -u $USER          # check that it is running
```

**Without SLURM** (a plain machine you may use for hours):
```bash
bash run.sh 8            # 8 hours budget, runs in the background, pid in out/pid
```

The number of parallel races is set automatically to (CPUs available − 1).

## Step 3: watch it

```bash
tail -f out/log.txt
```

What normal progress looks like:
```
... START tracks=[...] k=8 r1=40 m=2 r2=300 rf=800 ... workers=31 hours=8.0
... ROUND 0 stage 1
...   5440 races in 6.2 min (2.10 cpu-s per race, 0 errors)
... ROUND 0 stage 2
...   10200 races in 11.5 min (2.03 cpu-s per race, 0 errors)
...   abyss                  stage1 0.62 -> stage2 0.513 over 300: keep  (sigma 0.100, accepted so far 0)
...   fortmagma              stage1 0.60 -> stage2 0.567 over 300: ACCEPT  (sigma 0.100, accepted so far 1)
...   (one line per track)
... ROUND 1 stage 1
...
... stop searching: round 12, 0.71 h left, next round needs ~0.30 h + final ~0.45 h
... FINAL CHECK vs original v4m on 800 fresh races: ['fortmagma', ...]
...   fortmagma              final settings ahead of v4m in 0.551 of 800: SWITCH
... DONE: switched ['fortmagma'] -> out/v4t.pt, out/final.json
```

- One round = 15,640 races. Round time ≈ 15,640 × (cpu-s per race) / workers.
  Example: 2 cpu-s per race and 31 workers ≈ 17 minutes per round.
- `ACCEPT` = a better setting was found for that track; `keep` = not this time (most lines will be `keep`).
- A few `errors` per stage are fine (a crashed race counts for nobody). If most races are errors, stop the job
  and report the error message (run one race by hand: `.venv/bin/python traffic_search.py --hours 0.1
  --tracks lighthouse --k 1 --r1 2 --m 1 --r2 2 --rf 2 --max-rounds 1 --workers 1 --out out_debug`).
- `DONE` (last line) means it finished. `DONE: switched []` is a valid result: nothing was clearly better.

## If it stops early (time limit, crash, node failure)

Run the same command again (`sbatch job.slurm` or `bash run.sh H`): it resumes from `out/state.json`
(the log says `RESUME round R stage S`). **Note:** on resume, `--hours` counts again from the restart, so
use the time that is actually left before the deadline. If the log already ends with `DONE`, do not rerun.

## Step 4: bring the results back

When `out/log.txt` ends with `DONE`:

```bash
mkdir -p results
cp out/final.json out/v4t.pt out/log.txt out/state.json results/
git add results
git commit -m "Traffic search results"
git push
```

(Only `results/` is committed; `out/` stays ignored.)

## Step 5: report back (short)

Please report:
1. The `DONE: switched [...]` line.
2. For each switched track, its `final settings ahead of v4m in X of N` line.
3. Number of rounds done, cpu-s per race, number of workers, and any errors or resumes.
4. Confirmation that `results/` was pushed (commit hash).

## Files

| File | What |
|---|---|
| `traffic_search.py` | the search (stage 1 / stage 2 per round, final check, writes `out/`) |
| `stk_actor/` | the agent code, identical to the deployed v4m |
| `v4m.pt` | the deployed v4m checkpoint (network + per-track settings table) |
| `setup.sh` | one-time install + smoke test |
| `run.sh` | start in the background without SLURM: `bash run.sh HOURS` |
| `job.slurm` | SLURM job (edit the header for your cluster) |
