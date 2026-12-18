"""Merge the per-node track-split runs (out_A..out_D) into one final.json + v4t.pt.

Does exactly what traffic_search.py's final() does for its own tracks, but over the union of the
split folders. Each track was searched and final-checked independently, so this is equivalent to one run.
usage (inside the container): .venv/bin/python split/merge.py out_A out_B out_C out_D --dest results
"""
import argparse
import copy
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from traffic_search import CK, TRACKS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("outs", nargs="+")
p.add_argument("--dest", default="results")
a = p.parse_args()

final = {}
for d in a.outs:
    f = json.load(open(os.path.join(d, "final.json")))
    for t, v in f.items():
        assert t not in final, f"track {t} appears in two folders"
        final[t] = v
missing = sorted(set(TRACKS) - set(final))
assert not missing, f"tracks missing: {missing}"

ck = torch.load(CK, map_location="cpu", weights_only=False)
new = copy.deepcopy(ck)
for t, f in final.items():
    if f["switch"]:
        new["extra"]["pilot_tracks"][t]["settings"] = f["settings"]
new["extra"]["traffic_search"] = {t: f["rate_vs_v4m"] for t, f in final.items() if f["switch"]}

os.makedirs(a.dest, exist_ok=True)
json.dump({t: final[t] for t in TRACKS}, open(os.path.join(a.dest, "final.json"), "w"), indent=1)
torch.save(new, os.path.join(a.dest, "v4t.pt"))
print(f"DONE: switched {[t for t in TRACKS if final[t]['switch']]} -> {a.dest}/v4t.pt, {a.dest}/final.json")
