"""Traffic search: per-track drift / nitro / racing-line settings, scored IN THE SAME RACE against the
current settings (the "incumbent"), with 2 game bots (difficulty 2, 4 karts, 1 lap: like ML-Arena).

Why: settings tuned with the kart alone were faster alone but mostly NOT better in races with other karts.
Here the score is directly "how often does the candidate finish ahead of the incumbent in the same race".

One round = for every track:
  stage 1: K candidates (small random changes of the incumbent), R1 races each against the incumbent
  stage 2: the best M candidates of stage 1 race R2 FRESH races against the incumbent
  accept the best stage-2 candidate if it is ahead in >= ACCEPT of those R2 races (it becomes the incumbent)
Rounds repeat until the time budget is almost used. Then the final check: every track whose settings changed
races its final settings against the ORIGINAL v4m settings on RF fresh races; the change is kept only if it
is ahead in >= KEEP of them. Output: out/final.json, out/v4t.pt (= v4m with the kept per-track settings).

The candidate and the incumbent swap kart slots every other race. State is saved after every stage, so
running the same command again resumes where it stopped.

usage: python traffic_search.py --hours 8            (all cores; see --help)
quick test: python traffic_search.py --hours 0.2 --tracks lighthouse --k 2 --r1 4 --r2 4 --rf 8 --out out_test
"""
import argparse
import copy
import json
import math
import os
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CK = os.path.join(HERE, "v4m.pt")
TRACKS = ["abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing", "fortmagma",
          "gran_paradiso_island", "hacienda", "lighthouse", "olivermath", "ravenbridge_mansion", "sandtrack",
          "scotland", "snowmountain", "snowtuxpeak", "volcano_island", "zengarden"]
# name: (low, high, is_int) -- same search space as the v4 search
SPACE = {
    "pilot_start": (0.2, 1.0, False), "pilot_release": (0.05, 0.7, False),
    "pilot_min_hold": (10, 25, True), "pilot_max_hold": (25, 140, True),
    "pilot_look": (4.0, 22.0, False), "pilot_look_per_speed": (0.2, 1.2, False),
    "pilot_min_speed": (8.0, 20.0, False), "pilot_edge": (0.3, 1.0, False),
    "pilot_far_scale": (1.2, 3.5, False), "pilot_far_frac": (0.0, 1.0, False),
    "pilot_off_start": (0.2, 1.0, False), "pilot_residual": (0.0, 0.8, False),
    "nitro_curv": (0.05, 0.6, False), "nitro_min_speed": (0.0, 20.0, False), "zipper_curv": (0.05, 0.8, False),
    "line_mix": (0.0, 0.8, False), "line_look": (3.0, 25.0, False), "line_inside": (0.0, 1.0, False),
}
NAMES = list(SPACE)
_ENV = None


def to_params(x):
    out = {}
    for k, xi in zip(NAMES, x):
        lo, hi, is_int = SPACE[k]
        v = lo + float(np.clip(xi, 0, 1)) * (hi - lo)
        out[k] = int(round(v)) if is_int else round(v, 4)
    return out


def to_x(p):
    return [float(np.clip((float(p[k]) - SPACE[k][0]) / (SPACE[k][1] - SPACE[k][0]), 0, 1)) for k in NAMES]


def v4m_settings():
    """v4m's full settings for each track (defaults + the track's own entries)."""
    from stk_actor.policy import Controller
    c = Controller(checkpoint=CK, item_mode="attack", min_acc=1.0)
    out = {}
    for t, entry in c.track_table.items():
        full = {**c.pilot_defaults, **entry["settings"]}
        out[t] = {k: (int(full[k]) if SPACE[k][2] else round(float(full[k]), 4)) for k in NAMES}
    return out


def _race(job):
    """one race: candidate settings vs incumbent settings + 2 bots. Returns 1 if the candidate is ahead."""
    track, seed, p_cand, p_inc, cand_slot = job
    global _ENV
    from pystk2_gymnasium import AgentSpec
    from pystk2_gymnasium.envs import STKRaceMultiEnv
    from stk_actor.policy import Controller
    if _ENV is None:
        _ENV = STKRaceMultiEnv(agents=[AgentSpec(name="a"), AgentSpec(name="b")], use_subprocess=False,
                               num_kart=4, difficulty=2, laps=1, max_paths=20)
    env = _ENV
    env.default_track = track

    def make(p):  # exactly like on the platform (pystk_actor.py), with the given settings for this track
        c = Controller(checkpoint=CK, item_mode="attack", min_acc=1.0)
        c.track_table = {}
        c.pilot_defaults = {**c.pilot_defaults, **p}
        return c

    ctrls = {"0": make(p_cand), "1": make(p_inc)} if cand_slot == 0 else {"0": make(p_inc), "1": make(p_cand)}
    ck, ik = ("0", "1") if cand_slot == 0 else ("1", "0")
    try:
        obs, _ = env.reset(seed=seed)
        for c in ctrls.values():
            c.reset()
        done, t_fin, pos, first = {"0": False, "1": False}, {}, {}, None
        for steps in range(1, 3001):
            obs, _, _, _, info = env.step({k: c.act_pystk(obs[k]) for k, c in ctrls.items()})
            for k in ctrls:
                pos[k] = int(info["infos"][k]["position"])
                if info["terminated"][k] and not done[k]:
                    done[k] = True
                    t_fin[k] = steps * 0.1
            if all(done.values()):
                break
            if first is None and any(kt.has_finished_race for kt in env.world.karts):
                first = steps
            if first is not None and steps - first >= 600:
                break
        return {"ahead": int(pos[ck] < pos[ik]), "t_c": t_fin.get(ck), "t_i": t_fin.get(ik)}
    except Exception as e:  # a crashed race counts for nobody
        return {"ahead": None, "error": repr(e)}


class Search:
    def __init__(self, args):
        self.a = args
        os.makedirs(args.out, exist_ok=True)
        self.state_path = os.path.join(args.out, "state.json")
        self.log_path = os.path.join(args.out, "log.txt")
        if os.path.exists(self.state_path):
            self.s = json.load(open(self.state_path))
            self.log(f"RESUME round {self.s['round']} stage {self.s['stage']}")
        else:
            orig = v4m_settings()
            self.s = {"round": 0, "stage": 1, "next_seed": args.seed0, "race_cpu_s": None,
                      "orig": {t: orig[t] for t in args.tracks},
                      "tracks": {t: {"inc": orig[t], "sigma": args.sigma, "fails": 0, "accepted": []}
                                 for t in args.tracks},
                      "pending": None, "final": None}
            self.save()
            self.log(f"START tracks={args.tracks} k={args.k} r1={args.r1} m={args.m} r2={args.r2} rf={args.rf} "
                     f"accept>={args.accept} keep>={args.keep} workers={args.workers} hours={args.hours}")
        self.rng = np.random.default_rng(args.seed0 + 7919 * self.s["round"] + self.s["stage"])

    def log(self, msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def save(self):
        tmp = self.state_path + ".tmp"
        json.dump(self.s, open(tmp, "w"), indent=1)
        os.replace(tmp, self.state_path)

    def seeds(self, n):
        s0 = self.s["next_seed"]
        self.s["next_seed"] += n
        return list(range(s0, s0 + n))

    def run_matches(self, pool, matches):
        """matches: list of (key, track, p_cand, p_inc, n_races). Returns {key: [results]}"""
        jobs, keys = [], []
        for key, track, pc, pi, n in matches:
            for i, sd in enumerate(self.seeds(n)):
                jobs.append((track, sd, pc, pi, i % 2))
                keys.append(key)
        t0 = time.time()
        res = pool.map(_race, jobs, chunksize=1)
        dt = time.time() - t0
        if jobs:
            self.s["race_cpu_s"] = dt * self.a.workers / len(jobs)
        out = {}
        for k, r in zip(keys, res):
            out.setdefault(k, []).append(r)
        errors = sum(r.get("ahead") is None for r in res)
        self.log(f"  {len(jobs)} races in {dt / 60:.1f} min ({self.s['race_cpu_s']:.2f} cpu-s per race, {errors} errors)")
        return out

    @staticmethod
    def rate(rs):
        v = [r["ahead"] for r in rs if r.get("ahead") is not None]
        return (float(np.mean(v)) if v else 0.0), len(v)

    def round_cost(self):
        a = self.a
        return len(a.tracks) * (a.k * a.r1 + a.m * a.r2)

    def time_left(self):
        return self.a.hours * 3600 - (time.time() - self.t_start)

    def one_round(self, pool):
        a, s = self.a, self.s
        if s["stage"] == 1:
            self.log(f"ROUND {s['round']} stage 1")
            cands = {}
            for t in a.tracks:
                st = s["tracks"][t]
                x0 = np.array(to_x(st["inc"]))
                cands[t] = [to_params(np.clip(x0 + st["sigma"] * self.rng.standard_normal(len(NAMES)), 0, 1))
                            for _ in range(a.k)]
            res = self.run_matches(pool, [((t, j), t, cands[t][j], s["tracks"][t]["inc"], a.r1)
                                          for t in a.tracks for j in range(a.k)])
            pending = {}
            for t in a.tracks:
                sc = []
                for j in range(a.k):
                    r = res[(t, j)]
                    rate, _ = self.rate(r)
                    ratio = np.mean([(x["t_c"] or 300.0) / (x["t_i"] or 300.0) for x in r if x.get("ahead") is not None] or [1.0])
                    sc.append((rate, -ratio, j))
                best = sorted(sc, reverse=True)[:a.m]
                pending[t] = [{"p": cands[t][j], "r1": rate} for rate, _, j in best]
            s["pending"], s["stage"] = pending, 2
            self.save()
        if s["stage"] == 2:
            self.log(f"ROUND {s['round']} stage 2")
            pend = s["pending"]
            res = self.run_matches(pool, [((t, j), t, c["p"], s["tracks"][t]["inc"], a.r2)
                                          for t in a.tracks for j, c in enumerate(pend[t])])
            for t in a.tracks:
                st = s["tracks"][t]
                rates = [(self.rate(res[(t, j)]), j) for j in range(len(pend[t]))]
                (best_rate, n), j = max(rates)
                if best_rate >= a.accept and n >= 0.9 * a.r2:
                    st["inc"] = pend[t][j]["p"]
                    st["fails"] = 0
                    st["accepted"].append({"round": s["round"], "rate": best_rate, "n": n})
                    msg = "ACCEPT"
                else:
                    st["fails"] += 1
                    if st["fails"] >= 2:
                        st["sigma"] = max(a.sigma_min, st["sigma"] * 0.7)
                        st["fails"] = 0
                    msg = "keep"
                self.log(f"  {t:22s} stage1 {pend[t][j]['r1']:.2f} -> stage2 {best_rate:.3f} over {n}: {msg}"
                         f"  (sigma {st['sigma']:.3f}, accepted so far {len(st['accepted'])})")
            s["pending"], s["stage"], s["round"] = None, 1, s["round"] + 1
            self.save()

    def final(self, pool):
        a, s = self.a, self.s
        changed = [t for t in a.tracks if s["tracks"][t]["accepted"]]
        self.log(f"FINAL CHECK vs original v4m on {a.rf} fresh races: {changed}")
        res = self.run_matches(pool, [(t, t, s["tracks"][t]["inc"], s["orig"][t], a.rf) for t in changed])
        final = {}
        for t in a.tracks:
            if t in changed:
                rate, n = self.rate(res[t])
                keep = rate >= a.keep and n >= 0.9 * a.rf
                final[t] = {"switch": bool(keep), "rate_vs_v4m": rate, "n": n,
                            "settings": s["tracks"][t]["inc"] if keep else s["orig"][t]}
                self.log(f"  {t:22s} final settings ahead of v4m in {rate:.3f} of {n}: {'SWITCH' if keep else 'keep v4m'}")
            else:
                final[t] = {"switch": False, "rate_vs_v4m": None, "n": 0, "settings": s["orig"][t]}
        s["final"] = final
        self.save()
        json.dump(final, open(os.path.join(a.out, "final.json"), "w"), indent=1)
        import torch
        ck = torch.load(CK, map_location="cpu", weights_only=False)
        new = copy.deepcopy(ck)
        for t, f in final.items():
            if f["switch"]:
                new["extra"]["pilot_tracks"][t]["settings"] = f["settings"]
        new["extra"]["traffic_search"] = {t: f["rate_vs_v4m"] for t, f in final.items() if f["switch"]}
        torch.save(new, os.path.join(a.out, "v4t.pt"))
        self.log(f"DONE: switched {[t for t, f in final.items() if f['switch']]} -> {a.out}/v4t.pt, {a.out}/final.json")

    def run(self):
        self.t_start = time.time()
        ctx = get_context("spawn")
        with ctx.Pool(self.a.workers) as pool:
            if self.s["final"] is None:
                while True:
                    per = self.s["race_cpu_s"] or 3.0
                    n_changed_max = len(self.a.tracks)
                    final_s = n_changed_max * self.a.rf * per / self.a.workers
                    stage_s = (self.a.k * self.a.r1 if self.s["stage"] == 1 else 0) * len(self.a.tracks) * per / self.a.workers \
                        + self.a.m * self.a.r2 * len(self.a.tracks) * per / self.a.workers
                    if self.s["round"] >= self.a.max_rounds or self.time_left() < final_s + stage_s:
                        self.log(f"stop searching: round {self.s['round']}, {self.time_left() / 3600:.2f} h left, "
                                 f"next round needs ~{stage_s / 3600:.2f} h + final ~{final_s / 3600:.2f} h")
                        break
                    self.one_round(pool)
                self.final(pool)
            else:
                self.log("already finished; see final.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 4
    p.add_argument("--hours", type=float, default=8.0, help="total time budget (search + final check)")
    p.add_argument("--workers", type=int, default=max(1, cores - 1), help=f"parallel races (default: cores-1 = {max(1, cores - 1)})")
    p.add_argument("--tracks", default=",".join(TRACKS))
    p.add_argument("--k", type=int, default=8, help="candidates per track per round")
    p.add_argument("--r1", type=int, default=40, help="stage-1 races per candidate")
    p.add_argument("--m", type=int, default=2, help="candidates per track going to stage 2")
    p.add_argument("--r2", type=int, default=300, help="stage-2 fresh races per candidate")
    p.add_argument("--accept", type=float, default=0.55, help="stage-2 'ahead' share needed to accept")
    p.add_argument("--rf", type=int, default=800, help="final-check races per changed track (vs original v4m)")
    p.add_argument("--keep", type=float, default=0.535, help="final 'ahead' share needed to keep a change")
    p.add_argument("--sigma", type=float, default=0.10, help="step size (fraction of each setting's range)")
    p.add_argument("--sigma-min", type=float, default=0.03)
    p.add_argument("--max-rounds", type=int, default=1000)
    p.add_argument("--seed0", type=int, default=500000)
    p.add_argument("--out", default=os.path.join(HERE, "out"))
    a = p.parse_args()
    a.tracks = a.tracks.split(",")
    assert all(t in TRACKS for t in a.tracks), a.tracks
    Search(a).run()


if __name__ == "__main__":
    main()
