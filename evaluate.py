"""Compare policies at the same view budget (12 views after the start view).

  random  : uniform random next location (the Module 8 minimum bar)
  orbit   : fixed circular orbit, 12 evenly spaced azimuths (R = 3.4, elevation 30 deg), like VPT's CircularScan
  sac     : trained SAC policy (deterministic actions)
Each method starts from the same 10 start azimuths. Logs coverage after every view and the paper's return.
"""
import argparse
import json
import math
import os

import numpy as np

from bov_env import BagOfViewsEnv, TH_RANGE, R_RANGE

HERE = os.path.dirname(os.path.abspath(__file__))
STARTS = [2 * math.pi * i / 10 for i in range(10)]


def orbit_action(phi):
    a1 = phi / math.pi - 1
    a0 = 2 * (3.4 - R_RANGE[0]) / (R_RANGE[1] - R_RANGE[0]) - 1
    a2 = 2 * (math.radians(30) - TH_RANGE[0]) / (TH_RANGE[1] - TH_RANGE[0]) - 1
    return np.array([a0, ((a1 + 1) % 2) - 1, a2], np.float32)


def run(env, method, model=None, n_eps=10, seed=0):
    rng = np.random.default_rng(seed)
    curves, rets, locs_all = [], [], []
    for e in range(n_eps):
        phi0 = STARTS[e]
        obs, info = env.reset(options={"start": (3.4, phi0, math.radians(30))})
        cov, ret, locs = [info["coverage"]], 0.0, [info["loc"]]
        for t in range(env.horizon):
            if method == "random":
                a = rng.uniform(-1, 1, 3).astype(np.float32)
            elif method == "orbit":
                a = orbit_action((phi0 + 2 * math.pi * (t + 1) / (env.horizon + 1)) % (2 * math.pi))
            elif method == "sac_stoch":
                a, _ = model.predict(obs, deterministic=False)
            else:
                a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            cov.append(info["coverage"]); ret += info["paper_reward"]; locs.append(tuple(float(x) for x in info["loc"]))
        curves.append(cov); rets.append(ret); locs_all.append(locs)
        print(f"{method:7s} ep{e}  final coverage {cov[-1]:.3f}  paper return {ret:8.2f}", flush=True)
    return {"curves": curves, "returns": rets, "locs": locs_all}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="random,orbit")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="eval_baselines.json")
    ap.add_argument("--tau_hist", type=int, default=5)    # M4: must match the trained model
    ap.add_argument("--words", type=int, default=30)
    a = ap.parse_args()
    env = BagOfViewsEnv(tau=a.tau_hist, n_words=a.words)
    print(f"lighting x{os.environ.get('BOV_LIGHT', '1.0')}, tau_hist {a.tau_hist}, words {a.words}", flush=True)
    model = None
    if a.model:
        from stable_baselines3 import SAC
        model = SAC.load(a.model, device="cpu")
    res = {}
    for m in a.methods.split(","):
        res[m] = run(env, m, model)
        c = np.array(res[m]["curves"])
        print(f"== {m}: final coverage {c[:, -1].mean():.3f} +/- {c[:, -1].std():.3f}, "
              f"paper return {np.mean(res[m]['returns']):.2f}", flush=True)
    json.dump(res, open(os.path.join(HERE, "results", a.out), "w"))


if __name__ == "__main__":
    main()
