"""Train SAC (Stable-Baselines3) on the Bag-of-Views environment with the paper's hyperparameters (Table I).

Paper Table I: batch 8, lr 5e-4, alpha 0.2, target update interval 20, replay 1e6, tau 0.01, gamma 0.99.
Changes for our compute: replay buffer 2e4 (image observations; 1e6 does not fit in RAM on our machine),
CNN feature extractor from SB3 instead of the paper's 3D-conv network.
"""
import argparse
import csv
import os
import time

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from bov_env import BagOfViewsEnv

HERE = os.path.dirname(os.path.abspath(__file__))


class EpisodeLogger(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["episode", "timesteps", "wall_s", "return_shifted", "return_paper", "final_coverage"])
        self.ep, self.ret, self.pret, self.t0 = 0, 0.0, 0.0, time.time()

    def _on_step(self):
        info = self.locals["infos"][0]
        self.ret += float(self.locals["rewards"][0])
        self.pret += float(info.get("paper_reward", 0.0))
        if self.locals["dones"][0]:
            self.ep += 1
            self.w.writerow([self.ep, self.num_timesteps, round(time.time() - self.t0, 1), round(self.ret, 3),
                             round(self.pret, 3), round(info["coverage"], 4)])
            self.f.flush()
            print(f"ep {self.ep:4d}  t={self.num_timesteps:5d}  return={self.ret:7.2f}  paper_return={self.pret:8.2f}  "
                  f"coverage={info['coverage']:.3f}", flush=True)
            self.ret, self.pret = 0.0, 0.0
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="sac_s0")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ent", default="0.2")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--tau_hist", type=int, default=5)    # M4: frames/poses in the state (paper 5)
    ap.add_argument("--words", type=int, default=30)      # M4: visual words per view
    a = ap.parse_args()
    out = os.path.join(HERE, "results", a.tag)
    os.makedirs(out, exist_ok=True)
    env = Monitor(BagOfViewsEnv(seed=a.seed, tau=a.tau_hist, n_words=a.words))
    ent = a.ent if a.ent == "auto" else float(a.ent)
    model = SAC("MultiInputPolicy", env, learning_rate=a.lr, buffer_size=20_000, learning_starts=240,
                batch_size=a.batch, tau=0.01, gamma=a.gamma, ent_coef=ent, target_update_interval=20,
                train_freq=1, gradient_steps=1, seed=a.seed, verbose=0, device="cpu")
    print(model.policy, flush=True)
    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=[EpisodeLogger(os.path.join(out, "episodes.csv")),
                                                   CheckpointCallback(1000, out, name_prefix="ckpt")])
    model.save(os.path.join(out, "final"))
    print(f"done: {a.steps} steps in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
