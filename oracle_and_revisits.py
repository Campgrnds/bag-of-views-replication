"""Two analyses from saved results (no rendering), used in the final report.

1. Best fixed 13-view set: from the 289-view hemisphere scan, greedily pick the views (within the agent's
   elevation range, 10-70 deg) that add the most visible surface. This plan knows the house in advance.
2. Repeated views: per episode, how many chosen views lie within 0.25 scene units of an earlier view.
  python oracle_and_revisits.py
"""
import json
import math
import os

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def oracle(k=13):
    d = np.load(os.path.join(R, "fullscan.npz"))
    poses, depth = d["poses"], d["depth"].astype(np.float32)
    gt, vis = np.load(os.path.join(R, "gt_points.npy")), np.load(os.path.join(R, "visible_mask.npy"))
    fx, cx, cy = 50 * 300 / 36, 150, 100
    masks = []
    for i in range(len(poses)):
        D = depth[i][::2, ::2]
        v, u = np.mgrid[0:200:2, 0:300:2]
        m = (D > 0) & (D < 20)
        cam = np.stack([(u[m] - cx) / fx * D[m], -(v[m] - cy) / fx * D[m], -D[m]])
        pts = (Rot.from_euler("xyz", poses[i, 3:6]).as_matrix() @ cam).T + poses[i, :3]
        dist, _ = cKDTree(pts).query(gt, distance_upper_bound=0.02)
        masks.append(np.isfinite(dist)[vis])
    masks = np.array(masks)
    print(f"all 289 views cover {masks.any(0).mean():.4f} of the visible surface")
    c = np.array([0, 0, 0.3])
    el = np.degrees(np.arcsin((poses[:, 2] - c[2]) / np.linalg.norm(poses[:, :3] - c, axis=1)))
    pool = [i for i in range(len(poses)) if 10 <= el[i] <= 70]
    seen, chosen = np.zeros(masks.shape[1], bool), []
    for n in range(k):
        best = max((i for i in pool if i not in chosen), key=lambda i: (seen | masks[i]).sum())
        chosen.append(best)
        seen |= masks[best]
        print(f"best fixed set, {n + 1:2d} views: coverage {seen.mean():.3f}")


def revisits(thr=0.25):
    def cart(r, p, t):
        return np.array([r * math.cos(t) * math.cos(p), r * math.cos(t) * math.sin(p), r * math.sin(t)])
    for f, m in [("eval_mac_s1.json", "sac_stoch"), ("eval_mac_s1.json", "sac"), ("eval_m3_b64.json", "sac"),
                 ("eval_mac_base.json", "random"), ("eval_mac_base.json", "orbit")]:
        eps = json.load(open(os.path.join(R, f)))[m]["locs"]
        n = [sum(min(np.linalg.norm(P[k] - P[j]) for j in range(k)) < thr for k in range(1, len(P)))
             for P in ([cart(*l) for l in ep] for ep in eps)]
        print(f"{f} {m}: {np.mean(n):.1f} repeated views per episode")


if __name__ == "__main__":
    oracle()
    revisits()
