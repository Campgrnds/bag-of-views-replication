"""Reconstruction quality as views are added (milestone 3 figure).
  python recon_progress.py <eval json in results/> <method> <tag>
Writes results/recon_progress.json and results/fig_recon_progress_<tag>.png
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEPS = [3, 6, 12]


def main():
    # Imports live inside main(): on macOS, VPT's TSDF fusion starts worker processes with "spawn", which
    # re-runs this file in each worker. Top-level Blender imports would then fail there with "No module named _bpy".
    from renderer import BpyUAVCamera, look_at_pose
    from bov_env import CENTER, sph_to_cart
    from tsdf_eval import R, reconstruct, score
    js, method, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    res = json.load(open(os.path.join(R, js)))[method]
    locs, curve = res["locs"][0], res["curves"][0]
    gt = np.load(os.path.join(R, "gt_points.npy"))
    vis = np.load(os.path.join(R, "visible_mask.npy"))
    cam = BpyUAVCamera()
    rgbs, depths, poses = [], [], []
    for (r, phi, th) in locs:
        p = look_at_pose(*sph_to_cart(r, phi, th), center=CENTER)
        rgb, d, _ = cam.capture(p)
        rgbs.append(rgb); depths.append(d); poses.append(p)

    out_path = os.path.join(R, "recon_progress.json")
    allm = json.load(open(out_path)) if os.path.exists(out_path) else {}
    fig = plt.figure(figsize=(13, 4.4))
    for i, n in enumerate(STEPS):
        k = n + 1
        verts, dt = reconstruct(rgbs[:k], depths[:k], poses[:k], cam.k, f"{tag}_{n}views")
        m = score(verts, gt, vis)
        m.update(chosen_views=n, images=k, coverage=float(curve[n]), seconds=round(dt, 1))
        allm[f"{tag}_{n}"] = m
        print(f"{tag} {n:2d} chosen views: coverage {m['coverage']:.3f}  chamfer {m['chamfer_cm']:.2f}  "
              f"hausdorff {m['hausdorff_cm']:.2f}", flush=True)
        h = verts[verts[:, 2] > 0.03]
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.scatter(h[:, 0], h[:, 1], h[:, 2], s=0.05, c=h[:, 2], cmap="viridis")
        ax.view_init(elev=28, azim=-60)
        ax.set_box_aspect((2, 1.6, 1.25)); ax.set_axis_off()
        ax.set_title(f"{n} chosen views (+1 start)\ncoverage {m['coverage']*100:.1f}%  "
                     f"Chamfer {m['chamfer_cm']:.2f}  Hausdorff {m['hausdorff_cm']:.2f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(R, f"fig_recon_progress_{tag}.png"), dpi=150)
    json.dump(allm, open(out_path, "w"), indent=2)


if __name__ == "__main__":
    main()
