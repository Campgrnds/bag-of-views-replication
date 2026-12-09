"""Paper baseline with VPT's own code: HemisphereScan (289 views) + TSDF fusion.

Outputs (bov/results/):
  fullscan.npz        poses, depth maps, small frames of the hemisphere scan
  visible_mask.npy    which ground-truth house points are observable at all (coverage denominator)
  fullscan_recon.ply  TSDF mesh from VPT's TSDF3DReconstructor
  fullscan_metrics.json
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "vpt"))
from scanning_plans.plans import HemisphereScan  # noqa: E402  (VPT code)
from tsdf_fusion_python.tsdf_reconstructor import TSDF3DReconstructor  # noqa: E402  (VPT code)

from bov_env import CENTER, backproject, sample_house_surface  # noqa: E402
from renderer import BpyUAVCamera  # noqa: E402

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)


def main():
    cam = BpyUAVCamera()
    gt = sample_house_surface(20000)
    np.save(os.path.join(OUT, "gt_points.npy"), gt)
    t0 = time.time()
    plan = HemisphereScan(side_overlap=0.7, end_overlap=0.8, radius=3.4, center=list(CENTER), uav_camera=cam)
    rgbs, depths, poses = plan.start()
    dt = time.time() - t0
    print(f"VPT HemisphereScan: {len(poses)} views rendered in {dt:.0f} s ({dt / len(poses):.2f} s/view)", flush=True)

    tree = cKDTree(gt)
    seen = np.zeros(len(gt), bool)
    for d, p in zip(depths, poses):
        pts = backproject(d, cam.k, p)
        pts = pts[pts[:, 2] > 0.01]
        for idx in tree.query_ball_point(pts, 0.02):
            seen[idx] = True
    np.save(os.path.join(OUT, "visible_mask.npy"), seen)
    print(f"observable house surface: {seen.mean() * 100:.1f}% of sampled points", flush=True)

    small = np.stack([cv2.resize(cv2.cvtColor(r, cv2.COLOR_RGB2GRAY), (64, 64)) for r in rgbs])
    np.savez_compressed(os.path.join(OUT, "fullscan.npz"), poses=np.array(poses), small=small,
                        depth=np.stack(depths).astype(np.float16))
    for i in (0, len(rgbs) // 3, 2 * len(rgbs) // 3, len(rgbs) - 1):
        cv2.imwrite(os.path.join(OUT, f"fullscan_view_{i:03d}.png"), cv2.cvtColor(rgbs[i], cv2.COLOR_RGB2BGR))

    # ---- VPT TSDF reconstruction (CPU) ----
    # Off by default: VPT sizes this volume from the camera frustums (~61 M voxels, very slow on CPU).
    # Use `python tsdf_eval.py fullscan` instead, which clamps the volume to the house.
    if "--tsdf" not in sys.argv:
        print("skipping unclamped TSDF here; run: python tsdf_eval.py fullscan", flush=True)
        return
    t1 = time.time()
    bgr = [cv2.cvtColor(r, cv2.COLOR_RGB2BGR) for r in rgbs]
    dm = [d.copy() for d in depths]
    for d in dm:
        d[d > 20] = 1e10
    recon = TSDF3DReconstructor(cam.k, 0.02, bgr, dm, 1e10, [list(p) for p in poses], "XYZ",
                                os.path.join(HERE, "..", "vpt"))
    recon.reconstruct()
    recon.save_mesh(os.path.join(OUT, "fullscan_recon.ply"))
    verts = recon.get_mesh()[0]
    house = verts[verts[:, 2] > 0.03]
    gt_vis = gt[seen]
    d_r2g = cKDTree(gt_vis).query(house)[0]
    d_g2r = cKDTree(house).query(gt_vis)[0]
    m = {
        "views": len(poses),
        "render_s_per_view": dt / len(poses),
        "observable_fraction": float(seen.mean()),
        "tsdf_voxel": 0.02,
        "tsdf_seconds": time.time() - t1,
        "chamfer": float((d_r2g.mean() + d_g2r.mean()) / 2),
        "hausdorff": float(max(d_r2g.max(), d_g2r.max())),
        "recon_vertices": int(len(verts)),
    }
    json.dump(m, open(os.path.join(OUT, "fullscan_metrics.json"), "w"), indent=2)
    print("TSDF metrics:", m, flush=True)


if __name__ == "__main__":
    main()
