"""Reconstruct with VPT's TSDF3DReconstructor and score against the ground-truth surface.

Depth pixels outside the house region are marked invalid so the TSDF volume stays small enough for CPU.
  python tsdf_eval.py fullscan            -> 289-view hemisphere scan (paper's baseline)
  python tsdf_eval.py episode <method>    -> one 13-view episode from eval_all.json (ep 0)
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "vpt"))
from tsdf_fusion_python.tsdf_reconstructor import TSDF3DReconstructor  # noqa: E402  (VPT code)
import tsdf_fusion_python.fusion as _fusion  # noqa: E402  (VPT code)

# VPT sizes the voxel volume from each camera frustum, which includes the camera itself (~7 m box).
# Clamp the frustum points to the house region so the volume fits in CPU memory/time.
_orig_frustum = _fusion.get_view_frustum
BOX = np.array([[-1.0, 1.0], [-0.8, 0.8], [-0.05, 1.2]])


def _clamped_frustum(depth_im, cam_intr, cam_pose):
    pts = _orig_frustum(depth_im, cam_intr, cam_pose)
    return np.clip(pts, BOX[:, :1], BOX[:, 1:])


_fusion.get_view_frustum = _clamped_frustum

from bov_env import CENTER, backproject, sph_to_cart  # noqa: E402
from renderer import BpyUAVCamera, look_at_pose  # noqa: E402

R = os.path.join(HERE, "results")
K = BpyUAVCamera.__new__(BpyUAVCamera)


def crop_depth(depth, k, pose):
    d = depth.astype(np.float32).copy()
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    valid = d < 20
    from scipy.spatial.transform import Rotation as Rot
    x = (u - k[0, 2]) / k[0, 0] * d
    y = -(v - k[1, 2]) / k[1, 1] * d
    pc = np.stack([x, y, -d], -1) @ Rot.from_euler("xyz", pose[3:6]).as_matrix().T + np.asarray(pose[:3])
    inside = (np.abs(pc[..., 0]) < 1.0) & (np.abs(pc[..., 1]) < 0.8) & (pc[..., 2] > -0.05) & (pc[..., 2] < 1.2)
    d[~(valid & inside)] = 1e10
    return d


def score(verts, gt, vis):
    house = verts[verts[:, 2] > 0.03]
    g = gt[vis]
    d1 = cKDTree(g).query(house)[0]
    d2 = cKDTree(house).query(g)[0]
    return {"chamfer_cm": float((d1.mean() + d2.mean()) / 2 * 100), "hausdorff_cm": float(max(d1.max(), d2.max()) * 100)}


def reconstruct(rgbs, depths, poses, k, name, voxel=0.01):
    t = time.time()
    bgr = [cv2.cvtColor(r, cv2.COLOR_RGB2BGR) if r is not None else np.zeros(depths[0].shape + (3,), np.uint8)
           for r in rgbs]
    dm = [crop_depth(d, k, p) for d, p in zip(depths, poses)]
    rec = TSDF3DReconstructor(k, voxel, bgr, dm, 1e10, [list(p) for p in poses], "XYZ", os.path.join(HERE, "..", "vpt"))
    rec.reconstruct()
    rec.save_mesh(os.path.join(R, f"recon_{name}.ply"))
    verts = rec.get_mesh()[0]
    return verts, time.time() - t


def main():
    gt = np.load(os.path.join(R, "gt_points.npy"))
    vis = np.load(os.path.join(R, "visible_mask.npy"))
    out_path = os.path.join(R, "tsdf_metrics.json")
    metrics = json.load(open(out_path)) if os.path.exists(out_path) else {}
    mode = sys.argv[1]
    if mode == "fullscan":
        z = np.load(os.path.join(R, "fullscan.npz"))
        poses, depths = list(z["poses"]), list(z["depth"])
        cam = BpyUAVCamera()
        verts, dt = reconstruct([None] * len(poses), depths, poses, cam.k, "fullscan")
        m = score(verts, gt, vis); m.update(views=len(poses), seconds=round(dt, 1))
        metrics["fullscan_289"] = m
    else:
        method = sys.argv[2]
        allres = json.load(open(os.path.join(R, "eval_all.json")))
        allres.update(json.load(open(os.path.join(R, "eval_stoch.json"))))
        res = allres[method]
        cam = BpyUAVCamera()
        rgbs, depths, poses = [], [], []
        for (Rr, phi, th) in res["locs"][0]:
            p = look_at_pose(*sph_to_cart(Rr, phi, th), center=CENTER)
            rgb, d, k = cam.capture(p)
            rgbs.append(rgb); depths.append(d); poses.append(p)
        verts, dt = reconstruct(rgbs, depths, poses, cam.k, f"{method}_ep0")
        m = score(verts, gt, vis); m.update(views=len(poses), seconds=round(dt, 1),
                                            coverage=res["curves"][0][-1])
        metrics[f"{method}_ep0"] = m
    print(mode, m, flush=True)
    json.dump(metrics, open(out_path, "w"), indent=2)


if __name__ == "__main__":
    main()
