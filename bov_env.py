"""Bag-of-Views next-best-view environment (Hatami Gazani et al., RA-L 2023), rebuilt from the paper.

MDP (paper, Sec. III):
  state   s_t = {T_{t-tau:t}, obs_{t-tau:t}}: normalized camera locations (R, phi, theta)
          and downsampled grayscale frames of the last tau views (tau = 5, as in Fig. 4)
  action  a_t in [-1, 1]^3, rescaled to the allowed ranges of (R, phi, theta) = next camera location
  reward  r_{t+1} = dist(nu_{T_{t+1}}, nu_{T_t}) - 1
          dist = sum_i (1 - 2 cos(nu_{t+1}(i), nu_t(k*)))  over the visual words i of the new view,
          k* = most similar word in the bag collected so far; -1 = constant cost per view
  words   SIFT (128-d) descriptors, k-means into n_words visual words per view
  gamma   0.99
  episode the paper ends after one pass around the target; we use a fixed budget of H views so
          every method is compared at the same number of views.
"""
import math
import os
import sys

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(__file__))
from renderer import BpyUAVCamera, look_at_pose  # noqa: E402

CENTER = np.array([0.0, 0.0, 0.3])
R_RANGE = (2.8, 4.0)                                     # radial distance (scene units, house ~1.4 wide)
TH_RANGE = (math.radians(10), math.radians(70))          # elevation above the horizon


def sph_to_cart(R, phi, th):
    return CENTER + np.array([R * math.cos(th) * math.cos(phi), R * math.cos(th) * math.sin(phi), R * math.sin(th)])


def backproject(depth, k, pose, max_depth=20.0, stride=2):
    """Depth map -> world points (Blender camera looks down -Z, +Y up)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    d = depth[::stride, ::stride]
    m = d < max_depth
    x = (u[m] - k[0, 2]) / k[0, 0] * d[m]
    y = -(v[m] - k[1, 2]) / k[1, 1] * d[m]
    pc = np.stack([x, y, -d[m]], 1)
    Rw = Rot.from_euler("xyz", pose[3:6]).as_matrix()
    return pc @ Rw.T + np.asarray(pose[:3])


class SurfaceCoverage:
    """Fraction of the house surface seen so far (ground excluded), tol in scene units."""

    def __init__(self, gt_points, tol=0.02):
        self.tree = cKDTree(gt_points)
        self.n = len(gt_points)
        self.tol = tol
        self.reset()

    def reset(self):
        self.seen = np.zeros(self.n, bool)

    def add(self, pts):
        pts = pts[pts[:, 2] > 0.01]             # drop ground plane points
        if len(pts):
            for idx in self.tree.query_ball_point(pts, self.tol):
                self.seen[idx] = True
        return self.seen.mean()


def sample_house_surface(n=20000, seed=0):
    import bpy
    rng = np.random.default_rng(seed)
    tris, areas = [], []
    for o in bpy.context.scene.objects:
        if o.type != "MESH" or o.name == "ground":
            continue
        mw = np.array(o.matrix_world)
        me = o.data
        me.calc_loop_triangles()
        V = np.array([mw @ np.array([*v.co, 1.0]) for v in me.vertices])[:, :3]
        for t in me.loop_triangles:
            a, b, c = V[list(t.vertices)]
            tris.append((a, b, c))
            areas.append(np.linalg.norm(np.cross(b - a, c - a)) / 2)
    areas = np.array(areas)
    idx = rng.choice(len(tris), n, p=areas / areas.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    pts = np.array([(1 - s[i]) * tris[j][0] + s[i] * (1 - r2[i]) * tris[j][1] + s[i] * r2[i] * tris[j][2]
                    for i, j in enumerate(idx)])
    return pts


class BagOfViewsEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, horizon=12, tau=5, n_words=30, obs_size=64, seed=0, step_cost=1.0, reward_offset=25.0):
        super().__init__()
        self.cam = BpyUAVCamera(seed=0)
        self.horizon, self.tau, self.n_words, self.obs_size = horizon, tau, n_words, obs_size
        self.step_cost = step_cost
        self.reward_offset = reward_offset   # constant shift, policy-invariant (episodes only end by time limit)
        self.sift = cv2.SIFT_create(nfeatures=400)
        self.coverage = SurfaceCoverage(sample_house_surface())
        vis = os.path.join(os.path.dirname(__file__), 'results', 'visible_mask.npy')
        self.visible = np.load(vis) if os.path.exists(vis) else np.ones(self.coverage.n, bool)
        self.np_random_ = np.random.default_rng(seed)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = spaces.Dict({
            "frames": spaces.Box(0, 255, (tau, obs_size, obs_size), np.uint8),
            "locs": spaces.Box(0.0, 1.0, (tau * 3,), np.float32),
        })

    # ---- helpers -------------------------------------------------------------------------
    @staticmethod
    def action_to_sph(a):
        a = np.clip(a, -1, 1)
        R = R_RANGE[0] + (a[0] + 1) / 2 * (R_RANGE[1] - R_RANGE[0])
        phi = (a[1] + 1) * math.pi                          # [0, 2pi)
        th = TH_RANGE[0] + (a[2] + 1) / 2 * (TH_RANGE[1] - TH_RANGE[0])
        return R, phi, th

    @staticmethod
    def norm_loc(R, phi, th):
        return np.array([(R - R_RANGE[0]) / (R_RANGE[1] - R_RANGE[0]), (phi % (2 * math.pi)) / (2 * math.pi),
                         (th - TH_RANGE[0]) / (TH_RANGE[1] - TH_RANGE[0])], np.float32)

    def _words(self, gray):
        _, desc = self.sift.detectAndCompute(gray, None)
        if desc is None or len(desc) < 2:
            return np.zeros((0, 128), np.float32)
        k = min(self.n_words, len(desc))
        km = KMeans(n_clusters=k, n_init=1, max_iter=50, random_state=0).fit(desc)
        w = km.cluster_centers_.astype(np.float32)
        return w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-8)

    def _bov_dist(self, new_words):
        """sum_i (1 - 2 cos(new_i, closest word in the bag))"""
        if len(new_words) == 0:
            return 0.0
        if len(self.bag) == 0:
            return float(len(new_words))
        cos = new_words @ self.bag.T                        # words are unit vectors
        return float(np.sum(1.0 - 2.0 * cos.max(axis=1)))

    def _capture(self, R, phi, th):
        pos = sph_to_cart(R, phi, th)
        pose = look_at_pose(*pos, center=CENTER)
        rgb, depth, k = self.cam.capture(pose)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (self.obs_size, self.obs_size), interpolation=cv2.INTER_AREA)
        self.coverage.add(backproject(depth, k, pose))
        cov = float(self.coverage.seen[self.visible].mean())   # share of the observable surface
        return gray, small, cov, rgb

    def _obs(self):
        return {"frames": np.stack(self.frames, 0), "locs": np.concatenate(self.locs).astype(np.float32)}

    # ---- gym API -------------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random_ = np.random.default_rng(seed)
        self.coverage.reset()
        self.t = 0
        start = (options or {}).get("start")
        R, phi, th = start if start is not None else (3.4, self.np_random_.uniform(0, 2 * math.pi), math.radians(30))
        gray, small, cov, rgb = self._capture(R, phi, th)
        self.bag = self._words(gray)
        z = np.zeros((self.obs_size, self.obs_size), np.uint8)
        self.frames = [z] * (self.tau - 1) + [small]
        self.locs = [np.zeros(3, np.float32)] * (self.tau - 1) + [self.norm_loc(R, phi, th)]
        self.last_rgb = rgb
        return self._obs(), {"coverage": cov, "loc": (R, phi, th)}

    def step(self, action):
        R, phi, th = self.action_to_sph(np.asarray(action, np.float32))
        gray, small, cov, rgb = self._capture(R, phi, th)
        words = self._words(gray)
        dist = self._bov_dist(words)
        paper_reward = dist - self.step_cost                 # r_{t+1} = dist(nu_{t+1}, nu_t) - 1
        reward = paper_reward + self.reward_offset
        self.bag = np.concatenate([self.bag, words], 0) if len(self.bag) else words
        self.frames = self.frames[1:] + [small]
        self.locs = self.locs[1:] + [self.norm_loc(R, phi, th)]
        self.t += 1
        self.last_rgb = rgb
        truncated = self.t >= self.horizon
        return self._obs(), reward, False, truncated, {"coverage": cov, "bov_dist": dist, "paper_reward": paper_reward, "loc": (R, phi, th)}
