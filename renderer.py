"""Headless replacement for VPT's UAVCameraBlender.

VPT launches a separate Blender executable through BlendTorch (zmq sockets), which
needs a desktop Blender install. Here we run Blender in-process through the `bpy`
module instead, but keep VPT's interface (capture(pose) -> rgb, depth, K), VPT's own
scene file (depth_and_rgb.blend), its pose convention [x, y, z, rx, ry, rz] and its
camera model (50 mm lens, 36x24 mm sensor), so VPT's scanning plans run unchanged.
"""
import math
import os
from pathlib import Path

import bpy
import numpy as np

VPT_ROOT = Path(__file__).resolve().parent.parent / "vpt"
SCENE = VPT_ROOT / "uav_camera" / "PoseRenderer" / "depth_and_rgb.blend"


def _mat(name, kind, c1, c2, scale):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    if kind == "brick":
        t = nt.nodes.new("ShaderNodeTexBrick")
        t.inputs["Color1"].default_value = c1
        t.inputs["Color2"].default_value = c2
        t.inputs["Mortar"].default_value = (0.85, 0.85, 0.8, 1)
        t.inputs["Scale"].default_value = scale
    elif kind == "checker":
        t = nt.nodes.new("ShaderNodeTexChecker")
        t.inputs["Color1"].default_value = c1
        t.inputs["Color2"].default_value = c2
        t.inputs["Scale"].default_value = scale
    else:  # noise
        t = nt.nodes.new("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = scale
        t.inputs["Detail"].default_value = 8
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = c1
        ramp.color_ramp.elements[1].color = c2
        nt.links.new(t.outputs["Fac"], ramp.inputs["Fac"])
        t = ramp
    tc = nt.nodes.new("ShaderNodeTexCoord")
    first = t if kind != "noise" else nt.nodes[[n.name for n in nt.nodes if n.bl_idname == "ShaderNodeTexNoise"][0]]
    if kind == "brick":
        # wall coords: (x + y, z) so bricks lie horizontally on every vertical face
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        add = nt.nodes.new("ShaderNodeMath"); add.operation = "ADD"
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], add.inputs[0]); nt.links.new(sep.outputs["Y"], add.inputs[1])
        nt.links.new(add.outputs["Value"], comb.inputs["X"]); nt.links.new(sep.outputs["Z"], comb.inputs["Y"])
        nt.links.new(comb.outputs["Vector"], first.inputs["Vector"])
    else:
        nt.links.new(tc.outputs["Object"], first.inputs["Vector"])
    nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.8
    return m


def _box(name, loc, size, mat):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = (size[0] / 2, size[1] / 2, size[2] / 2)
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.cube_project(cube_size=0.4)
    bpy.ops.object.mode_set(mode="OBJECT")
    o.data.materials.append(mat)
    return o


def build_test_house(seed=0):
    """A small textured house (walls, gable roof, door, windows, chimney, side shed).

    Stand-in for a Houses3K model: Houses3K is on Google Drive, which this
    environment cannot reach. The geometry is asymmetric on purpose so that
    different sides give different SIFT features.
    """
    rng = np.random.default_rng(seed)
    brick = _mat("brick", "brick", (0.55, 0.22, 0.15, 1), (0.42, 0.18, 0.12, 1), 6)
    roof = _mat("roof", "checker", (0.15, 0.15, 0.18, 1), (0.3, 0.3, 0.33, 1), 25)
    wood = _mat("wood", "noise", (0.25, 0.14, 0.06, 1), (0.5, 0.3, 0.12, 1), 30)
    glass = _mat("glass", "noise", (0.1, 0.2, 0.35, 1), (0.6, 0.75, 0.9, 1), 12)
    stone = _mat("stone", "brick", (0.5, 0.5, 0.48, 1), (0.35, 0.35, 0.33, 1), 3)
    ground = _mat("ground", "noise", (0.18, 0.3, 0.1, 1), (0.35, 0.45, 0.2, 1), 40)

    parts = []
    parts.append(_box("walls", (0, 0, 0.3), (1.0, 0.7, 0.6), brick))
    # gable roof from a scaled, rotated cube (a wedge)
    bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=0.62, depth=0.35, location=(0, 0, 0.78))
    r = bpy.context.active_object
    r.rotation_euler = (0, 0, math.pi / 4)
    r.scale = (1.15, 0.85, 1)
    bpy.ops.object.transform_apply(rotation=True, scale=True)
    r.data.materials.append(roof)
    parts.append(r)
    parts.append(_box("door", (0.12, -0.355, 0.17), (0.16, 0.02, 0.32), wood))
    for i, x in enumerate((-0.3, 0.38)):
        parts.append(_box(f"win_f{i}", (x, -0.355, 0.38), (0.16, 0.02, 0.14), glass))
    parts.append(_box("win_b", (-0.15, 0.355, 0.35), (0.3, 0.02, 0.16), glass))
    parts.append(_box("win_s", (0.505, 0.1, 0.36), (0.02, 0.2, 0.16), glass))
    parts.append(_box("chimney", (-0.3, 0.15, 0.9), (0.12, 0.12, 0.35), stone))
    parts.append(_box("shed", (-0.68, -0.05, 0.16), (0.36, 0.45, 0.32), wood))
    parts.append(_box("ground", (0, 0, -0.01), (2.6, 2.6, 0.02), ground))
    return parts


LIGHT = float(os.environ.get("BOV_LIGHT", "1.0"))   # M4 lighting test: scales sun/area light and sky


class BpyUAVCamera:
    """Same interface as VPT's UAVCameraBlender: capture(pose) -> (rgb, depth, K)."""

    sensor_width = 36
    sensor_height = 24

    def __init__(self, x_res=300, y_res=200, focal_length=50, samples=6, seed=0):
        bpy.ops.wm.open_mainfile(filepath=str(SCENE))
        sc = bpy.context.scene
        self.focal_length = focal_length
        sc.render.engine = "CYCLES"          # Eevee needs a GPU / display; Cycles runs on CPU
        sc.cycles.device = "CPU"
        sc.cycles.samples = samples
        sc.cycles.use_denoising = True
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
        sc.render.resolution_x, sc.render.resolution_y = x_res, y_res
        sc.render.resolution_percentage = 100
        sc.camera.data.lens = focal_length
        sc.camera.rotation_mode = "XYZ"
        # world light so the scene is not black outside the sun's direction
        sc.world.use_nodes = True
        sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8 * LIGHT
        light = bpy.data.objects["Area"]
        light.data.energy = max(light.data.energy, 3000) * LIGHT
        self.parts = build_test_house(seed)
        # use VPT's own compositor File Output node ("Out1": RGB image + depth)
        self.tmp = Path(os.environ.get("BOV_TMP", "/tmp/bov_render")) / str(os.getpid())
        self.tmp.mkdir(parents=True, exist_ok=True)
        out = sc.node_tree.nodes["Out1"]
        out.base_path = str(self.tmp) + "/"
        out.format.file_format = "OPEN_EXR_MULTILAYER"
        sc.frame_set(1)
        self.k = self._k()

    def _k(self):
        sc = bpy.context.scene
        w, h = sc.render.resolution_x, sc.render.resolution_y
        fx = self.focal_length * w / self.sensor_width
        return np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], dtype=np.float32)

    def capture(self, pose):
        """pose = [x, y, z, rx, ry, rz] (XYZ Euler, radians), VPT convention."""
        import OpenEXR
        cam = bpy.context.scene.camera
        cam.location = tuple(float(v) for v in pose[:3])
        cam.rotation_euler = tuple(float(v) for v in pose[3:6])
        for f in self.tmp.glob("*.exr"):
            f.unlink()
        bpy.ops.render.render(write_still=False)
        exr = next(self.tmp.glob("*.exr"))
        ch = OpenEXR.File(str(exr)).parts[0].channels
        img = ch["Image"].pixels.astype(np.float32)
        rgb = (np.power(np.clip(img[..., :3], 0, 1), 1 / 2.2) * 255).astype(np.uint8)
        depth = ch["Depth.V"].pixels.astype(np.float32)
        return rgb, depth, self.k


def look_at_pose(x, y, z, center=(0, 0, 0.3)):
    """VPT's own pose rule from scanning_plans (camera aimed at the target)."""
    cam = np.array([x, y, z])
    z_angle = math.atan2(-cam[1], -cam[0]) - math.pi / 2
    x_angle = math.pi / 2 + math.atan((center[2] - z) / math.sqrt(x * x + y * y))
    return [x, y, z, x_angle, 0.0, z_angle]
