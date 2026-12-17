"""Camera rendering and per-frame geometry records for MuJoCo-based simulators.

The same function renders training exports and closed-loop evaluation
observations, so both see identical images.

Outputs use the OpenCV image convention (row 0 at the top). MuJoCo renders
with row 0 at the bottom; images are flipped vertically and the camera pose
is converted accordingly (MuJoCo camera: x right, y up, looking along -z;
OpenCV camera: x right, y down, looking along +z).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

# OpenCV camera frame expressed in the MuJoCo camera frame
_CV_TO_MJ = np.diag([1.0, -1.0, -1.0])


def camera_intrinsics(model, cam_id: int, height: int, width: int) -> np.ndarray:
    fovy = float(model.cam_fovy[cam_id])
    f = 0.5 * height / math.tan(math.radians(fovy) / 2)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1]], dtype=np.float64)


def camera_pose(data, cam_id: int) -> np.ndarray:
    """4x4 transform from OpenCV camera coordinates to world coordinates."""
    T = np.eye(4)
    T[:3, :3] = data.cam_xmat[cam_id].reshape(3, 3) @ _CV_TO_MJ
    T[:3, 3] = data.cam_xpos[cam_id]
    return T


def body_poses(data) -> np.ndarray:
    """[nbody, 4, 4] body-to-world transforms."""
    n = data.xpos.shape[0]
    T = np.zeros((n, 4, 4))
    T[:, :3, :3] = data.xmat.reshape(n, 3, 3)
    T[:, :3, 3] = data.xpos
    T[:, 3, 3] = 1
    return T


def _linear_depth(model, zbuf: np.ndarray) -> np.ndarray:
    extent = model.stat.extent
    near = model.vis.map.znear * extent
    far = model.vis.map.zfar * extent
    return near / (1.0 - zbuf * (1.0 - near / far))


class SceneRenderer:
    """Renders RGB, metric z-depth and per-pixel body ids through a robosuite
    ``MjSim`` offscreen context."""

    def __init__(self, sim, cameras: list[str], height: int, width: int, label_depth_tol: float = 0.01):
        self.sim = sim
        self.label_depth_tol = label_depth_tol
        self.cameras = cameras
        self.height = height
        self.width = width
        self.cam_ids = [sim.model.camera_name2id(c) for c in cameras]

    @property
    def _ctx(self):
        return self.sim._render_context_offscreen

    def _render(self, cam_id: int, segmentation: bool):
        ctx = self._ctx
        ctx.render(width=self.width, height=self.height, camera_id=cam_id, segmentation=segmentation)
        viewport = mujoco.MjrRect(0, 0, self.width, self.height)
        rgb = np.empty((self.height, self.width, 3), dtype=np.uint8)
        depth = np.empty((self.height, self.width), dtype=np.float32)
        mujoco.mjr_readPixels(rgb=rgb, depth=depth, viewport=viewport, con=ctx.con)
        return rgb, depth

    def _body_ids(self, seg_rgb: np.ndarray) -> np.ndarray:
        """Decode the id-colour buffer into body ids (-1 where nothing was hit)."""
        ctx = self._ctx
        scn = ctx.scn
        code = seg_rgb[..., 0].astype(np.int64) + (seg_rgb[..., 1].astype(np.int64) << 8) + (seg_rgb[..., 2].astype(np.int64) << 16)
        lut = np.full(scn.ngeom + 1, -1, dtype=np.int64)
        geom_body = self.sim.model._model.geom_bodyid
        for i in range(scn.ngeom):
            g = scn.geoms[i]
            if g.segid != -1 and g.objtype == mujoco.mjtObj.mjOBJ_GEOM:
                lut[g.segid + 1] = geom_body[g.objid]
        code[(code < 0) | (code > scn.ngeom)] = 0
        return lut[code]

    def render(self, with_geometry: bool = True) -> dict:
        """Render all cameras at the current simulator state."""
        model, data = self.sim.model._model, self.sim.data._data
        out = {"rgb": [], "depth": [], "body": [], "K": [], "T_cam": []}
        for cid in self.cam_ids:
            rgb, zbuf = self._render(cid, segmentation=False)
            out["rgb"].append(rgb[::-1].copy())
            if with_geometry:
                depth = _linear_depth(model, zbuf[::-1])
                seg, zseg = self._render(cid, segmentation=True)
                body = self._body_ids(seg[::-1])
                # Anti-aliased silhouette pixels can resolve to different surfaces in
                # the colour/depth pass and the id pass; their entity is unknown.
                mismatch = np.abs(_linear_depth(model, zseg[::-1]) - depth) > self.label_depth_tol
                body[mismatch] = -1
                out["depth"].append(depth.astype(np.float32))
                out["body"].append(body.astype(np.int16))
                out["K"].append(camera_intrinsics(model, cid, self.height, self.width))
                out["T_cam"].append(camera_pose(data, cid))
        if with_geometry:
            out["T_body"] = body_poses(data)
        return out
