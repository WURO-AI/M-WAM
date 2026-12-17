"""Per-frame geometry -> source-frame XYZ maps and 3D motion maps (paper Sec. 3.2, 3.4).

Conventions
-----------
* Cameras use the OpenCV convention: x right, y down, z forward; pixel (u, v)
  has its centre at (u + 0.5, v + 0.5); ``depth`` is the z coordinate in the
  camera frame (metres).
* ``T_cam`` maps camera coordinates to world (simulator) coordinates, 4x4.
* ``T_ent[b]`` maps entity-local coordinates of rigid entity ``b`` to world
  coordinates. Entity 0 is the static world.

For a source pixel p of view v at time t with entity b (Eqs. 10, 11):

    y_t      = T_cam_v(t) BackProj(p, d_t^v(p); K_v)
    x_{t->s} = T_cam_r(t)^{-1} T_ent_b(s) T_ent_b(t)^{-1} y_t
    M(p, k)  = x_{t->t+delta_k} - x_{t->t}

where r is the reference view. Everything below is vectorised numpy.
"""

from __future__ import annotations

import numpy as np


def pixel_rays(K: np.ndarray, height: int, width: int) -> np.ndarray:
    """Camera-frame rays with unit z for every pixel centre: [H, W, 3]."""
    u, v = np.meshgrid(np.arange(width, dtype=np.float64) + 0.5, np.arange(height, dtype=np.float64) + 0.5)
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return np.stack([x, y, np.ones_like(x)], axis=-1)


def backproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Camera-frame points [H, W, 3] from z-depth [H, W]."""
    H, W = depth.shape
    return pixel_rays(K, H, W) * depth[..., None]


def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to points [..., 3]."""
    return pts @ T[:3, :3].T + T[:3, 3]


def batched_transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Per-point transforms ``T`` [N, 4, 4] applied to ``pts`` [N, 3]."""
    return np.einsum("nij,nj->ni", T[:, :3, :3], pts) + T[:, :3, 3]


def invert(T: np.ndarray) -> np.ndarray:
    R, t = T[..., :3, :3], T[..., :3, 3]
    out = np.zeros_like(T)
    Rt = np.swapaxes(R, -1, -2)
    out[..., :3, :3] = Rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, t)
    out[..., 3, 3] = 1
    return out


def source_points_world(depth: np.ndarray, K: np.ndarray, T_cam: np.ndarray) -> np.ndarray:
    """World coordinates of every pixel of one view at the source time: [H, W, 3]."""
    return transform(T_cam, backproject(depth, K))


def transport(y_world: np.ndarray, entity: np.ndarray, T_ent_src: np.ndarray, T_ent_dst: np.ndarray) -> np.ndarray:
    """Move world points with their rigid entity from the source to a target time.

    ``y_world`` [N, 3]; ``entity`` [N] integer ids; ``T_ent_src`` / ``T_ent_dst``
    [num_entities, 4, 4] entity poses at the source and target times.
    """
    rel = T_ent_dst @ invert(T_ent_src)  # [E, 4, 4]: world(src) -> world(dst) per entity
    return batched_transform(rel[entity], y_world)


def motion_targets(
    depth: np.ndarray,
    K: np.ndarray,
    T_cam_src: np.ndarray,
    T_ref_src: np.ndarray,
    entity: np.ndarray,
    T_ent_src: np.ndarray,
    T_ent_future: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Source XYZ and K displacement maps of one view, both in the reference frame.

    Returns ``xyz`` [H, W, 3] and ``motion`` [H, W, K, 3].
    """
    H, W = depth.shape
    y = source_points_world(depth, K, T_cam_src).reshape(-1, 3)
    ref_inv = invert(T_ref_src)
    x_src = transform(ref_inv, y)
    ent = entity.reshape(-1)
    disp = []
    for T_dst in T_ent_future:
        x_dst = transform(ref_inv, transport(y, ent, T_ent_src, T_dst))
        disp.append(x_dst - x_src)
    return x_src.reshape(H, W, 3), np.stack(disp, axis=1).reshape(H, W, len(T_ent_future), 3)


def project(points_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pixel coordinates (u, v) of camera-frame points [..., 3] (pixel-centre convention)."""
    z = points_cam[..., 2:3]
    uv = points_cam[..., :2] / z
    return np.concatenate([uv[..., :1] * K[0, 0] + K[0, 2], uv[..., 1:] * K[1, 1] + K[1, 2]], -1) - 0.5
