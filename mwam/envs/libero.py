"""LIBERO environments and the proprioceptive state M-WAM uses (end-effector pose + gripper)."""

from __future__ import annotations

import math

import numpy as np

CAMERAS = ["agentview", "robot0_eye_in_hand"]


def quat_xyzw_to_axis_angle(q: np.ndarray) -> np.ndarray:
    """robosuite quaternions are (x, y, z, w)."""
    q = np.asarray(q, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(1.0 - w * w, 0.0))
    if den < 1e-10:
        return np.zeros(3)
    return q[:3] * (2.0 * math.acos(w)) / den


def make_env(bddl_path: str, height: int, width: int):
    from libero.libero.envs import OffScreenRenderEnv

    return OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=height,
        camera_widths=width,
        camera_names=CAMERAS,
        use_camera_obs=False,
        has_offscreen_renderer=True,
    )


def proprio_from_obs(obs: dict) -> np.ndarray:
    return np.concatenate(
        [obs["robot0_eef_pos"], quat_xyzw_to_axis_angle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
    ).astype(np.float32)
