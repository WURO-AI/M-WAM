"""RoboTwin 2.0 camera capture: the three model views rendered exactly as in the training data."""

from __future__ import annotations

import numpy as np

from mwam.data.robotwin_views import CAMERAS, resize_rgb, tile_index

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def camera_handles(env) -> dict:
    cams = env.cameras
    out = {"left_camera": cams.left_camera, "right_camera": cams.right_camera}
    for cam, name in zip(cams.static_camera_list, cams.static_camera_name):
        if name == "head_camera":
            out["head_camera"] = cam
    return out


def capture_views(env, with_seg: bool = True, cameras=CAMERAS, render: bool = True) -> dict:
    """Render the current scene and return, per camera, the model tile: resized RGB, z-depth at the
    source pixels (0 where nothing is hit), camera pose / intrinsics and the source pixel grid. With
    ``with_seg`` also the simulator entity id per pixel (-1 = none); evaluation does not use it."""
    handles = camera_handles(env)
    if render:
        env._update_render()
        for name in cameras:  # ray-traced: render only the cameras we use (not front_camera)
            handles[name].take_picture()
    out = {}
    for name in cameras:
        cam = handles[name]
        rgba = cam.get_picture("Color")
        rgb = (rgba[..., :3] * 255).clip(0, 255).astype(np.uint8)  # same conversion as RoboTwin's get_rgba
        pos = cam.get_picture("Position")  # OpenGL camera frame; [..., 3] = depth buffer (1 = no hit)
        rows, cols = tile_index(name, rgb.shape[:2])
        pos_t = pos[rows][:, cols]
        hit = pos_t[..., 3] < 1.0
        v = dict(rgb=resize_rgb(rgb, name), T_cam=cam.get_model_matrix() @ GL_TO_CV,
                 K=np.asarray(cam.get_intrinsic_matrix(), dtype=np.float64), rows=rows, cols=cols)
        if with_seg:
            seg_t = cam.get_picture("Segmentation")[..., 1].astype(np.int64)[rows][:, cols]  # entity per_scene_id
            hit &= seg_t > 0
            v["seg"] = np.where(hit, seg_t, -1)
        v["depth"] = np.where(hit, -pos_t[..., 2], 0.0)
        out[name] = v
    return out
