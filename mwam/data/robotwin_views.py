"""RoboTwin camera views: native renders -> model tiles, shared by the exporter and the evaluation.

The three aloha-agilex cameras render at 240x320. The model input is a 384x320 mosaic (as in
Fast-WAM): the head camera resized to 256x320 on top, the left and right wrist cameras resized to
128x160 side by side below. RGB is resized bilinearly with antialiasing (PIL); depth and entity
ids are sampled at the nearest source pixel, and the source pixel coordinates of every tile row
and column are kept so the geometry is back-projected exactly (:func:`tile_rays`).

Only numpy and PIL are used here, so the module also runs inside the RoboTwin environment.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

NATIVE_HW = (240, 320)
# camera -> (tile height, tile width, row, col) in the 384x320 mosaic
TILES = {
    "head_camera": (256, 320, 0, 0),
    "left_camera": (128, 160, 256, 0),
    "right_camera": (128, 160, 256, 160),
}
CAMERAS = tuple(TILES)
REFERENCE = "head_camera"
MOSAIC_HW = (384, 320)
DEPTH_UNIT = 2.5e-4  # metres per uint16 step (0.25 mm; range up to 16 m)


def source_index(n_src: int, n_dst: int) -> np.ndarray:
    """Nearest source pixel of every destination pixel centre."""
    return np.minimum(((np.arange(n_dst) + 0.5) * n_src / n_dst).astype(np.int64), n_src - 1)


def tile_index(cam: str, native_hw: tuple[int, int] = NATIVE_HW) -> tuple[np.ndarray, np.ndarray]:
    h, w = TILES[cam][:2]
    return source_index(native_hw[0], h), source_index(native_hw[1], w)


def resize_rgb(img: np.ndarray, cam: str) -> np.ndarray:
    h, w = TILES[cam][:2]
    if img.shape[:2] == (h, w):
        return img
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))


def sample_nearest(x: np.ndarray, cam: str) -> np.ndarray:
    rows, cols = tile_index(cam, x.shape[:2])
    return x[rows][:, cols]


def tile_rays(K: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Camera-frame rays (unit z, OpenCV) through the source pixel centres of a tile: [h, w, 3]."""
    u, v = np.meshgrid(cols.astype(np.float64) + 0.5, rows.astype(np.float64) + 0.5)
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)


def encode_depth(depth_m: np.ndarray) -> np.ndarray:
    return np.clip(np.round(depth_m / DEPTH_UNIT), 0, 65535).astype(np.uint16)


def decode_depth(q: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * DEPTH_UNIT


def encode_jpeg(img: np.ndarray, quality: int = 95) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality, subsampling=0)
    return np.frombuffer(buf.getvalue(), dtype=np.uint8)


def decode_jpeg(data: np.ndarray) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data.tobytes())).convert("RGB"))


def mosaic(tiles: dict[str, np.ndarray]) -> np.ndarray:
    """Place per-view [h, w, C] arrays into the [H, W, C] mosaic."""
    first = next(iter(tiles.values()))
    out = np.zeros(MOSAIC_HW + first.shape[2:], dtype=first.dtype)
    for cam, x in tiles.items():
        h, w, r, c = TILES[cam]
        out[r:r + h, c:c + w] = x
    return out
