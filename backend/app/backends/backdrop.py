"""Flat photo backdrop behind a subject-only splat.

The original photo, with the subject painted out, becomes a plane of splats well
behind the subject (outside the orbit), so the front view still looks like the photo.
From other angles it simply reads as a backdrop; it is never trained against the
orbit views, so it cannot cause floaters.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

from .subject_matting import SubjectCrop

logger = logging.getLogger(__name__)

SH_C0 = 0.28209479177387814
WORK_LONG_SIDE = 640  # inpainting resolution
GRID_LONG_SIDE = 360  # backdrop splats per long side
DEPTH_FACTOR = 3.2  # plane depth from camera 0, in orbit radii (outside the 2x keep-out band)


def _quat_wxyz(r: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    m = r.astype(np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        q = [0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float32)
    return q / np.linalg.norm(q)


def inpaint_subject(photo: Image.Image, alpha: np.ndarray) -> np.ndarray:
    """Photo with the subject removed, at WORK_LONG_SIDE resolution (float32 RGB 0..1)."""
    import cv2

    scale = WORK_LONG_SIDE / max(photo.size)
    w, h = max(1, round(photo.width * scale)), max(1, round(photo.height * scale))
    img = np.asarray(photo.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
    a = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    hole = cv2.dilate((a > 0.2).astype(np.uint8), np.ones((15, 15), np.uint8))
    filled = cv2.inpaint(np.ascontiguousarray(img[..., ::-1]), hole, 9, cv2.INPAINT_TELEA)
    return filled[..., ::-1].astype(np.float32) / 255.0


def append_backdrop(
    ply_path: Path,
    photo: Image.Image,
    alpha: np.ndarray,
    box: SubjectCrop | None,
    cam0_c2w: np.ndarray,
    cam0_k: np.ndarray,
) -> int:
    """Append the backdrop plane's splats to an exported 3DGS .ply; returns how many."""
    from plyfile import PlyData, PlyElement

    if box is None:
        return 0
    bg = inpaint_subject(photo, alpha)
    gscale = GRID_LONG_SIDE / max(bg.shape[:2])
    gw, gh = max(2, round(bg.shape[1] * gscale)), max(2, round(bg.shape[0] * gscale))
    grid = np.asarray(
        Image.fromarray((bg * 255).astype(np.uint8)).resize((gw, gh), Image.Resampling.BOX),
        dtype=np.float32,
    ) / 255.0

    # Grid cell centres in source-photo pixels -> camera-0 crop pixels -> rays
    cell_src = photo.width / gw
    us = (np.arange(gw, dtype=np.float32) + 0.5) * cell_src
    vs = (np.arange(gh, dtype=np.float32) + 0.5) * (photo.height / gh)
    uu, vv = np.meshgrid(us, vs)
    crop_size = 2.0 * float(cam0_k[0, 2])  # square crop side in pixels (576)
    to_crop = crop_size / box.side
    uc = (uu - box.x0) * to_crop
    vc = (vv - box.y0) * to_crop
    orbit_r = float(np.linalg.norm(cam0_c2w[:3, 3]))
    depth = DEPTH_FACTOR * max(orbit_r, 1e-3)
    x = (uc - cam0_k[0, 2]) / cam0_k[0, 0] * depth
    y = (vc - cam0_k[1, 2]) / cam0_k[1, 1] * depth
    pts_cam = np.stack([x, y, np.full_like(x, depth)], axis=-1).reshape(-1, 3)
    pts = pts_cam @ cam0_c2w[:3, :3].T + cam0_c2w[:3, 3]
    n = len(pts)

    cell_world = cell_src * to_crop / float(cam0_k[0, 0]) * depth
    log_s = np.log(np.array([0.75 * cell_world, 0.75 * cell_world, 0.05 * cell_world]))
    quat = _quat_wxyz(cam0_c2w[:3, :3])
    rgb = np.clip(grid.reshape(-1, 3), 0.0, 1.0)

    ply = PlyData.read(str(ply_path))
    old = ply["vertex"].data
    add = np.zeros(n, dtype=old.dtype)
    for i, c in enumerate("xyz"):
        add[c] = pts[:, i]
    for i in range(3):
        add[f"f_dc_{i}"] = (rgb[:, i] - 0.5) / SH_C0
        add[f"scale_{i}"] = log_s[i]
    for i in range(4):
        add[f"rot_{i}"] = quat[i]
    add["opacity"] = 5.0
    merged = np.concatenate([old, add])
    PlyData([PlyElement.describe(merged, "vertex")], text=False, byte_order="<").write(str(ply_path))
    logger.info(
        "Backdrop: %d splats (%dx%d) at depth %.2f behind the subject", n, gw, gh, depth
    )
    return n
