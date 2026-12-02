"""Per-frame cleanup for 3D video (SHARP per frame): pure NumPy/OpenCV helpers.

- Rubber sheets: SHARP stretches splats along the camera ray at depth edges, bridging
  a person to the background behind them. They are removed per frame.
- Background fill (fixed camera): a clean background plate is built from the pixels
  each frame shows behind the moving subject, splatted once, and every frame keeps only
  its subject on top of it.
- Stable depth: Video Depth Anything gives temporally consistent (affine) disparity;
  each frame's splats are pulled towards it with a smooth per-pixel correction.

Grids: SHARP predicts 2 layers on a square side x side pixel grid stretched over the
image; the video worker thins it by `stride` to an n x n grid (layer-major).
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

EDGE_LOG_DEPTH_JUMP = 0.04
SHEET_RATIO = 3.0


def grid_sample(img: np.ndarray, n: int) -> np.ndarray:
    """Values of an (H, W[, C]) image at the centres of an n x n grid stretched over it."""
    import cv2

    return cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA if img.shape[0] > n else cv2.INTER_LINEAR)


def _quat_axes(q: np.ndarray) -> np.ndarray:
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], axis=1)


def depth_edges(z0: np.ndarray) -> np.ndarray:
    """(n, n) layer-0 depth -> pixels on a depth discontinuity (> ~4% between neighbours)."""
    z = np.log(np.maximum(z0, 1e-4))
    jump = np.zeros_like(z)
    dx = np.abs(z[:, 1:] - z[:, :-1])
    dy = np.abs(z[1:, :] - z[:-1, :])
    jump[:, 1:] = np.maximum(jump[:, 1:], dx)
    jump[:, :-1] = np.maximum(jump[:, :-1], dx)
    jump[1:, :] = np.maximum(jump[1:, :], dy)
    jump[:-1, :] = np.maximum(jump[:-1, :], dy)
    return jump > EDGE_LOG_DEPTH_JUMP


def rubber_sheets(means: np.ndarray, scales: np.ndarray, quats: np.ndarray, n: int) -> np.ndarray:
    """(2*n*n,) mask of depth-edge splats stretched along their camera ray."""
    edge = depth_edges(means[: n * n, 2].reshape(n, n)).reshape(-1)
    edge = np.concatenate([edge, edge])
    ray = means / np.maximum(np.linalg.norm(means, axis=-1, keepdims=True), 1e-9)
    along = np.einsum("nij,ni->nj", _quat_axes(quats), ray)
    sigma_ray = np.sqrt(np.sum((scales * along) ** 2, axis=-1))
    s = np.sort(scales, axis=-1)
    return edge & (sigma_ray > SHEET_RATIO * s[:, 1]) & (sigma_ray > 0.5 * s[:, 2])


# ---------------------------------------------------------------- stable depth (VDA)

def fit_disparity_to_depth(disp: np.ndarray, z: np.ndarray) -> tuple[float, float] | None:
    """Robust fit 1/z ~ a*disp + b (VDA disparity is affine-invariant)."""
    ok = np.isfinite(disp) & np.isfinite(z) & (z > 1e-4)
    d, inv = disp[ok].astype(np.float64), 1.0 / z[ok].astype(np.float64)
    if len(d) < 200:
        return None
    a_mat = np.stack([d, np.ones_like(d)], -1)
    keep = np.ones(len(d), bool)
    for _ in range(3):  # refit without the worst residuals
        coef, *_ = np.linalg.lstsq(a_mat[keep], inv[keep], rcond=None)
        res = np.abs(a_mat @ coef - inv)
        keep = res < np.percentile(res, 80) + 1e-12
    a, b = float(coef[0]), float(coef[1])
    if a <= 0:
        return None
    return a, b


def depth_correction(
    z0: np.ndarray, disp: np.ndarray, a: float, b: float, sigma: float = 2.0, limit: float = 2.0
) -> np.ndarray:
    """(n, n) multiplicative depth correction pulling SHARP's depth to VDA's consistent depth.

    Smoothed in log space so SHARP keeps its fine detail and only the frame-to-frame
    wobble is removed; clamped to [1/limit, limit].
    """
    import cv2

    target = 1.0 / np.maximum(a * disp + b, 1e-6)
    log_c = np.log(np.clip(target / np.maximum(z0, 1e-4), 1.0 / limit, limit)).astype(np.float32)
    log_c = cv2.GaussianBlur(log_c, (0, 0), sigma)
    return np.exp(np.clip(log_c, -np.log(limit), np.log(limit)))


# ---------------------------------------------------------------- background fill

def camera_is_static(frames: list[np.ndarray], fg_masks: list[np.ndarray], thresh: float = 7.0) -> tuple[bool, float]:
    """Static if background pixels barely change between frames (small grey frames, 0-255)."""
    stack = np.stack(frames).astype(np.float32)
    fg = np.stack(fg_masks)
    plate = np.median(stack, axis=0)
    diffs = []
    for f, m in zip(stack, fg):
        bg = ~m
        if bg.mean() < 0.2:
            continue
        diffs.append(float(np.abs(f - plate)[bg].mean()))
    if not diffs:
        return False, float("inf")
    score = float(np.percentile(diffs, 90))
    return score < thresh, score


def clean_plate(frames: list[np.ndarray], fg_masks: list[np.ndarray], max_frames: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel median of each frame's background pixels; returns (plate uint8, never_seen mask).

    Pixels covered by the subject in every frame are inpainted (marked never_seen).
    """
    import cv2

    idx = np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).round().astype(int)
    stack = np.stack([frames[i] for i in idx]).astype(np.float32)  # (T, H, W, 3)
    fg = np.stack([fg_masks[i] for i in idx])  # (T, H, W)
    stack[fg] = np.nan
    plate = np.empty(stack.shape[1:], np.float32)
    for r0 in range(0, stack.shape[1], 64):  # chunked: nanmedian is memory-hungry
        plate[r0:r0 + 64] = np.nanmedian(stack[:, r0:r0 + 64], axis=0)
    never = np.isnan(plate).any(axis=-1)
    plate = np.nan_to_num(plate, nan=0.0).clip(0, 255).astype(np.uint8)
    if never.any():
        plate = cv2.inpaint(plate, never.astype(np.uint8), 7, cv2.INPAINT_TELEA)
    return plate, never


def subject_scale(z0_frame: np.ndarray, z0_plate: np.ndarray, fg_grid: np.ndarray) -> float | None:
    """Depth scale that puts a frame's subject on the background plate's scale: compared
    on the background ring just around the subject (same surfaces in both)."""
    import cv2

    m = fg_grid.astype(np.uint8)
    outer = cv2.dilate(m, np.ones((13, 13), np.uint8)) > 0
    inner = cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0
    ring = outer & ~inner & (z0_frame > 1e-4) & (z0_plate > 1e-4)
    if int(ring.sum()) < 50:
        ring = ~inner & (z0_frame > 1e-4) & (z0_plate > 1e-4)
    if int(ring.sum()) < 50:
        return None
    return float(np.median(z0_plate[ring] / z0_frame[ring]))
