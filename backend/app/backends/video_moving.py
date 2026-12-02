"""3D video with a moving camera: one fused static scene + per-frame moving subjects.

Per-frame SHARP splats only know what their own frame saw, so pausing and looking 30-70°
to the side shows the back of a single-view splat even though other frames filmed that
side. Here:

1. VGGT recovers cameras for up to 48 keyframes (+ a dense point cloud); the frames in
   between get interpolated poses.
2. One gsplat scene is trained from all keyframes: everything static, seen from every
   filmed angle.
3. Moving parts = pixels where the frame disagrees with that static scene AND that lie
   on a cut-out subject (BiRefNet). If anything moves, the static scene is retrained
   ignoring those pixels so people don't leave ghosts in it.
4. Each frame keeps only its moving subject (SHARP, VGGT focal length), put on the
   static scene's depth scale and placed in the shared world at that frame's pose.

Everything is written in VGGT's world (= the first keyframe's OpenCV camera) with one
shared SV16 bounding box, so the player can draw static.sv16 under every frame.
"""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

MAX_KEYFRAMES = 48
RESIDUAL_THRESH = 0.12  # mean abs RGB difference (0-1) marking "this pixel changed"
MIN_DYNAMIC_FRACTION = 0.002


def _quat_from_mat(r: np.ndarray) -> np.ndarray:
    from .geometry import _quat_wxyz

    return _quat_wxyz(r)


def _mat_from_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(d)
    return (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / math.sin(theta)


def interpolate_poses(key_idx: np.ndarray, key_c2w: np.ndarray, n: int) -> np.ndarray:
    """c2w for every frame 0..n-1 from keyframe poses (slerp rotation, lerp position)."""
    quats = [_quat_from_mat(c[:3, :3]) for c in key_c2w]
    out = np.zeros((n, 4, 4), dtype=np.float32)
    for i in range(n):
        j = int(np.searchsorted(key_idx, i, side="right")) - 1
        j = max(0, min(j, len(key_idx) - 1))
        if i <= key_idx[0]:
            out[i] = key_c2w[0]
            continue
        if j >= len(key_idx) - 1:
            out[i] = key_c2w[-1]
            continue
        t = (i - key_idx[j]) / float(key_idx[j + 1] - key_idx[j])
        m = np.eye(4)
        m[:3, :3] = _mat_from_quat(_slerp(quats[j], quats[j + 1], t))
        m[:3, 3] = (1 - t) * key_c2w[j][:3, 3] + t * key_c2w[j + 1][:3, 3]
        out[i] = m
    return out


def build_moving_scene(
    frame_paths: list[Path],
    images: list[np.ndarray],
    masks: list[np.ndarray],
    run_sharp: Callable[..., tuple],
    write_frame: Callable[[int, tuple, tuple], None],
    write_static: Callable[[tuple, tuple], None],
    iterations: int,
    min_opacity: float,
    clean_edges: bool,
    stats: dict[str, Any],
) -> dict[str, Any] | None:
    """Returns manifest extras, or None when the clip can't be reconstructed (caller
    then falls back to independent per-frame splats)."""
    import cv2

    from . import video_enhance as ve
    from .extended_parallax import Splats, _quat_mul, _Renderer, load_ply_splats
    from .gsplat_trainer import train_gsplat_from_orbit
    from .orbit_video_backend import _orbit_centre
    from .pose_estimator import reconstruct_frames

    n = len(images)
    h, w = images[0].shape[:2]
    key_idx = np.unique(np.linspace(0, n - 1, min(MAX_KEYFRAMES, n)).round().astype(int))
    print(f"STAGE recovering the camera path ({len(key_idx)} keyframes, VGGT)", flush=True)
    rec = reconstruct_frames([frame_paths[i] for i in key_idx], (w, h))
    kept = key_idx[rec.kept]
    if len(kept) < 6:
        stats["moving_camera"] = f"only {len(kept)} keyframes placed; per-frame splats kept"
        return None
    key_c2w = rec.c2ws
    k_med = np.median(rec.ks, axis=0).astype(np.float32)
    c2w_all = interpolate_poses(kept, key_c2w, n)
    centre = _orbit_centre(key_c2w, rec.points)

    def tr(c2w: np.ndarray) -> np.ndarray:  # VGGT world -> training world (centred)
        c = c2w.copy()
        c[..., :3, 3] -= centre
        return c

    key_paths = [frame_paths[i] for i in kept]
    init = (rec.points - centre, rec.colors)
    with tempfile.TemporaryDirectory(prefix="splatter_vmove_") as tmp:
        tmp_dir = Path(tmp)
        print(f"STAGE training the static scene from {len(kept)} keyframes", flush=True)
        train_gsplat_from_orbit(
            frame_paths=key_paths, c2w_list=tr(key_c2w), ks_list=rec.ks,
            output_ply_path=tmp_dir / "static.ply", iterations=max(1500, iterations // 2),
            anchor_views=[0], init_points=init,
        )
        static = load_ply_splats(tmp_dir / "static.ply")

        # Moving pixels: disagree with the static scene and lie on a cut-out subject
        print("STAGE finding what moves", flush=True)
        renderer = _Renderer(static, 0)
        dyn_masks: list[np.ndarray] = []
        try:
            for i in range(n):
                rgb, _, alpha = renderer.render(tr(c2w_all[i]), k_med, w, h)
                res = np.abs(rgb - images[i].astype(np.float32) / 255.0).mean(-1)
                res = cv2.GaussianBlur(res.astype(np.float32), (0, 0), 3)
                dyn = masks[i] & ((res > RESIDUAL_THRESH) | (alpha < 0.5))
                dyn = cv2.dilate(dyn.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                # drop specks: keep components covering >0.2% of the frame
                num, lab, st, _ = cv2.connectedComponentsWithStats(dyn.astype(np.uint8))
                big = [c for c in range(1, num) if st[c, cv2.CC_STAT_AREA] > 0.002 * h * w]
                dyn_masks.append(np.isin(lab, big))
        finally:
            renderer.close()
        dyn_frac = float(np.mean([m.mean() for m in dyn_masks]))
        stats["moving_fraction_pct"] = round(100 * dyn_frac, 2)

        if dyn_frac > MIN_DYNAMIC_FRACTION:
            print(f"STAGE retraining the static scene without the moving subject ({100 * dyn_frac:.1f}% of pixels)", flush=True)
            train_gsplat_from_orbit(
                frame_paths=key_paths, c2w_list=tr(key_c2w), ks_list=rec.ks,
                output_ply_path=tmp_dir / "static2.ply", iterations=iterations,
                anchor_views=[0], init_points=init,
                ignore_masks=[dyn_masks[i] for i in kept],
            )
            static = load_ply_splats(tmp_dir / "static2.ply")
        else:
            dyn_masks = [np.zeros((h, w), bool) for _ in range(n)]

    # Static scene back in VGGT world
    keep_s = static.opacity > min_opacity
    static = static.subset(keep_s)
    static_world = Splats(static.means + centre, static.scales, static.quats, static.rgb, static.opacity)
    lo = static_world.means.min(axis=0)
    hi = static_world.means.max(axis=0)
    pad = 0.05 * (hi - lo) + 1e-3
    bbox = (lo - pad, hi + pad)
    write_static(
        (static_world.means, static_world.scales, static_world.quats, static_world.rgb, static_world.opacity), bbox
    )
    stats["static_splats"] = int(len(static_world.means))

    # Per frame: only the moving subject, on the static scene's depth scale
    renderer = _Renderer(static, 0)
    moving_total = 0
    try:
        for i in range(n):
            dyn = dyn_masks[i]
            empty = tuple(np.zeros((0, d), np.float32) for d in (3, 3, 4, 3)) + (np.zeros(0, np.float32),)
            if not dyn.any():
                write_frame(i, empty, bbox)
                print(f"FRAME {i + 1}/{n}", flush=True)
                continue
            means, scales, quats, rgb, opa, g, _ = run_sharp(images[i], float(k_med[0, 0]))
            nn = g * g
            _, depth, alpha = renderer.render(tr(c2w_all[i]), k_med, w, h)
            dyn_grid = ve.grid_sample(dyn.astype(np.uint8) * 255, g) > 64
            z0 = means[:nn, 2].reshape(g, g)
            static_z = ve.grid_sample(np.where(alpha > 0.9, depth, 0).astype(np.float32), g)
            k = ve.subject_scale(z0, static_z, dyn_grid) or 1.0
            keep = np.concatenate([dyn_grid.reshape(-1)] * 2) & (opa > min_opacity)
            if clean_edges:
                keep &= ~ve.rubber_sheets(means, scales, quats, g)
            r = c2w_all[i][:3, :3]
            t = c2w_all[i][:3, 3]
            m_w = (means[keep] * k) @ r.T + t
            q_w = _quat_mul(_quat_from_mat(r), quats[keep])
            write_frame(i, (m_w, scales[keep] * k, q_w, rgb[keep], opa[keep]), bbox)
            moving_total += int(keep.sum())
            print(f"FRAME {i + 1}/{n}", flush=True)
    finally:
        renderer.close()
    stats["moving_camera"] = True
    stats["keyframes_used"] = int(len(kept))
    stats["moving_splats_avg"] = int(moving_total / max(1, n))

    # Viewer start: frame 0's camera, looking at the static scene's central depth
    inv0 = np.linalg.inv(c2w_all[0])
    cam = static_world.means @ inv0[:3, :3].T + inv0[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        centre_view = (cam[:, 2] > 0) & (np.abs(cam[:, 0] / cam[:, 2]) < 0.2) & (np.abs(cam[:, 1] / cam[:, 2]) < 0.2)
    target = float(np.median(cam[centre_view, 2])) if centre_view.sum() > 50 else float(np.median(np.abs(cam[:, 2])))
    return {
        "static": "static.sv16",
        "static_count": int(len(static_world.means)),
        "cameras": [c.reshape(-1).round(6).tolist() for c in c2w_all],  # row-major OpenCV c2w
        "focal_px": float(k_med[0, 0]),
        "target_depth": target,
    }
