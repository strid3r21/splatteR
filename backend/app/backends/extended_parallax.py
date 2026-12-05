"""SHARP "extended parallax": fill what the photo can't see from a few nearby viewpoints.

1. SHARP on the photo -> Gaussians in its camera frame.
2. Render them from 8 cameras swung left/right/up/down around the subject. The holes
   in those renders (frame edges, and gaps behind foreground objects once SHARP's
   stretched depth-edge splats are ignored) are what a viewer would see missing.
3. FlashWorld generates the whole scene consistently from the photo; it is scale-matched
   to SHARP on the pixels both see.
4. Only FlashWorld splats that fill those holes, and that don't cover anything SHARP
   shows, are added, so the front view stays exactly SHARP's.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import settings
from .geometry import _quat_wxyz
from .base import check_cancelled, run_cancellable
from .gsplat_trainer import _write_gaussians_ply

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
RENDER_LONG_SIDE = 1024  # gap-finding renders (multiples of 16)
EDGE_LOG_DEPTH_JUMP = 0.04  # neighbouring depth ratio ~4%: a depth edge
NEEDLE_RATIO = 4.0  # fill splats longer than 4x their width are depth-edge streaks
GHOST_TOL = 1.08  # FlashWorld splats within 8% of its own visible surface = what it shows
THICKNESS_MAX = 1.35  # FlashWorld content up to 35% behind a SHARP surface = its thickness


def extended_parallax_available() -> tuple[bool, str | None]:
    from .flashworld_backend import flashworld_available

    ok, why = flashworld_available()
    if not ok:
        return False, why
    try:
        import gsplat  # noqa: F401
    except Exception:
        return False, "gsplat is not installed in this image."
    return True, None


@dataclass
class Splats:
    means: np.ndarray
    scales: np.ndarray
    quats: np.ndarray  # wxyz
    rgb: np.ndarray
    opacity: np.ndarray

    @staticmethod
    def load(path: Path) -> tuple["Splats", dict[str, Any]]:
        z = np.load(path)
        meta = {k: z[k].item() for k in ("side", "f_px", "width", "height")}
        s = Splats(z["means"], z["scales"], z["quats_wxyz"], z["rgb"], z["opacity"].reshape(-1))
        return s, meta

    def subset(self, keep: np.ndarray) -> "Splats":
        return Splats(*(a[keep] for a in (self.means, self.scales, self.quats, self.rgb, self.opacity)))

    @staticmethod
    def concat(parts: list["Splats"]) -> "Splats":
        return Splats(*(np.concatenate([getattr(p, f) for p in parts]) for f in
                        ("means", "scales", "quats", "rgb", "opacity")))


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1).astype(np.float32)


def _rot_y(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def _rot_x(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def _edge_splats(main: Splats, side: int) -> np.ndarray:
    """Layer-0 splats on a depth discontinuity: SHARP stretches those into rubber sheets."""
    z = np.log(np.maximum(main.means[: side * side, 2], 1e-4)).reshape(side, side)
    jump = np.zeros_like(z)
    jump[:, 1:] = np.maximum(jump[:, 1:], np.abs(z[:, 1:] - z[:, :-1]))
    jump[:, :-1] = np.maximum(jump[:, :-1], np.abs(z[:, 1:] - z[:, :-1]))
    jump[1:, :] = np.maximum(jump[1:, :], np.abs(z[1:, :] - z[:-1, :]))
    jump[:-1, :] = np.maximum(jump[:-1, :], np.abs(z[1:, :] - z[:-1, :]))
    edge = np.zeros(len(main.means), dtype=bool)
    edge[: side * side] = (jump > EDGE_LOG_DEPTH_JUMP).reshape(-1)
    return edge


def _quat_to_mats(q: np.ndarray) -> np.ndarray:
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], axis=1)


def rubber_sheet_splats(main: Splats, side: int, ratio: float = 3.0) -> np.ndarray:
    """SHARP's "rubber sheet": splats at a depth edge stretched back along the camera ray.

    They bridge foreground and background (the grey streaks behind heads when you look
    around) and would hide whatever the parallax views fill in. Seen from the photo's own
    camera they are edge-on, so dropping them barely changes the front view.
    """
    pix = _edge_splats(main, side)[: side * side]
    edge_px = np.concatenate([pix, pix])  # both SHARP layers at depth-edge pixels
    ray = main.means / np.maximum(np.linalg.norm(main.means, axis=-1, keepdims=True), 1e-9)
    rot = _quat_to_mats(main.quats)  # columns = the splat's local axes
    along = np.einsum("nij,ni->nj", rot, ray)  # ray component on each local axis
    sigma_ray = np.sqrt(np.sum((main.scales * along) ** 2, axis=-1))
    s_sorted = np.sort(main.scales, axis=-1)
    stretched = (sigma_ray > ratio * s_sorted[:, 1]) & (sigma_ray > 0.5 * s_sorted[:, 2])
    return edge_px & stretched


class _Renderer:
    def __init__(self, splats: Splats, gpu_index: int) -> None:
        import torch

        self.torch = torch
        self.device = torch.device(f"cuda:{max(0, min(gpu_index, torch.cuda.device_count() - 1))}")
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().to(self.device)  # noqa: E731
        self.means, self.scales, self.quats = t(splats.means), t(splats.scales), t(splats.quats)
        self.rgb, self.opacity = t(splats.rgb), t(splats.opacity)

    def render(self, c2w: np.ndarray, k: np.ndarray, w: int, h: int, keep: np.ndarray | None = None):
        from gsplat import rasterization

        torch = self.torch
        sel = slice(None) if keep is None else torch.from_numpy(keep).to(self.device)
        viewmat = torch.linalg.inv(torch.from_numpy(c2w).float().to(self.device))[None]
        with torch.no_grad():
            out, alpha, _ = rasterization(
                self.means[sel], self.quats[sel], self.scales[sel], self.opacity[sel], self.rgb[sel],
                viewmat, torch.from_numpy(k).float().to(self.device)[None], w, h,
                packed=False, render_mode="RGB+ED",
            )
        out = out[0].cpu().numpy()
        return out[..., :3].clip(0, 1), out[..., 3], alpha[0, ..., 0].cpu().numpy()

    def close(self) -> None:
        del self.means, self.scales, self.quats, self.rgb, self.opacity
        self.torch.cuda.empty_cache()


def _sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    vals = np.zeros(len(u), dtype=img.dtype)
    vals[ok] = img[vi[ok], ui[ok]]
    return vals, ok


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    import cv2

    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def plan_views_8(pivot_depth: float, deg: float) -> list[tuple[str, np.ndarray]]:
    """Left/right/up/down plus the four diagonals, swung around the pivot."""
    pivot = np.array([0.0, 0.0, pivot_depth], dtype=np.float32)
    back = np.array([0.0, 0.0, -pivot_depth], dtype=np.float32)
    t, p = math.radians(deg), math.radians(deg * 0.7)
    out = []
    for name, ry, rx in (
        ("left", t, 0), ("right", -t, 0), ("up", 0, -p), ("down", 0, p),
        ("up-left", t, -p), ("up-right", -t, -p), ("down-left", t, p), ("down-right", -t, p),
    ):
        rot = _rot_y(ry) @ _rot_x(rx)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = rot
        c2w[:3, 3] = pivot + rot @ back
        out.append((name, c2w))
    return out


def orbit_view(pivot_depth: float, deg: float) -> np.ndarray:
    """Camera turned `deg` around the pivot (OpenCV axes), still looking at it."""
    rot = _rot_y(math.radians(deg))
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = rot
    c2w[:3, 3] = np.array([0.0, 0.0, pivot_depth], dtype=np.float32) + rot @ np.array(
        [0.0, 0.0, -pivot_depth], dtype=np.float32
    )
    return c2w


def load_ply_splats(path: Path) -> Splats:
    """Standard 3DGS .ply (log scales, logit opacity, SH DC colour) -> Splats."""
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"].data
    quats = np.stack([v[f"rot_{i}"] for i in range(4)], -1).astype(np.float32)
    quats /= np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)
    return Splats(
        means=np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float32),
        scales=np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], -1)).astype(np.float32),
        quats=quats,
        rgb=np.clip(np.stack([v[f"f_dc_{i}"] for i in range(3)], -1) * 0.28209479177387814 + 0.5, 0, 1).astype(np.float32),
        opacity=(1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], np.float64)))).astype(np.float32),
    )


def _to_view(means: np.ndarray, c2w: np.ndarray, k: np.ndarray):
    cam = (means - c2w[:3, 3]) @ c2w[:3, :3]  # R^T (p - t), row form
    z = cam[:, 2]
    zs = np.maximum(z, 1e-4)
    return k[0, 0] * cam[:, 0] / zs + k[0, 2], k[1, 1] * cam[:, 1] / zs + k[1, 2], z


def _write_splats(path: Path, s: Splats) -> None:
    op = np.clip(s.opacity, 1e-4, 1 - 1e-4)
    _write_gaussians_ply(
        path,
        means=s.means.astype(np.float32),
        colors_rgb=s.rgb.astype(np.float32),
        opacities_logit=np.log(op / (1 - op)).astype(np.float32),
        scales_log=np.log(np.maximum(s.scales, 1e-8)).astype(np.float32),
        quats_wxyz=s.quats.astype(np.float32),
    )


@dataclass
class DepthAlign:
    """FlashWorld depth -> SHARP depth. FlashWorld's scale is arbitrary and its depth
    layout differs from SHARP's (e.g. the background compressed), so one scale factor
    leaves people and background at different relative depths. This is a monotone
    mapping of depth (log SHARP/FlashWorld ratio by FlashWorld depth) plus a smooth,
    low-resolution correction across the photo, clamped to ±30%."""

    knots: np.ndarray  # log FlashWorld depth
    ratios: np.ndarray  # log(SHARP / FlashWorld) at those depths
    resid: np.ndarray  # low-res log correction map over the photo
    global_log: float
    wr: int
    hr: int

    def log_ratio(self, z: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        out = np.full(len(z), self.global_log, dtype=np.float64)
        front = z > 1e-3
        if not front.any():
            return out
        lz = np.log(z[front])
        r = np.interp(lz, self.knots, self.ratios)  # constant past the ends
        rh, rw = self.resid.shape
        # bilinear lookup; outside the photo the border value continues
        x = np.clip(u[front] / self.wr * rw - 0.5, 0, rw - 1)
        y = np.clip(v[front] / self.hr * rh - 0.5, 0, rh - 1)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        x1, y1 = np.minimum(x0 + 1, rw - 1), np.minimum(y0 + 1, rh - 1)
        fx, fy = x - x0, y - y0
        res = (
            self.resid[y0, x0] * (1 - fx) * (1 - fy) + self.resid[y0, x1] * fx * (1 - fy)
            + self.resid[y1, x0] * (1 - fx) * fy + self.resid[y1, x1] * fx * fy
        )
        out[front] = r + res
        return out


def _iqr_pct(x: np.ndarray) -> float:
    q25, q75 = np.percentile(x, [25, 75])
    return 100 * (math.exp(q75 - q25) - 1)


def fit_depth_align(d_sharp: np.ndarray, d_fw: np.ndarray, known: np.ndarray, wr: int, hr: int) -> DepthAlign:
    import cv2

    lx = np.log(d_fw[known])
    ly = np.log(d_sharp[known]) - lx
    global_log = float(np.median(ly))
    # depth-dependent ratio: medians in 16 FlashWorld-depth quantile bins
    edges = np.quantile(lx, np.linspace(0, 1, 17))
    knots, ratios = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (lx >= a) & (lx <= b)
        if int(m.sum()) >= 200:
            knots.append(float(np.median(lx[m])))
            ratios.append(float(np.median(ly[m])))
    if len(knots) < 2:
        knots, ratios = [float(np.median(lx)) - 1, float(np.median(lx)) + 1], [global_log, global_log]
    k = np.asarray(knots)
    r = np.asarray(ratios)
    if len(r) >= 3:  # light smoothing, then keep SHARP depth non-decreasing in FlashWorld depth
        r = np.convolve(np.pad(r, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    r = np.maximum.accumulate(k + r) - k
    after_depth = ly - np.interp(lx, k, r)

    # smooth correction across the photo from what the depth mapping left over
    res_full = np.zeros((hr, wr), np.float32)
    w_full = known.astype(np.float32)
    res_full[known] = after_depth
    small = (max(8, wr // 16), max(6, hr // 16))
    num = cv2.resize(res_full * w_full, small, interpolation=cv2.INTER_AREA)
    den = cv2.resize(w_full, small, interpolation=cv2.INTER_AREA)
    sigma = max(small) / 10
    num = cv2.GaussianBlur(num, (0, 0), sigma)
    den = cv2.GaussianBlur(den, (0, 0), sigma)
    resid = np.where(den > 1e-3, num / np.maximum(den, 1e-6), 0.0)
    resid = np.clip(resid, -math.log(1.3), math.log(1.3)).astype(np.float32)
    align = DepthAlign(k, r, resid, global_log, wr, hr)

    ys, xs = np.nonzero(known)
    final = ly - align.log_ratio(d_fw[known].astype(np.float64), xs + 0.5, ys + 0.5)
    used = _iqr_pct(final) < _iqr_pct(after_depth) - 1.0  # only if it clearly helps
    if not used:
        align.resid = np.zeros_like(resid)
    logger.info(
        "FlashWorld -> SHARP depth: one scale %.4f would leave %.1f%% spread; by depth %.1f%%; "
        "regional correction %.1f%% (%s) (%d pixels, ratio %.3f..%.3f across depths)",
        math.exp(global_log), _iqr_pct(ly), _iqr_pct(after_depth), _iqr_pct(final),
        "used" if used else "not used", int(known.sum()), math.exp(r.min()), math.exp(r.max()),
    )
    return align


def snap_curtain(
    main: Splats, side: int, win: int = 7, min_range: float = 0.25, frac: float = 0.25
) -> tuple[Splats, np.ndarray]:
    """SHARP's smears at depth edges: splats whose depth lies between the foreground and
    the background around them (a curtain of normal-sized splats bridging the two, seen
    as streaks from the side). Each is slid along its own camera ray to the nearer of the
    two depths (and resized to match), so the photo view stays exactly the same while
    the streaks disappear. Either layer, at pixels whose neighbourhood spans > ~28% in
    depth. Returns the snapped splats and which ones moved.

    The ~28% depth jump keeps it to object boundaries (people against the background),
    not foliage: on a test photo it moves ~3% of splats and changes the photo view by
    under 1/255 on average (only draw order at the edges changes)."""
    import cv2

    n = side * side
    lz0 = np.log(np.maximum(main.means[:n, 2], 1e-4)).reshape(side, side).astype(np.float32)
    kernel = np.ones((win, win), np.uint8)
    lo, hi = cv2.erode(lz0, kernel).reshape(-1), cv2.dilate(lz0, kernel).reshape(-1)
    rng = hi - lo
    moved = np.zeros(len(main.means), dtype=bool)
    factor = np.ones(len(main.means), dtype=np.float32)
    for layer in range(len(main.means) // n):
        sl = slice(layer * n, (layer + 1) * n)
        lz = np.log(np.maximum(main.means[sl, 2], 1e-4))
        between = (rng > min_range) & (lz - lo > frac * rng) & (hi - lz > frac * rng)
        # layer 0 goes to the nearer side; the second layer (what's hidden behind the
        # surface) only ever moves back, never in front of the visible surface
        target = np.where(lz - lo < hi - lz, lo, hi) if layer == 0 else hi
        moved[sl] = between
        factor[sl] = np.where(between, np.exp(target - lz), 1.0)
    snapped = Splats(main.means * factor[:, None], main.scales * factor[:, None], main.quats, main.rgb, main.opacity)
    return snapped, moved


def render_intrinsics(w0: int, h0: int, f_px: float) -> tuple[np.ndarray, int, int]:
    """Gap-finding render size (long side <= 1024, multiples of 16) and its intrinsics."""
    s = RENDER_LONG_SIDE / max(w0, h0)
    wr = max(16, int(round(w0 * min(1.0, s) / 16)) * 16)
    hr = max(16, int(round(h0 * min(1.0, s) / 16)) * 16)
    fx, fy = f_px * wr / w0, f_px * hr / h0
    return np.array([[fx, 0, wr / 2], [0, fy, hr / 2], [0, 0, 1]], dtype=np.float32), wr, hr


def merge_flashworld(
    main: Splats,
    meta: dict[str, Any],
    fw: Splats,
    strength: str,
    gpu_index: int,
    output_ply_path: Path,
    debug_dir: Path,
) -> dict[str, Any]:
    """SHARP for everything the photo shows, FlashWorld only for what it can't see.

    1. FlashWorld is aligned to SHARP by depth (see DepthAlign).
    2. Ghosts are dropped: whatever FlashWorld itself shows from the photo's viewpoint
       where SHARP has content too is SHARP's (FlashWorld's copy would float beside it).
       What's left is FlashWorld's hidden content (behind things: the sides and backs of
       people), past the frame edges and, for the orbit, behind the camera.
    3. Gaps are found by rendering SHARP from 8 views swung around FlashWorld's own orbit
       centre, i.e. the views FlashWorld actually generated. Kept: FlashWorld splats in a
       gap of one of them (orbit: anything the photo can't see), never in front of a SHARP
       surface.
    4. SHARP's smears at depth edges are removed so they don't hide the fill.
    Writes the merged .ply and debug renders; returns stats.
    """
    from .flashworld_backend import ORBIT, RANGE_DEG

    orbit = strength == ORBIT
    fw_deg = 360.0 if orbit else RANGE_DEG.get(strength, 25.0)
    side, f_px = int(meta["side"]), float(meta["f_px"])
    k_r, wr, hr = render_intrinsics(int(meta["width"]), int(meta["height"]), f_px)
    eye = np.eye(4, dtype=np.float32)
    edge = _edge_splats(main, side)
    main, curtain = snap_curtain(main, side)  # photo view unchanged; no streaks from the side

    renderer = _Renderer(main, gpu_index)
    try:
        _, d0, a0 = renderer.render(eye, k_r, wr, hr)
    finally:
        renderer.close()
    fr = _Renderer(fw, gpu_index)
    try:
        _, dfw, afw = fr.render(eye, k_r, wr, hr)
    finally:
        fr.close()

    known = (a0 > 0.95) & (afw > 0.95) & (d0 > 1e-4) & (dfw > 1e-4)
    if int(known.sum()) < 1000:
        raise RuntimeError("FlashWorld and SHARP barely overlap in the photo view; cannot align them.")
    align = fit_depth_align(d0, dfw, known, wr, hr)

    # Ghosts, in FlashWorld's own coordinates (aligning only slides splats along their
    # photo-view rays, so this doesn't change)
    u, v, z = _to_view(fw.means, eye, k_r)
    dfw_s, in_frame = _sample(dfw.astype(np.float32), u, v)
    afw_s, _ = _sample(afw.astype(np.float32), u, v)
    a0_s, _ = _sample(a0.astype(np.float32), u, v)
    front = in_frame & (z > 1e-3)
    # (8%: rendered depth is an average, so surface splats on slopes / at silhouettes sit
    # a little behind it; real thickness behind a surface is usually more than that)
    fw_shows = front & (afw_s > 0.5) & (z <= GHOST_TOL * dfw_s)
    ghost = fw_shows & (a0_s > 0.5)

    factor = np.exp(align.log_ratio(z.astype(np.float64), u, v)).astype(np.float32)
    fw = Splats(fw.means * factor[:, None], fw.scales * factor[:, None], fw.quats, fw.rgb, fw.opacity)

    # FlashWorld orbited a point 1.0 (its units) in front of the camera
    cx, cy = float(k_r[0, 2]), float(k_r[1, 2])
    pivot_fw = float(np.exp(align.log_ratio(np.array([1.0]), np.array([cx]), np.array([cy])))[0])
    centre = (a0 > 0.5)[hr * 7 // 20: hr * 13 // 20, wr * 7 // 20: wr * 13 // 20]
    centre_d = d0[hr * 7 // 20: hr * 13 // 20, wr * 7 // 20: wr * 13 // 20][centre]
    centre_depth = float(np.median(centre_d)) if centre_d.size > 100 else float(np.median(d0[a0 > 0.5]))
    pivot = float(np.clip(pivot_fw, 0.3 * centre_depth, 3.0 * centre_depth))
    logger.info(
        "Gap checks orbit %.2f (FlashWorld's orbit centre %.2f; SHARP's depth at the photo centre %.2f)",
        pivot, pivot_fw, centre_depth,
    )

    # the orbit is checked from the front (±50°): beyond that SHARP has nothing to protect
    views = plan_views_8(pivot, (50.0 if orbit else fw_deg) * 0.85)
    renderer = _Renderer(main, gpu_index)
    view_data = []
    try:
        for name, c2w in views:
            rgb, depth, alpha = renderer.render(c2w, k_r, wr, hr)
            _, _, a_ne = renderer.render(c2w, k_r, wr, hr, keep=~edge)
            hole = _dilate(a_ne < 0.5, max(2, wr // 160))
            view_data.append((name, c2w, rgb, depth, alpha, hole))
            logger.info("Parallax view '%s': %.1f%% of the frame has no SHARP content", name, 100 * hole.mean())
    finally:
        renderer.close()

    fills = np.zeros(len(fw.means), dtype=bool)
    covers = np.zeros(len(fw.means), dtype=bool)
    for _name, c2w, _rgb, depth, alpha, hole in view_data:
        vu, vv, vz = _to_view(fw.means, c2w, k_r)
        in_hole, vin = _sample(hole.astype(np.uint8), vu, vv)
        d_s, _ = _sample(depth.astype(np.float32), vu, vv)
        a_s, _ = _sample(alpha.astype(np.float32), vu, vv)
        vfront = vin & (vz > 1e-3)
        fills |= vfront & in_hole.astype(bool)
        covers |= vfront & ~in_hole.astype(bool) & (a_s > 0.5) & (vz < 0.97 * d_s)
    u, v, z = _to_view(fw.means, eye, k_r)
    d_f, in_frame = _sample(d0.astype(np.float32), u, v)
    a_f, _ = _sample(a0.astype(np.float32), u, v)
    covers |= in_frame & (z > 1e-3) & (a_f > 0.5) & (z < 0.97 * d_f)
    # FlashWorld's pixel-aligned splats stretch into needles at its own depth edges
    s_sorted = np.sort(fw.scales, axis=-1)
    needle = s_sorted[:, 2] > NEEDLE_RATIO * np.maximum(s_sorted[:, 1], 1e-9)
    # The subject's own thickness: just behind a SHARP surface in the photo view (its
    # sides and back). From the side it may hide SHARP's background behind the subject,
    # which is right, so the "never in front of SHARP" rule doesn't apply to it.
    thickness = in_frame & (z > 1e-3) & (a_f > 0.5) & (z > 1.05 * d_f) & (z < THICKNESS_MAX * d_f)
    usable = ~ghost & ~needle & (fw.opacity > 0.01)
    if orbit:
        seen = in_frame & (z > 1e-3) & (a_f > 0.5) & (z < 1.05 * d_f)
        keep = usable & ((~covers & (fills | ~seen)) | thickness)
    else:
        keep = usable & (fw.means[:, 2] > 0.05 * pivot) & ((fills & ~covers) | (fills & thickness))
    new = fw.subset(keep)
    smear = rubber_sheet_splats(main, side)  # stretched edge-on splats: invisible from the front
    base = main.subset(~smear)
    stats = {
        "flashworld_splats": int(len(fw.means)),
        "added": int(keep.sum()),
        "ghosts_dropped": int((ghost & fills).sum()),
        "thickness_added": int((keep & thickness & covers).sum()),
        "cover_sharp_dropped": int((fills & covers & ~ghost & ~thickness).sum()),
        "needles_dropped": int((fills & ~covers & ~ghost & needle).sum()),
        "smear_splats_snapped": int(curtain.sum()),
        "stretched_removed": int(smear.sum()),
        "gap_pivot": round(pivot, 3),
        "_keep": keep,  # per FlashWorld splat (for replay / tests; not JSON)
        "_snapped_main": main,
    }
    logger.info(
        "FlashWorld fill: %d of %d splats added (%d as the subject's thickness behind SHARP's "
        "surfaces); dropped %d ghosts of what SHARP shows, %d that would cover SHARP, %d needles. "
        "SHARP: %d smear splats at depth edges snapped to the surface, %d stretched ones removed",
        stats["added"], stats["flashworld_splats"], stats["thickness_added"], stats["ghosts_dropped"],
        stats["cover_sharp_dropped"], stats["needles_dropped"], stats["smear_splats_snapped"],
        stats["stretched_removed"],
    )
    merged = Splats.concat([base, new])
    _write_splats(output_ply_path, merged)

    # "SHARP alone | gaps | FlashWorld (aligned) | merged", for the Logs download
    try:
        out_dir = debug_dir / "parallax_views"
        out_dir.mkdir(parents=True, exist_ok=True)
        cams = [(name, c2w, rgb, hole) for name, c2w, rgb, _d, _a, hole in view_data[:4]]
        if orbit:
            cams += [(f"orbit_{deg}", orbit_view(pivot, deg), None, None) for deg in (90, 180, 270)]
        mr, fwr, sr = _Renderer(merged, gpu_index), _Renderer(fw, gpu_index), _Renderer(main, gpu_index)
        rows = []
        try:
            for name, c2w, rgb, hole in cams:
                if rgb is None:
                    rgb, _, _ = sr.render(c2w, k_r, wr, hr)
                overlay = rgb.copy()
                if hole is not None:
                    overlay[hole] = overlay[hole] * 0.4 + np.array([1.0, 0.1, 0.1]) * 0.6
                fw_only, _, _ = fwr.render(c2w, k_r, wr, hr)
                after, _, _ = mr.render(c2w, k_r, wr, hr)
                rows.append(np.concatenate([rgb, overlay, fw_only, after], axis=1))
                Image.fromarray((np.clip(after, 0, 1) * 255).astype(np.uint8)).save(out_dir / f"{name}.jpg", quality=90)
        finally:
            for r in (mr, fwr, sr):
                r.close()
        Image.fromarray((np.clip(np.concatenate(rows, 0), 0, 1) * 255).astype(np.uint8)).save(
            debug_dir / "debug_views.jpg", quality=85
        )
    except Exception as exc:
        logger.warning("Could not save parallax debug renders: %s", exc)
    return stats


INTERMEDIATES_DIR = "intermediates"


def _flashworld_fill(
    image_path: Path,
    output_ply_path: Path,
    params: dict[str, Any],
    main: Splats,
    meta: dict[str, Any],
    sharp_npz: Path,
    tmp_dir: Path,
    report: Any,
) -> None:
    """Run FlashWorld (optionally keeping its output and SHARP's for replay), then merge."""
    from .flashworld_backend import ORBIT, RANGE_DEG, run_flashworld

    cancel = params.get("_cancel_event")
    gpu_index = int(params.get("gpu_index") or 0)
    strength = str(params.get("parallax_strength", "standard"))
    orbit = strength == ORBIT
    scene_dir = output_ply_path.parent

    report(15, "Running FlashWorld for a consistent fill (first run downloads ~50 GB)...")
    fw_ply = tmp_dir / "flashworld.ply"
    fw_meta = run_flashworld(
        image_path, fw_ply, gpu_index=gpu_index, deg=360.0 if orbit else RANGE_DEG.get(strength, 25.0),
        prompt=str(params.get("prompt") or "").strip(), cancel=cancel,
        progress_cb=params.get("_progress_cb"), focal_px=float(meta["f_px"]), pct_range=(15, 75),
        orbit=orbit,
    )
    check_cancelled(cancel)
    if params.get("keep_intermediates"):
        import shutil

        keep_dir = scene_dir / INTERMEDIATES_DIR
        keep_dir.mkdir(exist_ok=True)
        shutil.copyfile(sharp_npz, keep_dir / "sharp.npz")
        shutil.copyfile(fw_ply, keep_dir / "flashworld.ply")
        (keep_dir / "flashworld_meta.json").write_text(json.dumps(fw_meta, indent=2), encoding="utf-8")
        (keep_dir / "params.json").write_text(json.dumps(
            {"parallax_strength": strength, "prompt": params.get("prompt") or ""}, indent=2
        ), encoding="utf-8")
        logger.info("Kept SHARP and FlashWorld outputs in %s for replay", keep_dir)

    report(78, "Aligning FlashWorld to SHARP and finding SHARP's gaps...")
    merge_flashworld(main, meta, load_ply_splats(fw_ply), strength, gpu_index, output_ply_path, scene_dir)
    report(98, "Saved the merged splat")


def run_extended_parallax(
    image_path: Path,
    output_ply_path: Path,
    params: dict[str, Any],
    sharp_env: dict[str, str],
) -> None:
    progress_cb = params.get("_progress_cb")
    cancel = params.get("_cancel_event")

    def report(pct: int, msg: str) -> None:
        if callable(progress_cb):
            progress_cb(pct, msg)
        else:
            check_cancelled(cancel)

    def sharp(images: list[Path], out: Path) -> None:
        cmd = [sys.executable, "-m", "backend.app.backends.sharp_gaussians_worker", "--out", str(out)]
        if settings.SHARP_CHECKPOINT:
            cmd += ["--checkpoint", settings.SHARP_CHECKPOINT]
        proc = run_cancellable(cmd + [str(p) for p in images], cancel, cwd=str(REPO_ROOT), env=sharp_env)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
            raise RuntimeError(f"SHARP worker failed (exit {proc.returncode}): {tail}")

    with tempfile.TemporaryDirectory(prefix="splatter_parallax_") as tmp:
        tmp_dir = Path(tmp)
        report(10, "Running Apple SHARP on the photo...")
        staged = tmp_dir / f"main{image_path.suffix.lower() or '.png'}"
        staged.write_bytes(image_path.read_bytes())
        sharp([staged], tmp_dir)
        main, meta = Splats.load(tmp_dir / f"{staged.stem}.npz")
        side, f_px, w0, h0 = int(meta["side"]), float(meta["f_px"]), int(meta["width"]), int(meta["height"])

        logger.info(
            "Extended parallax: %d SHARP splats (%dx%d grid, 2 layers), photo %dx%d",
            len(main.means), side, side, w0, h0,
        )
        _flashworld_fill(
            image_path, output_ply_path, params, main, meta, tmp_dir / f"{staged.stem}.npz",
            tmp_dir, report,
        )


def _replay(argv: list[str]) -> int:
    """Re-run only the merge from kept files (no SHARP or FlashWorld run):

        python -m backend.app.backends.extended_parallax replay DIR [--strength max] [--gpu 0]

    DIR holds sharp.npz and flashworld.ply (a scene's intermediates/ folder). Writes
    DIR/replay/merged.ply plus debug_views.jpg and parallax_views/ there.
    """
    import argparse

    ap = argparse.ArgumentParser(prog="extended_parallax replay")
    ap.add_argument("dir", type=Path)
    ap.add_argument("--strength", default="")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    strength = args.strength
    if not strength and (args.dir / "params.json").is_file():
        strength = json.loads((args.dir / "params.json").read_text(encoding="utf-8")).get("parallax_strength", "")
    main, meta = Splats.load(args.dir / "sharp.npz")
    out = args.dir / "replay"
    out.mkdir(exist_ok=True)
    stats = merge_flashworld(
        main, meta, load_ply_splats(args.dir / "flashworld.ply"), strength or "standard",
        args.gpu, out / "merged.ply", out,
    )
    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("_")}, indent=2))
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "replay":
        sys.exit(_replay(sys.argv[2:]))
    print("usage: python -m backend.app.backends.extended_parallax replay DIR [--strength S] [--gpu N]")
    sys.exit(2)
