"""SHARP "extended parallax": fill what the photo can't see from a few nearby viewpoints.

1. SHARP on the photo -> Gaussians in its camera frame.
2. Render them from 4 cameras swung left/right/up/down around the subject. The holes
   in those renders (frame edges, and gaps behind foreground objects once SHARP's
   stretched depth-edge splats are ignored) are what a viewer would see missing.
3. MOSS-Image AnyPaint inpaints just those holes, keeping every rendered pixel.
4. SHARP on each completed view; its depth scale is aligned to the main splat using
   the pixels that were already known, and it is placed at the known camera pose.
5. Only new splats that fill holes, and that don't cover anything in the original
   view, are added, so the front view stays exactly SHARP's.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from ..config import settings
from .geometry import _quat_wxyz
from .base import check_cancelled, run_cancellable
from .gsplat_trainer import _write_gaussians_ply

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
MOSS_PYTHON = Path(os.getenv("SPLATTER_MOSS_PYTHON", "/opt/moss-venv/bin/python"))
ANYPAINT_DIR = Path(os.getenv("SPLATTER_ANYPAINT_DIR", "/opt/moss-anypaint"))
RENDER_LONG_SIDE = 1024  # AnyPaint canvas (multiples of 16)
EDGE_LOG_DEPTH_JUMP = 0.04
NEEDLE_RATIO = 4.0  # fill splats longer than 4x their width are depth-edge streaks  # neighbouring depth ratio ~4%: a depth edge
DEFAULT_PROMPT = (
    "a natural photograph, seamless continuation of the same scene, consistent lighting, "
    "perspective and detail"
)
STRENGTH_DEG = {"subtle": 10.0, "standard": 15.0, "wide": 22.0}


def extended_parallax_available() -> tuple[bool, str | None]:
    if not MOSS_PYTHON.exists() or not (ANYPAINT_DIR / "pipeline.py").exists():
        return False, "MOSS AnyPaint runtime is not installed in this image (rebuild it)."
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


def plan_views(pivot_depth: float, deg: float) -> list[tuple[str, np.ndarray]]:
    """Cameras swung around a pivot on the optical axis (OpenCV: +y down, +z forward)."""
    pivot = np.array([0.0, 0.0, pivot_depth], dtype=np.float32)
    back = np.array([0.0, 0.0, -pivot_depth], dtype=np.float32)
    t, p = math.radians(deg), math.radians(deg * 0.7)
    out = []
    for name, rot in (("left", _rot_y(t)), ("right", _rot_y(-t)), ("up", _rot_x(-p)), ("down", _rot_x(p))):
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = rot
        c2w[:3, 3] = pivot + rot @ back
        out.append((name, c2w))
    return out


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


def _flashworld_fill(
    image_path: Path,
    output_ply_path: Path,
    params: dict[str, Any],
    main: Splats,
    side: int,
    f_px: float,
    k_r: np.ndarray,
    wr: int,
    hr: int,
    pivot: float,
    edge: np.ndarray,
    tmp_dir: Path,
    report: Any,
) -> None:
    """SHARP for everything the photo shows, FlashWorld only where SHARP has nothing.

    FlashWorld generates the whole scene consistently (one model, all views), but at
    704x480 it is much softer than SHARP. Its splats are scale-matched to SHARP on the
    pixels both see, then kept only where they fill a gap in one of 8 nearby views and
    never sit in front of a SHARP surface in any of them.
    """
    from .flashworld_backend import RANGE_DEG, run_flashworld

    cancel = params.get("_cancel_event")
    gpu_index = int(params.get("gpu_index") or 0)
    fw_deg = RANGE_DEG.get(str(params.get("parallax_strength", "standard")), 25.0)
    scene_dir = output_ply_path.parent

    report(15, "Running FlashWorld for a consistent fill (first run downloads ~50 GB)...")
    fw_ply = tmp_dir / "flashworld.ply"
    run_flashworld(
        image_path, fw_ply, gpu_index=gpu_index, deg=fw_deg,
        prompt=str(params.get("prompt") or "").strip(), cancel=cancel,
        progress_cb=params.get("_progress_cb"), focal_px=f_px, pct_range=(15, 75),
    )
    check_cancelled(cancel)
    fw = load_ply_splats(fw_ply)

    report(78, "Finding SHARP's gaps and aligning FlashWorld to the photo...")
    views = plan_views_8(pivot, fw_deg * 0.85)
    eye = np.eye(4, dtype=np.float32)
    renderer = _Renderer(main, gpu_index)
    try:
        _, d0, a0 = renderer.render(eye, k_r, wr, hr)
        view_data = []
        for name, c2w in views:
            rgb, depth, alpha = renderer.render(c2w, k_r, wr, hr)
            _, _, a_ne = renderer.render(c2w, k_r, wr, hr, keep=~edge)
            hole = _dilate(a_ne < 0.5, max(2, wr // 160))
            view_data.append((name, c2w, rgb, depth, alpha, hole))
            logger.info("Parallax view '%s': %.1f%% of the frame has no SHARP content", name, 100 * hole.mean())
    finally:
        renderer.close()
    fr = _Renderer(fw, gpu_index)
    try:
        _, dfw, afw = fr.render(eye, k_r, wr, hr)
    finally:
        fr.close()

    # FlashWorld's scene scale is arbitrary: match it to SHARP's metric depth
    known = (a0 > 0.95) & (afw > 0.95) & (d0 > 1e-4) & (dfw > 1e-4)
    if int(known.sum()) < 1000:
        raise RuntimeError("FlashWorld and SHARP barely overlap in the photo view; cannot align them.")
    log_ratio = np.log(d0[known] / dfw[known])
    scale = float(np.exp(np.median(log_ratio)))
    q25, q75 = np.percentile(log_ratio, [25, 75])
    logger.info(
        "FlashWorld -> SHARP depth scale %.4f (interquartile spread %.1f%%, %d pixels)",
        scale, 100 * (math.exp(q75 - q25) - 1), int(known.sum()),
    )
    fw.means = fw.means * scale
    fw.scales = fw.scales * scale

    fills = np.zeros(len(fw.means), dtype=bool)
    covers = np.zeros(len(fw.means), dtype=bool)
    for name, c2w, _rgb, depth, alpha, hole in view_data:
        u, v, z = _to_view(fw.means, c2w, k_r)
        in_hole, in_frame = _sample(hole.astype(np.uint8), u, v)
        d_s, _ = _sample(depth.astype(np.float32), u, v)
        a_s, _ = _sample(alpha.astype(np.float32), u, v)
        front = z > 1e-3
        fills |= in_frame & front & in_hole.astype(bool)
        covers |= in_frame & front & ~in_hole.astype(bool) & (a_s > 0.5) & (z < 0.97 * d_s)
    u, v, z = _to_view(fw.means, eye, k_r)
    d_f, in_frame = _sample(d0.astype(np.float32), u, v)
    a_f, _ = _sample(a0.astype(np.float32), u, v)
    covers |= in_frame & (z > 1e-3) & (a_f > 0.5) & (z < 0.97 * d_f)
    # FlashWorld's pixel-aligned splats stretch into needles at its own depth edges
    # (the dark streaks along arms/legs); fill content never needs those.
    s_sorted = np.sort(fw.scales, axis=-1)
    needle = s_sorted[:, 2] > NEEDLE_RATIO * np.maximum(s_sorted[:, 1], 1e-9)
    keep = fills & ~covers & ~needle & (fw.means[:, 2] > 0.05 * pivot) & (fw.opacity > 0.01)
    new = fw.subset(keep)
    sheet = rubber_sheet_splats(main, side)
    base = main.subset(~sheet)
    logger.info(
        "FlashWorld fill: %d of %d splats added (%d fill gaps but would cover SHARP, "
        "%d needles dropped); removed %d rubber-sheet splats",
        len(new.means), len(fw.means), int((fills & covers).sum()),
        int((fills & ~covers & needle).sum()), int(sheet.sum()),
    )
    merged = Splats.concat([base, new])

    report(95, "Saving the merged splat...")
    _write_splats(output_ply_path, merged)
    # "SHARP alone | gaps | SHARP + FlashWorld" for 4 views, for the Logs download
    try:
        out_dir = scene_dir / "parallax_views"
        out_dir.mkdir(exist_ok=True)
        mr = _Renderer(merged, gpu_index)
        rows = []
        try:
            for name, c2w, rgb, _d, _a, hole in view_data[:4]:
                after, _, _ = mr.render(c2w, k_r, wr, hr)
                overlay = rgb.copy()
                overlay[hole] = overlay[hole] * 0.4 + np.array([1.0, 0.1, 0.1]) * 0.6
                rows.append(np.concatenate([rgb, overlay, after], axis=1))
                Image.fromarray((after * 255).astype(np.uint8)).save(out_dir / f"{name}.jpg", quality=90)
        finally:
            mr.close()
        Image.fromarray((np.concatenate(rows, 0) * 255).astype(np.uint8)).save(
            scene_dir / "debug_views.jpg", quality=85
        )
    except Exception as exc:
        logger.warning("Could not save parallax debug renders: %s", exc)


def run_extended_parallax(
    image_path: Path,
    output_ply_path: Path,
    params: dict[str, Any],
    sharp_env: dict[str, str],
) -> None:
    progress_cb = params.get("_progress_cb")
    cancel = params.get("_cancel_event")
    gpu_index = int(params.get("gpu_index") or 0)
    deg = STRENGTH_DEG.get(str(params.get("parallax_strength", "standard")), 15.0)
    prompt = str(params.get("prompt") or "").strip() or DEFAULT_PROMPT
    seed = int(params.get("seed", 23))
    scene_dir = output_ply_path.parent

    def report(pct: int, msg: str) -> None:
        if callable(progress_cb):
            progress_cb(pct, msg)
        else:
            check_cancelled(cancel)

    def sharp(images: list[Path], out: Path, f_px: float = 0.0) -> None:
        cmd = [sys.executable, "-m", "backend.app.backends.sharp_gaussians_worker", "--out", str(out)]
        if f_px > 0:
            cmd += ["--f-px", f"{f_px:.4f}"]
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

        # Render size for AnyPaint: long side <= 1024, multiples of 16
        s = RENDER_LONG_SIDE / max(w0, h0)
        wr = max(16, int(round(w0 * min(1.0, s) / 16)) * 16)
        hr = max(16, int(round(h0 * min(1.0, s) / 16)) * 16)
        fx, fy = f_px * wr / w0, f_px * hr / h0
        k_r = np.array([[fx, 0, wr / 2], [0, fy, hr / 2], [0, 0, 1]], dtype=np.float32)

        solid = main.opacity[: side * side] > 0.5
        z0 = main.means[: side * side, 2][solid]
        pivot = float(np.median(z0)) if len(z0) > 100 else float(np.median(main.means[:, 2]))
        edge = _edge_splats(main, side)

        method = str(params.get("parallax_method", "flashworld")).lower()
        if method == "flashworld":
            from .flashworld_backend import FlashWorldBackend

            ok, why = FlashWorldBackend().check_availability()
            if ok:
                _flashworld_fill(
                    image_path, output_ply_path, params, main, side, f_px, k_r, wr, hr,
                    pivot, edge, tmp_dir, report,
                )
                return
            logger.warning("FlashWorld fill unavailable (%s); using MOSS AnyPaint", why)

        views = plan_views(pivot, deg)
        logger.info(
            "Extended parallax: %d main splats, pivot depth %.2f, ±%.0f° views, %d depth-edge splats, render %dx%d",
            len(main.means), pivot, deg, int(edge.sum()), wr, hr,
        )

        report(20, "Finding what the photo can't see from nearby viewpoints...")
        renderer = _Renderer(main, gpu_index)
        try:
            _, d0, a0 = renderer.render(np.eye(4, dtype=np.float32), k_r, wr, hr)
            jobs, view_data = [], []
            for name, c2w in views:
                rgb, depth, _ = renderer.render(c2w, k_r, wr, hr)
                _, _, a_ne = renderer.render(c2w, k_r, wr, hr, keep=~edge)
                hole = _dilate(a_ne < 0.5, max(2, wr // 160))
                frac = float(hole.mean())
                logger.info("Parallax view '%s': %.1f%% of the frame needs filling", name, 100 * frac)
                if frac < 0.002:
                    continue
                src = tmp_dir / f"{name}_src.png"
                msk = tmp_dir / f"{name}_mask.png"
                Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(src)
                Image.fromarray((hole * 255).astype(np.uint8)).save(msk)
                jobs.append({"source": str(src), "mask": str(msk), "out": str(tmp_dir / f"{name}.png")})
                view_data.append((name, c2w, rgb, depth, hole, a_ne))
        finally:
            renderer.close()
        check_cancelled(cancel)
        if not jobs:
            logger.info("Extended parallax: nothing to fill; using the plain SHARP splat")

        if jobs:
            report(30, f"Inpainting {len(jobs)} parallax views with MOSS AnyPaint "
                       "(first run downloads the model, ~30 GB)...")
            spec = tmp_dir / "anypaint_jobs.json"
            spec.write_text(json.dumps({"prompt": prompt, "seed": seed, "steps": 8, "jobs": jobs}), encoding="utf-8")
            env = dict(sharp_env)
            env.setdefault("HF_HOME", str(settings.CACHE_DIR / "huggingface"))
            env["SPLATTER_ANYPAINT_DIR"] = str(ANYPAINT_DIR)
            env.pop("PYTHONPATH", None)  # the MOSS venv must not see the app's packages

            def poll() -> None:
                done = sum(1 for j in jobs if Path(j["out"]).exists())
                report(30 + int(40 * done / len(jobs)), f"MOSS AnyPaint: {done}/{len(jobs)} views inpainted")

            proc = run_cancellable(
                [str(MOSS_PYTHON), str(Path(__file__).with_name("anypaint_worker.py")), "--jobs", str(spec)],
                cancel, on_poll=poll, cwd=str(tmp_dir), env=env,
            )
            if proc.returncode != 0:
                errors = [l[6:] for l in (proc.stdout or "").splitlines() if l.startswith("ERROR ")]
                tail = errors[-1] if errors else (proc.stderr or proc.stdout or "").strip()[-2000:]
                raise RuntimeError(f"MOSS AnyPaint failed (exit {proc.returncode}): {tail}")

            # Keep every known pixel exactly; blend only a soft seam into the fill
            painted_paths, rows = [], []
            out_dir = scene_dir / "parallax_views"
            out_dir.mkdir(exist_ok=True)
            for (name, _c2w, rgb, _d, hole, _a), job in zip(view_data, jobs):
                gen = np.asarray(Image.open(job["out"]).convert("RGB").resize((wr, hr)), np.float32) / 255.0
                soft = np.asarray(
                    Image.fromarray((hole * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)),
                    np.float32,
                )[..., None] / 255.0
                soft = np.maximum(soft, hole[..., None].astype(np.float32))
                comp = gen * soft + rgb * (1.0 - soft)
                p = tmp_dir / f"{name}_final.png"
                Image.fromarray((comp * 255 + 0.5).astype(np.uint8)).save(p)
                Image.fromarray((comp * 255 + 0.5).astype(np.uint8)).save(out_dir / f"{name}.jpg", quality=90)
                Image.fromarray((hole * 255).astype(np.uint8)).save(out_dir / f"{name}_mask.png")
                painted_paths.append(p)
                overlay = rgb.copy()
                overlay[hole] = overlay[hole] * 0.4 + np.array([1.0, 0.1, 0.1]) * 0.6
                rows.append(np.concatenate([rgb, overlay, comp], axis=1))
            try:  # "render | holes | inpainted" sheet for the Logs download
                sheet = np.concatenate(rows, axis=0)
                Image.fromarray((sheet * 255).astype(np.uint8)).save(scene_dir / "debug_views.jpg", quality=85)
            except Exception as exc:
                logger.warning("Could not save parallax debug sheet: %s", exc)

            report(75, f"Running Apple SHARP on {len(painted_paths)} inpainted views...")
            sharp(painted_paths, tmp_dir / "views", f_px=fx)

        report(90, "Merging the parallax views into one splat...")
        parts = [main]
        for name, c2w, _rgb, depth, hole, a_ne in (view_data if jobs else []):
            v, vmeta = Splats.load(tmp_dir / "views" / f"{name}_final.npz")
            vs = int(vmeta["side"])
            rr, cc = np.divmod(np.arange(vs * vs), vs)
            u = (cc + 0.5) * wr / vs
            vv = (rr + 0.5) * hr / vs
            # Depth scale: SHARP's layer-0 depth vs the main splat's rendered depth where known
            known = (a_ne > 0.95) & ~hole
            d_known, ok = _sample(np.where(known, depth, 0.0).astype(np.float32), u, vv)
            z_new = v.means[: vs * vs, 2]
            use = ok & (d_known > 0) & (z_new > 1e-4)
            if int(use.sum()) < 500:
                logger.warning("Parallax view '%s' skipped: too few known pixels to align depth", name)
                continue
            scale = float(np.median(d_known[use] / z_new[use]))
            # New splats where the hole was (both SHARP layers)
            in_hole, _ = _sample(hole.astype(np.uint8), u, vv)
            pick = np.concatenate([in_hole, in_hole]).astype(bool) & (v.opacity > 0.02)
            new = v.subset(pick)
            r = c2w[:3, :3]
            new.means = (new.means * scale) @ r.T + c2w[:3, 3]
            new.scales = new.scales * scale
            new.quats = _quat_mul(_quat_wxyz(r), new.quats)
            # Never cover anything the original photo shows
            pu = fx * new.means[:, 0] / np.maximum(new.means[:, 2], 1e-4) + wr / 2
            pv = fy * new.means[:, 1] / np.maximum(new.means[:, 2], 1e-4) + hr / 2
            d_front, in_frame = _sample(d0.astype(np.float32), pu, pv)
            a_front, _ = _sample(a0.astype(np.float32), pu, pv)
            occludes = in_frame & (new.means[:, 2] > 0) & (a_front > 0.5) & (new.means[:, 2] < 0.97 * d_front)
            new = new.subset(~occludes & (new.means[:, 2] > 0.05 * pivot))
            logger.info(
                "Parallax view '%s': depth scale %.3f, added %d splats (%d dropped for covering the photo)",
                name, scale, len(new.means), int(occludes.sum()),
            )
            parts.append(new)

        if len(parts) > 1:
            # Fill exists now: remove the stretched edge sheets that would hide it
            sheet = rubber_sheet_splats(main, side)
            parts[0] = main.subset(~sheet)
            logger.info("Removed %d rubber-sheet splats at depth edges", int(sheet.sum()))
        merged = Splats.concat(parts)
        op = np.clip(merged.opacity, 1e-4, 1 - 1e-4)
        _write_gaussians_ply(
            output_ply_path,
            means=merged.means.astype(np.float32),
            colors_rgb=merged.rgb.astype(np.float32),
            opacities_logit=np.log(op / (1 - op)).astype(np.float32),
            scales_log=np.log(np.maximum(merged.scales, 1e-8)).astype(np.float32),
            quats_wxyz=merged.quats.astype(np.float32),
        )
        logger.info(
            "Extended parallax splat: %d splats (%d from the photo, %d added)",
            len(merged.means), len(parts[0].means), len(merged.means) - len(parts[0].means),
        )
