"""Orbit video -> 3D Gaussian splat.

For orbit videos made by an image-to-video model (e.g. MiniMax H3 FL2VA with the photo
as first AND last frame and a "camera orbits 360° around them, everything frozen"
prompt): sample frames, recover every frame's camera and a dense point cloud with
VGGT, then train a gsplat 3DGS at a much higher resolution than SEVA's 576 px views.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..models import CameraPreset
from .base import SplatBackend, check_cancelled, run_cancellable
from .gsplat_trainer import train_gsplat_from_orbit
from .pose_estimator import reconstruct_frames, vggt_available
from .subject_matting import SUBJECT_BG

logger = logging.getLogger(__name__)

MAX_CLIP_S = 30.0
FRAMES_DIR = "orbit_frames"


def _as_bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in {"1", "true", "yes", "on"}
    return bool(v)


def _orbit_centre(c2ws: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Point the cameras look at (least squares), or the cloud's median if they don't converge."""
    origins = c2ws[:, :3, 3].astype(np.float64)
    dirs = c2ws[:, :3, 2].astype(np.float64)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-9
    proj = np.eye(3)[None] - dirs[:, :, None] * dirs[:, None, :]
    a = proj.sum(axis=0)
    b = (proj @ origins[:, :, None]).sum(axis=0)[:, 0]
    if np.linalg.cond(a) < 1e4:
        centre = np.linalg.lstsq(a, b, rcond=None)[0]
        # Sanity: the look-at point should be in front of most cameras
        in_front = np.mean(np.einsum("ni,ni->n", centre[None] - origins, dirs) > 0)
        if in_front > 0.8:
            return centre.astype(np.float32)
    logger.info("Cameras don't converge on one point; centring on the point cloud instead")
    return np.median(points, axis=0).astype(np.float32)


def _orbit_span_deg(c2ws: np.ndarray, up: np.ndarray) -> float:
    """Total azimuth the cameras sweep around the (recentred) origin, in degrees."""
    pos = c2ws[:, :3, 3].astype(np.float64)
    up = up / (np.linalg.norm(up) + 1e-9)
    flat = pos - np.outer(pos @ up, up)
    ref = flat[0] / (np.linalg.norm(flat[0]) + 1e-9)
    side = np.cross(up, ref)
    ang = np.unwrap(np.arctan2(flat @ side, flat @ ref))
    return float(np.degrees(ang.max() - ang.min()))


class OrbitVideoBackend(SplatBackend):
    id = "video_orbit"
    name = "Orbit Video → 3D Scene"
    description = (
        "Upload a video that circles a person/object/scene (e.g. from an image-to-video "
        "model); VGGT recovers the cameras and gsplat builds a high-resolution splat."
    )
    recommended_vram_gb = 16
    scene_type = "scene"
    input_type = "video"
    default_camera = CameraPreset(
        camera_up=[0.0, -1.0, 0.0],
        initial_position=[0.0, 0.0, -2.0],
        initial_look_at=[0.0, 0.0, 0.0],
    )

    def check_availability(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("gsplat") is None:
            return False, "`gsplat` is not installed in this image."
        if not vggt_available():
            return False, "VGGT is not installed in this image."
        if shutil.which("ffmpeg") is None:
            return False, "ffmpeg is not installed in this image."
        return True, None

    def generate(
        self,
        image_path: Path,
        output_ply_path: Path,
        params: dict[str, Any] | None = None,
    ) -> None:
        params = params or {}
        video_path = image_path
        progress_cb = params.get("_progress_cb")
        cancel = params.get("_cancel_event")
        gpu_index = int(params.get("gpu_index") or 0)
        n_frames = max(16, min(96, int(params.get("orbit_frames", 48))))
        iterations = max(1500, min(10000, int(params.get("iterations", 5000))))
        res = max(512, min(1280, int(params.get("train_res", 960))))
        subject_only = _as_bool(params.get("subject_only", True))
        start_s = max(0.0, float(params.get("start_s", 0.0)))
        duration_s = max(1.0, min(MAX_CLIP_S, float(params.get("duration_s", MAX_CLIP_S))))
        scene_dir = output_ply_path.parent
        timings: dict[str, float] = {}
        t_stage = time.perf_counter()

        def mark(stage: str) -> None:
            nonlocal t_stage
            now = time.perf_counter()
            timings[stage] = round(now - t_stage, 1)
            t_stage = now

        def report(pct: int, msg: str) -> None:
            if callable(progress_cb):
                progress_cb(pct, msg)
            else:
                check_cancelled(cancel)

        with tempfile.TemporaryDirectory(prefix="splatter_orbitvid_") as tmp:
            tmp_dir = Path(tmp)
            all_dir = tmp_dir / "all"
            all_dir.mkdir()
            report(5, "Extracting frames from the orbit video...")
            vf = f"scale='if(gt(iw,ih),min({res},iw),-2)':'if(gt(iw,ih),-2,min({res},ih))':flags=lanczos"
            proc = run_cancellable(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", f"{start_s:.3f}", "-t", f"{duration_s:.3f}", "-i", str(video_path),
                    "-vf", vf, "-vsync", "0", "-q:v", "2", str(all_dir / "%05d.jpg"),
                ],
                cancel,
            )
            all_frames = sorted(all_dir.glob("*.jpg"))
            if proc.returncode != 0 or len(all_frames) < 8:
                tail = (proc.stderr or proc.stdout or "").strip()[-800:]
                raise RuntimeError(f"Could not read enough frames from the video ({len(all_frames)}). {tail}")

            # First-and-last-frame orbits end on the starting frame: drop that duplicate
            first = np.asarray(Image.open(all_frames[0]).convert("RGB"), np.float32)
            last = np.asarray(Image.open(all_frames[-1]).convert("RGB"), np.float32)
            closed_loop = first.shape == last.shape and float(np.abs(first - last).mean()) < 6.0
            pool = all_frames[:-1] if closed_loop and len(all_frames) > 9 else all_frames
            idx = np.unique(np.linspace(0, len(pool) - 1, min(n_frames, len(pool))).round().astype(int))
            out_dir = scene_dir / FRAMES_DIR
            shutil.rmtree(out_dir, ignore_errors=True)
            out_dir.mkdir()
            frames = []
            for j, i in enumerate(idx):
                dst = out_dir / f"{j:03d}.jpg"
                shutil.copy2(pool[i], dst)
                frames.append(dst)
            fw, fh = Image.open(frames[0]).size
            logger.info(
                "Orbit video: %d decoded frames%s, using %d at %dx%d",
                len(all_frames), " (closed loop: last frame = first)" if closed_loop else "",
                len(frames), fw, fh,
            )
            if video_path.suffix.lower() == ".mp4":
                shutil.copy2(video_path, scene_dir / "orbit.mp4")  # picture-in-picture preview
            mark("extract_frames")
            check_cancelled(cancel)

            report(15, f"Recovering cameras for {len(frames)} frames (VGGT)...")
            rec = reconstruct_frames(frames, (fw, fh), gpu_index=gpu_index)
            if len(rec.kept) < 8:
                raise RuntimeError(
                    f"Only {len(rec.kept)} frames could be placed in 3D; the video probably isn't a "
                    "steady camera move around a still scene."
                )
            frames = [frames[i] for i in rec.kept]
            c2ws, ks = rec.c2ws.copy(), rec.ks
            centre = _orbit_centre(c2ws, rec.points)
            c2ws[:, :3, 3] -= centre
            points = rec.points - centre
            up = -c2ws[:, :3, 1].mean(axis=0)
            span = _orbit_span_deg(c2ws, up)
            radius = float(np.median(np.linalg.norm(c2ws[:, :3, 3], axis=-1)))
            logger.info("Orbit covers %.0f° of azimuth at radius %.3f", span, radius)
            (scene_dir / "cameras.json").write_text(json.dumps({
                "frames": [f.name for f in frames],
                "c2w_opencv": c2ws.tolist(),
                "K": ks.tolist(),
            }), encoding="utf-8")
            mark("vggt")
            check_cancelled(cancel)

            masks = None
            if subject_only:
                from .seva_orbit_backend import _matte_frames

                report(30, f"Cutting out the subject in {len(frames)} frames...")
                masks = _matte_frames(frames, gpu_index, scene_dir / "masks", cancel)
                if masks is not None:
                    # Seed only from points on the subject
                    from .gsplat_trainer import hull_outside_fraction

                    on = hull_outside_fraction(points, c2ws, ks, masks) <= 0.25
                    if int(on.sum()) >= 2000:
                        points, cols = points[on], rec.colors[on]
                    else:
                        cols = rec.colors
                else:
                    cols = rec.colors
                mark("matting")
            else:
                cols = rec.colors

            report(40, f"Training a {fw}x{fh} Gaussian splat from {len(frames)} views...")
            psnr = train_gsplat_from_orbit(
                frame_paths=frames,
                c2w_list=c2ws,
                ks_list=ks,
                output_ply_path=output_ply_path,
                iterations=iterations,
                gpu_index=gpu_index,
                progress_cb=progress_cb,
                anchor_views=[0],
                alpha_masks=masks,
                bg_rgb=SUBJECT_BG,
                init_points=(points, cols),
            )
            mark(f"gsplat_train({iterations} iters)")

        camera_override = params.get("_camera_override")
        if isinstance(camera_override, dict):
            up_n = up / (np.linalg.norm(up) + 1e-9)
            camera_override["camera_up"] = [round(float(v), 4) for v in up_n]
            camera_override["initial_position"] = [round(float(v), 4) for v in c2ws[0, :3, 3]]
            camera_override["initial_look_at"] = [0.0, 0.0, 0.0]
            camera_override["max_distance"] = round((2.6 if subject_only else 1.7) * radius, 4)
        vlm_meta = params.get("_vlm_meta")
        if isinstance(vlm_meta, dict):
            vlm_meta["orbit_video"] = {
                "frames_used": len(frames),
                "frames_dropped": len(idx) - len(frames),
                "orbit_span_deg": round(span, 1),
                "closed_loop": closed_loop,
                "train_size": [fw, fh],
                "vggt_points": int(len(rec.points)),
                "gsplat_psnr_db": round(psnr, 2),
                "stage_timings_s": timings,
            }
        logger.info("Orbit video pipeline timings (s): %s", timings)
