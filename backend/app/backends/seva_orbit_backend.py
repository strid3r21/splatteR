"""Stable Virtual Camera (SEVA) 360° Orbit + gsplat unified 3DGS backend."""

from __future__ import annotations

import gc
import importlib.util
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import settings
from ..models import CameraPreset
from .base import SplatBackend
from .gsplat_trainer import train_gsplat_from_orbit

logger = logging.getLogger(__name__)

SEVA_REPO_DIR = Path(os.getenv("SEVA_REPO_DIR", "/opt/stable-virtual-camera"))
SEVA_RES = 576  # SEVA demo.py default H = W = 576 (center-crop "cover" transform)


def _seva_frame_intrinsics(
    frame: dict[str, Any],
    src_wh: tuple[int, int],
    actual_wh: tuple[int, int],
) -> np.ndarray:
    """Return pixel intrinsics for a SEVA transforms.json frame in the actual image grid.

    SEVA's demo.py builds K in the pixel units of the *input* image, then center-crops
    images to its generation size (H x W) and labels frames with that w/h — without
    rescaling the saved K. Detect which grid K lives in (by its principal point) and
    apply the same cover-resize + center-crop SEVA applied to the pixels.
    """
    actual_w, actual_h = float(actual_wh[0]), float(actual_wh[1])
    meta_w = float(frame.get("w") or actual_w)
    meta_h = float(frame.get("h") or actual_h)
    fx = float(frame.get("fl_x", 0.0)) or 0.5 * meta_w / math.tan(math.radians(27.0))
    fy = float(frame.get("fl_y", 0.0)) or fx
    cx = float(frame.get("cx", meta_w * 0.5))
    cy = float(frame.get("cy", meta_h * 0.5))

    ref_w, ref_h = meta_w, meta_h
    src_w, src_h = float(src_wh[0]), float(src_wh[1])
    centered_in_meta = abs(cx - meta_w * 0.5) <= 1.5 and abs(cy - meta_h * 0.5) <= 1.5
    centered_in_src = abs(cx - src_w * 0.5) <= 1.5 and abs(cy - src_h * 0.5) <= 1.5
    if not centered_in_meta and centered_in_src:
        ref_w, ref_h = src_w, src_h

    s = max(actual_w / ref_w, actual_h / ref_h)
    fx *= s
    fy *= s
    cx = cx * s - (ref_w * s - actual_w) * 0.5
    cy = cy * s - (ref_h * s - actual_h) * 0.5
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _build_orbit_cameras(
    num_frames: int,
    radius: float = 2.0,
    elevation_deg: float = 5.0,
    img_w: int = 576,
    img_h: int = 576,
    fov_deg: float = 54.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build outside-in 360° orbit camera-to-world matrices (OpenCV) and intrinsics.

    Frame 0 sits at (0, -y, -radius) looking at origin (0, 0, 0) along +Z,
    then orbits 360° around the subject (left -> behind subjects -> right -> front).
    """
    focal = (0.5 * img_w) / math.tan(math.radians(fov_deg) * 0.5)
    k = np.array(
        [[focal, 0.0, img_w * 0.5], [0.0, focal, img_h * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    ks = np.repeat(k[None, :, :], num_frames, axis=0)

    elev_rad = math.radians(elevation_deg)
    c2ws: list[np.ndarray] = []
    up_world = np.array([0.0, -1.0, 0.0], dtype=np.float32)  # OpenCV Y-down

    for i in range(num_frames):
        theta = (2.0 * math.pi * i) / num_frames
        cam_x = radius * math.cos(elev_rad) * math.sin(theta)
        cam_y = -radius * math.sin(elev_rad)
        cam_z = -radius * math.cos(elev_rad) * math.cos(theta)
        pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)

        forward = -pos / (np.linalg.norm(pos) + 1e-8)
        right = np.cross(forward, up_world)
        right = right / (np.linalg.norm(right) + 1e-8)
        down = np.cross(forward, right)
        down = down / (np.linalg.norm(down) + 1e-8)

        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = right
        c2w[:3, 1] = down
        c2w[:3, 2] = forward
        c2w[:3, 3] = pos
        c2ws.append(c2w)

    return np.stack(c2ws, axis=0), ks


class SevaOrbitBackend(SplatBackend):
    """Outside-in 360° orbit via Stability AI SEVA + unified gsplat 3DGS training."""

    id = "seva_orbit"
    name = "SEVA 360° Orbit"
    description = "360° orbit around subjects + gsplat. Supports extra views."
    recommended_vram_gb = 24
    scene_type = "scene"
    default_camera = CameraPreset(
        camera_up=[0.0, -1.0, 0.0],
        initial_position=[0.0, -0.18, -2.0],
        initial_look_at=[0.0, 0.0, 0.0],
    )

    def check_availability(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("seva") is None and not (SEVA_REPO_DIR / "demo.py").exists():
            return (
                False,
                "Stable Virtual Camera (SEVA) is not installed in this image. "
                "Rebuild `splatter:sharp` or `splatter:trellis`.",
            )
        if importlib.util.find_spec("gsplat") is None:
            return False, "`gsplat` is not installed in this image."
        if not (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")):
            return (
                False,
                "Requires HF_TOKEN (accept terms on Hugging Face).",
            )
        return True, None

    def _run_seva_orbit(
        self,
        image_path: Path,
        work_dir: Path,
        num_frames: int,
        seed: int,
        orbit_video_out: Path,
        gpu_index: int = 0,
    ) -> tuple[list[Path], np.ndarray, np.ndarray]:
        """Run SEVA to generate 360° orbit frames around the input image."""
        env = os.environ.copy()
        env.setdefault("HF_HOME", str(settings.CACHE_DIR / "huggingface"))
        env.setdefault("TORCH_HOME", str(settings.CACHE_DIR / "torch"))
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        data_dir = work_dir / "seva_in"
        out_dir = work_dir / "seva_out"
        data_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        # SEVA always center-crops its input to a 576x576 square, but writes intrinsics
        # into transforms.json in the *staged* image's pixel units. Staging the exact
        # square crop ourselves keeps K, the saved w/h and the rendered frames consistent
        # (a non-square input previously produced a ~1.5x wrong focal + shifted cy,
        # which made gsplat converge to garbage at ~9 dB PSNR).
        src = Image.open(image_path).convert("RGB")
        side = min(src.size)
        left = (src.width - side) // 2
        top = (src.height - side) // 2
        src = src.crop((left, top, left + side, top + side)).resize(
            (SEVA_RES, SEVA_RES), Image.Resampling.LANCZOS
        )
        src_w, src_h = src.size
        staged_img = data_dir / "input.png"
        src.save(staged_img)

        demo_script = SEVA_REPO_DIR / "demo.py"
        task_name = "img2trajvid_s-prob"
        save_subdir = work_dir.name
        seva_out_dir = SEVA_REPO_DIR / "work_dirs" / "demo" / task_name / save_subdir

        cmd = [
            "python",
            str(demo_script),
            "--data_path",
            str(data_dir),
            "--task",
            task_name,
            "--T",
            str(num_frames),
            "--traj_prior",
            "orbit",
            "--use_traj_prior",
            "True",
            "--num_steps",
            "30",
            "--seed",
            str(seed),
            "--save_subdir",
            save_subdir,
        ]

        logger.info("Running SEVA 360° orbit: %s", " ".join(cmd))
        proc = subprocess.run(
            cmd,
            cwd=str(SEVA_REPO_DIR),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-1800:]
            raise RuntimeError(f"SEVA orbit generation failed (exit {proc.returncode}): {tail}")

        # Locate rendered orbit video from SEVA's work_dirs output
        search_root = seva_out_dir if seva_out_dir.exists() else out_dir
        all_mp4s = sorted(search_root.rglob("*.mp4"))
        # Prefer the generated orbit (samples-rgb.mp4) over the 1-frame input.mp4
        mp4s = [p for p in all_mp4s if "samples-rgb" in p.name] or [
            p for p in all_mp4s if p.stem != "input"
        ] or all_mp4s
        if mp4s:
            shutil.copy2(mp4s[0], orbit_video_out)

        # Primary path: load EXACT frames, c2ws, and intrinsics directly from SEVA's transforms.json
        # IMPORTANT: SEVA's demo.py converts c2ws from OpenCV -> OpenGL right before saving
        # transforms.json (`c2ws = c2ws @ diag(1, -1, -1, 1)`), so we MUST flip Y & Z back
        # to OpenCV convention (+X right, +Y down, +Z forward) for gsplat!
        opengl_to_opencv = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)

        frame_paths: list[Path] = []
        c2w_rows: list[np.ndarray] = []
        k_rows: list[np.ndarray] = []

        transforms_files = sorted(search_root.rglob("transforms*.json"))
        if transforms_files:
            tf_path = transforms_files[0]
            try:
                meta = json.loads(tf_path.read_text(encoding="utf-8"))
                for f in meta.get("frames", []):
                    rel = f.get("file_path")
                    mat = f.get("transform_matrix")
                    if not rel or mat is None:
                        continue
                    img_file = (tf_path.parent / rel).resolve()
                    if not img_file.exists():
                        continue
                    c2w = np.array(mat, dtype=np.float32)
                    if c2w.shape == (3, 4):
                        c2w = np.vstack([c2w, np.array([[0, 0, 0, 1]], dtype=np.float32)])
                    # Convert SEVA's saved OpenGL camera back to OpenCV (+Z forward, +Y down)
                    c2w = c2w @ opengl_to_opencv

                    with Image.open(img_file) as im_check:
                        actual_w, actual_h = im_check.size
                    k = _seva_frame_intrinsics(f, (src_w, src_h), (actual_w, actual_h))
                    frame_paths.append(img_file)
                    c2w_rows.append(c2w)
                    k_rows.append(k)
                logger.info(
                    "Loaded %d exact OpenCV-converted posed frames from SEVA transforms.json (%s)",
                    len(frame_paths),
                    tf_path,
                )
            except Exception as exc:
                logger.warning("Failed to parse SEVA transforms.json: %s", exc)
                frame_paths, c2w_rows, k_rows = [], [], []

        if len(frame_paths) >= 4:
            c2ws = np.stack(c2w_rows, axis=0)
            ks = np.stack(k_rows, axis=0)
        else:
            # Fallback if transforms.json was absent
            frame_paths = sorted(
                [
                    p
                    for p in search_root.rglob("*.png")
                    if "samples-rgb" in str(p).lower()
                    or "sample" in str(p).lower()
                    or "frame" in str(p).lower()
                ]
            )
            if len(frame_paths) < 4 and mp4s:
                frames_dir = work_dir / "extracted_frames"
                frames_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(mp4s[0]), str(frames_dir / "frame_%04d.png")],
                    capture_output=True,
                    check=True,
                )
                frame_paths = sorted(frames_dir.glob("frame_*.png"))

            if len(frame_paths) < 4:
                raise RuntimeError(
                    f"SEVA finished but fewer than 4 orbit frames were found in {search_root}."
                )

            sample_im = Image.open(frame_paths[0])
            fw, fh = sample_im.size
            c2ws, ks = _build_orbit_cameras(
                num_frames=len(frame_paths), radius=2.0, elevation_deg=5.0, img_w=fw, img_h=fh
            )

        # Center the scene around SEVA's triangulated camera lookat point so the 3D viewer
        # orbits cleanly around the subjects at (0, 0, 0).
        origins = c2ws[:, :3, 3]
        viewdirs = c2ws[:, :3, 2]
        viewdirs = viewdirs / (np.linalg.norm(viewdirs, axis=-1, keepdims=True) + 1e-8)
        eye = np.eye(3, dtype=np.float32)[None, :, :]
        proj = eye - viewdirs[:, :, None] * viewdirs[:, None, :]
        lhs = proj.sum(axis=0)
        rhs = (proj @ origins[:, :, None]).sum(axis=0)[:, 0]
        try:
            lookat_center = np.linalg.lstsq(lhs, rhs, rcond=None)[0].astype(np.float32)
        except Exception:
            lookat_center = origins.mean(axis=0).astype(np.float32)

        c2ws = c2ws.copy()
        c2ws[:, :3, 3] = c2ws[:, :3, 3] - lookat_center[None, :]

        return frame_paths, c2ws, ks

    def generate(
        self,
        image_path: Path,
        output_ply_path: Path,
        params: dict[str, Any] | None = None,
    ) -> None:
        available, reason = self.check_availability()
        if not available:
            raise RuntimeError(reason or "SEVA 360° Orbit backend is unavailable.")

        params = params or {}
        progress_cb = params.get("_progress_cb")
        seed = int(params.get("seed", 23))
        num_frames = max(12, min(48, int(params.get("num_frames", 21))))
        iterations = max(600, min(4000, int(params.get("iterations", 1800))))
        gpu_index = int(params.get("gpu_index", 0))

        orbit_video_out = output_ply_path.parent / "orbit.mp4"

        with tempfile.TemporaryDirectory(prefix="splatter_seva_") as tmp_dir:
            work_dir = Path(tmp_dir)
            if callable(progress_cb):
                progress_cb(15, f"Generating {num_frames}-frame 360° orbit with SEVA...")
            frame_paths, c2ws, ks = self._run_seva_orbit(
                image_path=image_path,
                work_dir=work_dir,
                num_frames=num_frames,
                seed=seed,
                orbit_video_out=orbit_video_out,
                gpu_index=gpu_index,
            )

            # Incorporate any user-supplied labeled reference views (left/right/back)
            # at their corresponding orbit angles to anchor gsplat reconstruction.
            context_views = params.get("context_views")
            if isinstance(context_views, dict) and context_views:
                angle_map = {"right": 90.0, "back": 180.0, "left": 270.0}
                sample_im = Image.open(frame_paths[0])
                fw, fh = sample_im.size
                extra_frames: list[Path] = []
                extra_c2ws: list[np.ndarray] = []
                extra_ks: list[np.ndarray] = []
                for label, path_str in context_views.items():
                    deg = angle_map.get(label)
                    ref_p = Path(path_str)
                    if deg is None or not ref_p.exists():
                        continue
                    idx_approx = int(round((deg / 360.0) * len(frame_paths))) % len(frame_paths)
                    extra_frames.append(ref_p)
                    extra_c2ws.append(c2ws[idx_approx])
                    extra_ks.append(ks[idx_approx])
                if extra_frames:
                    frame_paths = list(frame_paths) + extra_frames
                    c2ws = np.concatenate([c2ws, np.stack(extra_c2ws, axis=0)], axis=0)
                    ks = np.concatenate([ks, np.stack(extra_ks, axis=0)], axis=0)

            # Optional VLM multi-view consistency critic before gsplat training
            frame_weights: list[float] | None = None
            vlm_client = params.get("_vlm_client")
            vlm_model = str(params.get("vlm_model") or "").strip() or None
            if (
                params.get("use_vlm")
                and params.get("vlm_critique", True)
                and vlm_client is not None
                and getattr(vlm_client, "configured", False)
            ):
                if callable(progress_cb):
                    progress_cb(50, "VLM critiquing orbit frames for 3D consistency...")
                try:
                    orig_im = Image.open(image_path).convert("RGB")
                    scores = vlm_client.critique_orbit_frames(
                        original_image=orig_im,
                        frame_paths=frame_paths,
                        model_override=vlm_model,
                    )
                    if scores:
                        frame_weights = [scores.get(i, 0.85) for i in range(len(frame_paths))]
                        dropped = sum(1 for w in frame_weights if w < 0.25)
                        logger.info(
                            "VLM frame critic scored %d frames (dropped %d low-quality frames)",
                            len(frame_weights),
                            dropped,
                        )
                        vlm_meta = params.get("_vlm_meta")
                        if isinstance(vlm_meta, dict):
                            vlm_meta["critic_scores"] = [round(w, 2) for w in frame_weights]
                            vlm_meta["critic_dropped_frames"] = dropped
                except Exception as exc:
                    logger.warning("VLM orbit frame critique skipped: %s", exc)

            gc.collect()
            # Generate a 1-second Apple SHARP front-view point cloud to geometrically
            # initialize gsplat so subjects start at accurate 3D depth on step 0!
            sharp_init_ply: Path | None = None
            if shutil.which("sharp") is not None:
                try:
                    if callable(progress_cb):
                        progress_cb(52, "Running Apple SHARP for 3D geometric initialization...")
                    sharp_in = work_dir / "sharp_init_in"
                    sharp_out = work_dir / "sharp_init_out"
                    sharp_in.mkdir(parents=True, exist_ok=True)
                    sharp_out.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(frame_paths[0], sharp_in / "frame0.png")
                    s_env = os.environ.copy()
                    s_env.setdefault("TORCH_HOME", str(settings.CACHE_DIR / "torch"))
                    s_env.setdefault("HF_HOME", str(settings.CACHE_DIR / "huggingface"))
                    s_env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
                    s_cmd = ["sharp", "predict", "-i", str(sharp_in), "-o", str(sharp_out)]
                    if settings.SHARP_CHECKPOINT:
                        s_cmd.extend(["-c", settings.SHARP_CHECKPOINT])
                    s_proc = subprocess.run(s_cmd, env=s_env, capture_output=True, text=True, check=False)
                    if s_proc.returncode == 0:
                        plys = sorted(sharp_out.rglob("*.ply"))
                        if plys:
                            sharp_init_ply = plys[0]
                except Exception as exc:
                    logger.warning("SHARP geometric init skipped: %s", exc)

            if callable(progress_cb):
                progress_cb(55, "Starting unified gsplat 3DGS training...")
            psnr = train_gsplat_from_orbit(
                frame_paths=frame_paths,
                c2w_list=c2ws,
                ks_list=ks,
                output_ply_path=output_ply_path,
                num_points=60_000,
                iterations=iterations,
                scene_radius=1.6,
                gpu_index=gpu_index,
                progress_cb=progress_cb,
                frame_weights=frame_weights,
                init_sharp_ply=sharp_init_ply,
            )

            # Export exact viewer camera pose matching SEVA frame 0 so the 3D viewer
            # opens upright on the exact front view and orbits cleanly around (0, 0, 0).
            camera_override = params.get("_camera_override")
            if isinstance(camera_override, dict) and len(c2ws) > 0:
                cam_up = -c2ws[:, :3, 1].mean(axis=0)
                cam_up = cam_up / (np.linalg.norm(cam_up) + 1e-8)
                cam_pos = c2ws[0, :3, 3]
                camera_override["camera_up"] = [round(float(v), 4) for v in cam_up]
                camera_override["initial_position"] = [round(float(v), 4) for v in cam_pos]
                camera_override["initial_look_at"] = [0.0, 0.0, 0.0]

            vlm_meta = params.get("_vlm_meta")
            if isinstance(vlm_meta, dict):
                vlm_meta["gsplat_psnr_db"] = round(psnr, 2)
