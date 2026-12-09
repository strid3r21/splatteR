"""3D video: per-frame Apple SHARP Gaussian splats from a short clip, packed for playback."""

from __future__ import annotations

import importlib.util
import json
import math
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from ..config import settings
from ..models import CameraPreset
from .base import SplatBackend, check_cancelled, run_cancellable
from .sharp_video_worker import LOG_SCALE_MAX, LOG_SCALE_MIN

logger = logging.getLogger(__name__)

MAX_DURATION_S = 10.0
MAX_FPS = 30
VIDEO_DIR_NAME = "video4d"
# Grid thinning per density: SHARP predicts 2 x 768 x 768 splats per frame
DENSITY_STRIDE = {"light": 4, "standard": 3, "dense": 2}
SHARP_GRID = 768  # SHARP predicts 2 layers on a 768 x 768 grid per frame
MIN_CUSTOM_SPLATS = 20_000
MAX_CUSTOM_SPLATS = 2 * SHARP_GRID * SHARP_GRID  # 1,179,648: every pixel, both layers


AUDIO_NAME = "audio.m4a"


def extract_audio(video_path: Path, start_s: float, duration_s: float, out_path: Path) -> bool:
    """The clip's sound for the same span as the frames, as AAC. False if it has none."""
    import subprocess

    tmp = out_path.with_name(out_path.name + ".tmp.m4a")
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{start_s:.3f}", "-t", f"{duration_s:.3f}", "-i", str(video_path),
                "-vn", "-map", "0:a:0?", "-ac", "2", "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart", str(tmp),
            ],
            capture_output=True, text=True, timeout=300,
        )
        # no audio stream: ffmpeg writes nothing (or an empty file) thanks to "0:a:0?"
        if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 1024:
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(out_path)
        return True
    except (OSError, subprocess.SubprocessError):
        tmp.unlink(missing_ok=True)
        return False


def stride_for_splats(target: int) -> float:
    """Grid stride that yields ~`target` splats per frame (before opacity filtering)."""
    target = max(MIN_CUSTOM_SPLATS, min(MAX_CUSTOM_SPLATS, int(target)))
    return max(1.0, SHARP_GRID * math.sqrt(2.0 / target))
REPO_ROOT = Path(__file__).resolve().parents[3]
VDA_DIR = Path(os.getenv("SPLATTER_VDA_DIR", "/opt/video-depth-anything"))


def _as_bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in {"1", "true", "yes", "on"}
    return bool(v)


class SharpVideoBackend(SplatBackend):
    """Each frame -> SHARP 3D Gaussians in the camera's frame (look around ~±30°)."""

    id = "sharp_video"
    name = "3D Video (SHARP)"
    description = "Splat every frame of a clip (up to 10 s) for 3D playback from the camera side."
    recommended_vram_gb = 8
    scene_type = "scene"
    input_type = "video"
    default_camera = CameraPreset(
        camera_up=[0.0, -1.0, 0.0],
        initial_position=[0.0, 0.0, 0.0],
        initial_look_at=[0.0, 0.0, 2.0],
    )

    def check_availability(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("sharp") is None:
            return False, "Apple ml-sharp is not installed in this image."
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
        cancel_event = params.get("_cancel_event")
        fps = max(1, min(MAX_FPS, int(params.get("fps", 24))))
        start_s = max(0.0, float(params.get("start_s", 0.0)))
        duration_s = max(0.5, min(MAX_DURATION_S, float(params.get("duration_s", MAX_DURATION_S))))
        density = str(params.get("density", "standard"))
        if density == "custom":
            stride = stride_for_splats(int(params.get("target_splats", 500_000)))
        else:
            stride = float(DENSITY_STRIDE.get(density, 3))
        focal_35mm = max(10.0, min(200.0, float(params.get("focal_35mm", 28.0))))
        gpu_index = int(params.get("gpu_index", 0))
        clean_edges = _as_bool(params.get("clean_edges", True))
        bg_fill = _as_bool(params.get("bg_fill", True))
        stable_depth = _as_bool(params.get("stable_depth", True))
        # "remove": every frame keeps only the cut-out subject (no background, no plate)
        subject_only = params.get("video_background") == "remove"
        max_frames = int(round(fps * duration_s))

        out_dir = output_ply_path.parent / VIDEO_DIR_NAME
        shutil.rmtree(out_dir, ignore_errors=True)

        def report(pct: int, msg: str) -> None:
            if callable(progress_cb):
                progress_cb(pct, msg)
            else:
                check_cancelled(cancel_event)

        try:
            with tempfile.TemporaryDirectory(prefix="splatter_video_") as tmp:
                frames_dir = Path(tmp) / "frames"
                frames_dir.mkdir()
                report(5, f"Extracting {max_frames} frames at {fps} fps...")
                # Long side <= 1280 (SHARP resizes to 1536 internally anyway); ffmpeg
                # applies the clip's rotation metadata automatically.
                vf = (
                    f"fps={fps},scale='if(gt(iw,ih),min(1280,iw),-2)':"
                    f"'if(gt(iw,ih),-2,min(1280,ih))':flags=area"
                )
                proc = run_cancellable(
                    [
                        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                        "-ss", f"{start_s:.3f}", "-t", f"{duration_s:.3f}", "-i", str(video_path),
                        "-vf", vf, "-frames:v", str(max_frames), "-q:v", "2",
                        str(frames_dir / "%05d.jpg"),
                    ],
                    cancel_event,
                )
                n_frames = len(list(frames_dir.glob("*.jpg")))
                if proc.returncode != 0 or n_frames == 0:
                    tail = (proc.stderr or proc.stdout or "").strip()[-800:]
                    raise RuntimeError(f"Could not read frames from the video. {tail}")

                report(8, f"Loading SHARP for {n_frames} frames...")
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
                env.setdefault("TORCH_HOME", str(settings.CACHE_DIR / "torch"))
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                cmd = [
                    sys.executable, "-m", "backend.app.backends.sharp_video_worker",
                    "--frames", str(frames_dir), "--out", str(out_dir),
                    "--stride", f"{stride:.4f}", "--focal-35mm", f"{focal_35mm:.2f}",
                    "--vda-dir", str(VDA_DIR),
                    "--static-iters", str(max(1500, min(10000, int(params.get("iterations", 5000))))),
                ]
                if clean_edges:
                    cmd.append("--clean-edges")
                if subject_only:
                    cmd.append("--subject-only")
                elif bg_fill:
                    cmd.append("--bg-fill")
                if stable_depth:
                    cmd.append("--stable-depth")
                if settings.SHARP_CHECKPOINT:
                    cmd += ["--checkpoint", settings.SHARP_CHECKPOINT]

                def poll() -> None:
                    done = len(list(out_dir.glob("f*.sv16"))) if out_dir.exists() else 0
                    pct = 10 + int(85 * done / max(1, n_frames))
                    if done == 0 and (stable_depth or bg_fill or subject_only):
                        report(9, "Preparing: consistent depth and subject cut-outs for the clip...")
                    else:
                        report(pct, f"SHARP 3D video: frame {done}/{n_frames}")

                logger.info(
                    "3D video: %d frames @ %d fps, stride %.2f (%s), focal %.0fmm",
                    n_frames, fps, stride, density, focal_35mm,
                )
                proc = run_cancellable(cmd, cancel_event, on_poll=poll, cwd=str(REPO_ROOT), env=env)
                if proc.returncode != 0:
                    tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
                    raise RuntimeError(f"SHARP video worker failed (exit {proc.returncode}): {tail}")
                for line in (proc.stdout or "").splitlines():
                    if line.startswith("LOADED"):
                        logger.info("3D video: SHARP model %s", line.lower())

            enhance_path = out_dir / "enhance.json"
            if enhance_path.exists():
                enhance = json.loads(enhance_path.read_text(encoding="utf-8"))
                logger.info("3D video enhancements: %s", enhance)
                vlm_meta = params.get("_vlm_meta")
                if isinstance(vlm_meta, dict):
                    vlm_meta["video_enhance"] = enhance
                enhance_path.unlink(missing_ok=True)
            frames = json.loads((out_dir / "frames.json").read_text(encoding="utf-8"))
            first = json.loads((out_dir / "first_frame.json").read_text(encoding="utf-8"))
            manifest = {
                "version": 1,
                "format": "sv16",
                "fps": fps,
                "frame_count": len(frames),
                "frames": [f["file"] for f in frames],
                "splat_counts": [f["count"] for f in frames],
                "target_depth": frames[0]["median_depth"] if frames else 2.0,
                "focal_px": first["focal_px"],
                "width": first["width"],
                "height": first["height"],
                "log_scale_min": LOG_SCALE_MIN,
                "log_scale_max": LOG_SCALE_MAX,
                "density": density,
            }
            moving_path = out_dir / "moving.json"
            if moving_path.exists():
                # Moving camera: static.sv16 is drawn under every frame; cameras let the
                # player follow the original camera path.
                moving = json.loads(moving_path.read_text(encoding="utf-8"))
                manifest.update({
                    "static": moving["static"],
                    "static_count": moving["static_count"],
                    "cameras": moving["cameras"],
                    "target_depth": moving["target_depth"],
                    "shared_bbox": True,
                })
                moving_path.unlink(missing_ok=True)
            # the clip's sound, same span as the frames (played muted until the viewer unmutes)
            if extract_audio(video_path, start_s, len(frames) / fps, out_dir / AUDIO_NAME):
                manifest["audio"] = AUDIO_NAME
            (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            for name in ("frames.json", "first_frame.json"):
                (out_dir / name).unlink(missing_ok=True)
            report(97, "Finalizing 3D video...")
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)  # don't leave hundreds of MB behind
            raise
