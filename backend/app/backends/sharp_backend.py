"""Apple ml-sharp (SHARP) single-image to 3D Gaussian Splat scene backend."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..config import settings
from ..models import CameraPreset
from .base import SplatBackend, run_cancellable
from .extended_parallax import extended_parallax_available, run_extended_parallax

logger = logging.getLogger(__name__)


def _as_bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in {"1", "true", "yes", "on"}
    return bool(v)


class SharpBackend(SplatBackend):
    """Runs Apple's ml-sharp (`sharp predict`) to generate a full-scene 3DGS .ply."""

    id = "sharp"
    name = "Apple SHARP"
    description = "Fast single-photo 3D scene (~1s)."
    recommended_vram_gb = 8
    scene_type = "scene"
    # SHARP uses OpenCV coordinates: X right, Y down, Z forward.
    default_camera = CameraPreset(
        camera_up=[0.0, -1.0, 0.0],
        initial_position=[0.0, 0.0, -0.4],
        initial_look_at=[0.0, 0.0, 2.5],
    )

    def check_availability(self) -> tuple[bool, str | None]:
        if shutil.which("sharp") is None:
            return (
                False,
                "Apple ml-sharp CLI (`sharp`) is not installed in this container. "
                "Use the default `sharp` Docker image.",
            )
        return True, None

    def generate(
        self,
        image_path: Path,
        output_ply_path: Path,
        params: dict[str, Any] | None = None,
    ) -> None:
        available, reason = self.check_availability()
        if not available:
            raise RuntimeError(reason or "SHARP backend is not available.")

        params = params or {}
        progress_cb = params.get("_progress_cb")
        if callable(progress_cb):
            progress_cb(15, "Preparing input image...")
        device = str(params.get("device", "default"))
        gpu_index = params.get("gpu_index")

        env = os.environ.copy()
        env.setdefault("TORCH_HOME", str(settings.CACHE_DIR / "torch"))
        env.setdefault("HF_HOME", str(settings.CACHE_DIR / "huggingface"))
        if gpu_index is not None and str(gpu_index).strip() != "":
            env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))

        if _as_bool(params.get("extended_parallax", False)):
            ok, reason = extended_parallax_available()
            if not ok:
                raise RuntimeError(f"Extended parallax unavailable: {reason}")
            run_extended_parallax(image_path, output_ply_path, params, env)
            return

        with tempfile.TemporaryDirectory(prefix="splatter_sharp_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            in_dir = tmp_path / "in"
            out_dir = tmp_path / "out"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            staged_image = in_dir / f"input{image_path.suffix.lower() or '.png'}"
            shutil.copy2(image_path, staged_image)

            cmd = ["sharp", "predict", "-i", str(in_dir), "-o", str(out_dir)]
            if settings.SHARP_CHECKPOINT:
                cmd.extend(["-c", settings.SHARP_CHECKPOINT])
            if device and device != "default":
                cmd.extend(["--device", device])

            logger.info("Running SHARP command: %s", " ".join(cmd))
            if callable(progress_cb):
                progress_cb(35, "Running Apple SHARP GPU inference...")
            proc = run_cancellable(cmd, params.get("_cancel_event"), env=env)
            if proc.returncode != 0:
                stderr_tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
                raise RuntimeError(
                    f"SHARP inference failed (exit {proc.returncode}): {stderr_tail}"
                )

            ply_files = sorted(out_dir.rglob("*.ply"))
            if not ply_files:
                raise RuntimeError(
                    "SHARP finished without producing a .ply file. "
                    f"Output: {(proc.stdout or '')[-500:]}"
                )

            output_ply_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ply_files[0], output_ply_path)
