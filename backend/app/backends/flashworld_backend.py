"""FlashWorld runner: one photo -> a consistent look-around 3D Gaussian scene in one pass.

Used by SHARP's extended parallax to fill what the photo can't see."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from ..config import settings
from .base import check_cancelled, run_cancellable

logger = logging.getLogger(__name__)

FLASHWORLD_PYTHON = Path(os.getenv("SPLATTER_FLASHWORLD_PYTHON", "/opt/flashworld-venv/bin/python"))
FLASHWORLD_DIR = Path(os.getenv("SPLATTER_FLASHWORLD_DIR", "/opt/flashworld"))
WORKER = Path(__file__).with_name("flashworld_worker.py")
# Look-around range -> FlashWorld camera sweep (± yaw; pitch is half of it).
# Past ±35° more of the scene is invented, so it gets softer the further you turn.
RANGE_DEG = {"subtle": 15.0, "standard": 25.0, "wide": 35.0, "xwide": 45.0, "max": 60.0}
# "orbit": a full 360° turn around the subject, photo as first and last frame (experimental)
ORBIT = "orbit"
OOM_EXIT = 3


def _cuda_device_count() -> int:
    try:
        import torch

        return torch.cuda.device_count()
    except Exception:
        return 0


def flashworld_available() -> tuple[bool, str | None]:
    if not FLASHWORLD_PYTHON.exists() or not (FLASHWORLD_DIR / "app.py").exists():
        return False, "FlashWorld is not installed in this image (rebuild it)."
    return True, None


def run_flashworld(
    image_path: Path,
    output_ply_path: Path,
    *,
    gpu_index: int,
    deg: float,
    prompt: str = "",
    cancel: Any = None,
    progress_cb: Any = None,
    focal_px: float | None = None,
    pct_range: tuple[int, int] = (20, 90),
    orbit: bool = False,
) -> dict[str, Any]:
    """Run the FlashWorld worker (split over 2 GPUs -> 1 GPU -> CPU decoder on OOM).

    Writes a 3DGS .ply in the photo camera's OpenCV frame and returns the worker's meta.
    """
    lo, hi = pct_range
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.setdefault("HF_HOME", str(settings.CACHE_DIR / "huggingface"))
    env["TORCH_EXTENSIONS_DIR"] = str(settings.CACHE_DIR / "torch_extensions_flashworld")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["SPLATTER_FLASHWORLD_DIR"] = str(FLASHWORLD_DIR)

    with tempfile.TemporaryDirectory(prefix="splatter_flashworld_") as tmp:
        tmp_dir = Path(tmp)
        meta_path = tmp_dir / "meta.json"
        prog_path = tmp_dir / "progress.txt"

        def poll() -> None:
            try:
                msg = prog_path.read_text(encoding="utf-8").strip()
            except OSError:
                msg = ""
            if callable(progress_cb):
                frac = 0.6 if msg.startswith("FlashWorld generating") else 0.9 if msg.startswith("Export") else 0.1
                progress_cb(lo + int((hi - lo) * frac), msg or "Starting FlashWorld...")
            else:
                check_cancelled(cancel)

        # Peak VRAM is ~24 GB on one GPU (just over a 3090). With two GPUs the VAE and
        # 3D decoder go on the second one; otherwise fall back to the slow CPU decoder.
        n_gpus = _cuda_device_count()
        other = next((i for i in range(n_gpus) if i != gpu_index), None)
        attempts: list[tuple[str, list[str], str]] = []
        if other is not None:
            attempts.append(("split", ["--split-gpus"], f"{gpu_index},{other}"))
        attempts.append(("single", [], str(gpu_index)))
        attempts.append(("cpu-decoder", ["--offload-vae"], str(gpu_index)))

        for n, (mode, flags, visible) in enumerate(attempts):
            env["CUDA_VISIBLE_DEVICES"] = visible
            cmd = [
                str(FLASHWORLD_PYTHON), str(WORKER),
                "--image", str(image_path), "--out-ply", str(output_ply_path),
                "--meta", str(meta_path), "--progress", str(prog_path),
                "--deg", f"{deg:.1f}", "--prompt", prompt, *flags,
            ]
            if orbit:
                cmd.append("--orbit")
            if focal_px:
                cmd += ["--focal-px", f"{focal_px:.4f}"]
            logger.info("FlashWorld attempt '%s' on GPU(s) %s", mode, visible)
            proc = run_cancellable(cmd, cancel, on_poll=poll, cwd=str(FLASHWORLD_DIR), env=env)
            if proc.returncode == 0:
                break
            errors = [l[6:] for l in (proc.stdout or "").splitlines() if l.startswith("ERROR ")]
            if proc.returncode == OOM_EXIT and n + 1 < len(attempts):
                nxt = attempts[n + 1][0]
                logger.warning("FlashWorld '%s' ran out of GPU memory (%s); trying '%s'",
                               mode, errors[-1] if errors else "?", nxt)
                if callable(progress_cb):
                    progress_cb(lo, "Out of GPU memory: retrying FlashWorld "
                                    + ("on one GPU..." if nxt == "single" else "with the slow CPU decoder..."))
                continue
            tail = errors[-1] if errors else (proc.stderr or proc.stdout or "").strip()[-2000:]
            raise RuntimeError(f"FlashWorld failed (exit {proc.returncode}): {tail}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        logger.info("FlashWorld: %s", meta)
        return meta
