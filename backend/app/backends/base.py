"""Abstract base class for 3D Gaussian Splat generation backends."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import tempfile
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..models import BackendInfo, CameraPreset

# Child-process output goes to the per-scene job.log (DEBUG), not the container console.
_subprocess_log = logging.getLogger("splatter.subprocess")
_subprocess_log.setLevel(logging.DEBUG)
SUBPROCESS_LOG_LINES = 400


def _log_subprocess_output(cmd: list[str], code: int | None, out: str, err: str, secs: float) -> None:
    """Log a finished child's output tail, collapsing tqdm-style carriage-return redraws."""
    label = " ".join(Path(str(c)).name if i == 0 else str(c) for i, c in enumerate(cmd[:4]))
    lines: list[str] = []
    for stream, text in (("stdout", out), ("stderr", err)):
        for raw in (text or "").split("\n"):  # not splitlines(): that also splits on \r
            line = raw.rsplit("\r", 1)[-1].rstrip()
            if line:
                lines.append(f"[{stream}] {line}")
    dropped = max(0, len(lines) - SUBPROCESS_LOG_LINES)
    body = "\n".join(lines[-SUBPROCESS_LOG_LINES:])
    _subprocess_log.debug(
        "%s ... exited %s after %.1fs (%d output lines%s)\n%s",
        label, code, secs, len(lines),
        f", first {dropped} omitted" if dropped else "", body,
    )


class JobCancelled(BaseException):
    """Raised when the user cancels a generation job.

    Subclasses BaseException (like KeyboardInterrupt) so the pipeline's many
    best-effort `except Exception` fallbacks cannot swallow a cancellation.
    """


def check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelled()


def run_cancellable(
    cmd: list[str],
    cancel_event: threading.Event | None = None,
    poll_seconds: float = 1.0,
    markers: dict[str, float | None] | None = None,
    on_poll: Any = None,
    **popen_kwargs: Any,
) -> subprocess.CompletedProcess[str]:
    """subprocess.run(..., capture_output=True, text=True) that a cancel event can kill.

    The child runs in its own process group so the whole tree (e.g. SEVA's Python
    process and any workers) is terminated on cancel. Output goes to temp files to
    avoid pipe-buffer deadlocks on long, chatty runs.

    `markers` maps substrings to None; each is set to the seconds since start at which
    it first appeared in stdout/stderr (used to split SEVA model-load vs sampling time).
    """
    import time as _time

    t0 = _time.monotonic()
    with tempfile.TemporaryFile("w+") as out_f, tempfile.TemporaryFile("w+") as err_f:
        proc = subprocess.Popen(
            cmd,
            stdout=out_f,
            stderr=err_f,
            text=True,
            start_new_session=True,
            **popen_kwargs,
        )
        try:
            while True:
                try:
                    proc.wait(timeout=poll_seconds)
                    break
                except subprocess.TimeoutExpired:
                    if callable(on_poll):
                        on_poll()  # may raise JobCancelled (via the progress callback)
                    if markers and any(v is None for v in markers.values()):
                        _scan_markers(markers, (out_f, err_f), _time.monotonic() - t0)
                    if cancel_event is not None and cancel_event.is_set():
                        _kill_group(proc)
                        raise JobCancelled()
        except BaseException:
            if proc.poll() is None:
                _kill_group(proc)
            raise
        out_f.seek(0)
        err_f.seek(0)
        out, err = out_f.read(), err_f.read()
        _log_subprocess_output(cmd, proc.returncode, out, err, _time.monotonic() - t0)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def _scan_markers(markers: dict[str, float | None], files: tuple[Any, ...], elapsed: float) -> None:
    for f in files:
        try:
            f.flush()
            pos = f.tell()
            f.seek(0)
            text = f.read()
            f.seek(pos)
        except Exception:
            continue
        for key, seen in markers.items():
            if seen is None and key in text:
                markers[key] = round(elapsed, 1)


def _kill_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


class SplatBackend(ABC):
    """Base interface for image-to-Gaussian-Splat generators."""

    id: str
    name: str
    description: str
    recommended_vram_gb: int
    scene_type: str = "scene"
    input_type: str = "image"  # "image" or "video"
    default_camera: CameraPreset = CameraPreset()

    @abstractmethod
    def check_availability(self) -> tuple[bool, str | None]:
        """Return (is_available, optional_reason_if_unavailable)."""

    @abstractmethod
    def generate(
        self,
        image_path: Path,
        output_ply_path: Path,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Generate a 3DGS .ply file at output_ply_path from image_path."""

    def info(self) -> BackendInfo:
        available, reason = self.check_availability()
        return BackendInfo(
            id=self.id,
            name=self.name,
            description=self.description,
            available=available,
            reason=reason,
            recommended_vram_gb=self.recommended_vram_gb,
            scene_type=self.scene_type,  # type: ignore[arg-type]
            input_type=self.input_type,  # type: ignore[arg-type]
            default_camera=self.default_camera,
        )
