"""Per-scene job logs: every log line emitted by a generation job's thread goes to job.log."""

from __future__ import annotations

import logging
import platform
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

JOB_LOG_NAME = "job.log"
_FORMAT = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class _ThreadFileHandler(logging.Handler):
    """Writes only records logged from one thread (the job's executor thread)."""

    def __init__(self, path: Path, thread_id: int) -> None:
        super().__init__(level=logging.DEBUG)
        self._thread_id = thread_id
        self._fh = path.open("a", encoding="utf-8")
        self.setFormatter(_FORMAT)

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self._thread_id:
            return
        try:
            self._fh.write(self.format(record) + "\n")
            self._fh.flush()
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        try:
            self._fh.close()
        finally:
            super().close()


def _environment_summary() -> list[str]:
    lines = [f"python {platform.python_version()} on {platform.platform()}"]
    try:
        import torch

        lines.append(f"torch {torch.__version__} (CUDA {torch.version.cuda})")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                lines.append(f"cuda:{i} {p.name} {p.total_memory / 2**30:.1f} GiB")
    except Exception as exc:  # torch missing or CUDA init failure: still useful to know
        lines.append(f"torch unavailable: {exc}")
    try:  # what else is on the GPUs right now (other containers, llama-swap, ...)
        from .sysstats import _gpu_stats_nvml, _gpu_stats_smi, _nvml

        nv = _nvml()
        for g in _gpu_stats_nvml(nv) if nv else _gpu_stats_smi():
            lines.append(
                f"gpu{g['index']} in use: {g['mem_used_mb'] / 1024:.1f}/{g['mem_total_mb'] / 1024:.1f} GiB, "
                f"load {g['util_pct']:.0f}%"
            )
    except Exception as exc:
        lines.append(f"gpu usage unavailable: {exc}")
    try:
        import psutil

        vm = psutil.virtual_memory()
        lines.append(f"ram: {vm.available / 2**30:.1f} GiB available of {vm.total / 2**30:.1f} GiB")
    except Exception:
        pass
    return lines


@contextmanager
def capture_job_log(scene_dir: Path, header: dict[str, Any]) -> Iterator[Path]:
    """Append this thread's log records to <scene_dir>/job.log while the block runs."""
    scene_dir.mkdir(parents=True, exist_ok=True)
    path = scene_dir / JOB_LOG_NAME
    handler = _ThreadFileHandler(path, threading.get_ident())
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        log = logging.getLogger("splatter.job")
        log.info("===== job started %s =====", datetime.now(timezone.utc).isoformat())
        for k, v in header.items():
            log.info("%s: %s", k, v)
        for line in _environment_summary():
            log.info("env: %s", line)
        yield path
    finally:
        root.removeHandler(handler)
        handler.close()
