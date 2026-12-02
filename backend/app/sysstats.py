"""Live system stats for the UI monitor overlay: GPUs (NVML), CPU, RAM, disks."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_nvml_lock = threading.Lock()
_nvml_state: dict[str, Any] = {"ok": None}


def _nvml():
    """pynvml module once initialised, or None (no driver / library)."""
    with _nvml_lock:
        if _nvml_state["ok"] is None:
            try:
                import pynvml

                pynvml.nvmlInit()
                _nvml_state.update(ok=True, mod=pynvml)
            except Exception as exc:
                logger.info("NVML unavailable for the system monitor (%s); using nvidia-smi", exc)
                _nvml_state["ok"] = False
        return _nvml_state.get("mod") if _nvml_state["ok"] else None


def _gpu_stats_nvml(nv) -> list[dict[str, Any]]:
    out = []
    for i in range(nv.nvmlDeviceGetCount()):
        h = nv.nvmlDeviceGetHandleByIndex(i)
        name = nv.nvmlDeviceGetName(h)
        name = name.decode() if isinstance(name, bytes) else name
        mem = nv.nvmlDeviceGetMemoryInfo(h)
        util = nv.nvmlDeviceGetUtilizationRates(h)
        gpu: dict[str, Any] = {
            "index": i,
            "name": name,
            "util_pct": float(util.gpu),
            "mem_used_mb": mem.used / 2**20,
            "mem_total_mb": mem.total / 2**20,
        }
        for key, fn in (
            ("temp_c", lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
            ("power_w", lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000.0),
            ("power_limit_w", lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0),
            ("fan_pct", lambda: nv.nvmlDeviceGetFanSpeed(h)),
        ):
            try:
                gpu[key] = float(fn())
            except Exception:
                gpu[key] = None
        out.append(gpu)
    return out


def _gpu_stats_smi() -> list[dict[str, Any]]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
                "temperature.gpu,power.draw,power.limit,fan.speed",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=3,
        )
    except Exception:
        return []
    out = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue

        def num(v: str) -> float | None:
            try:
                return float(v)
            except ValueError:
                return None

        out.append({
            "index": int(parts[0]), "name": parts[1], "util_pct": num(parts[2]) or 0.0,
            "mem_used_mb": num(parts[3]) or 0.0, "mem_total_mb": num(parts[4]) or 0.0,
            "temp_c": num(parts[5]), "power_w": num(parts[6]), "power_limit_w": num(parts[7]),
            "fan_pct": num(parts[8]),
        })
    return out


def zfs_arc_reclaimable_gb() -> float:
    """ZFS ARC above its minimum: Linux reports it as used, but ZFS frees it on demand."""
    try:
        stats = {}
        for line in Path("/proc/spl/kstat/zfs/arcstats").read_text().splitlines()[2:]:
            parts = line.split()
            if len(parts) == 3:
                stats[parts[0]] = int(parts[2])
        return max(0, stats.get("size", 0) - stats.get("c_min", 0)) / 2**30
    except (OSError, ValueError):
        return 0.0


def _cgroup_memory() -> dict[str, float] | None:
    """The container's own memory use and limit (cgroup v2), when a limit is set."""
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        used = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
    except (OSError, ValueError):
        return None
    if limit == "max":
        return {"used_gb": used / 2**30, "limit_gb": None}
    return {"used_gb": used / 2**30, "limit_gb": int(limit) / 2**30}


def _disk(path: Path) -> dict[str, Any] | None:
    try:
        u = shutil.disk_usage(path)
    except OSError:
        return None
    return {"path": str(path), "free_gb": u.free / 2**30, "total_gb": u.total / 2**30}


def collect(cache_dir: Path, data_dir: Path) -> dict[str, Any]:
    import psutil

    nv = _nvml()
    try:
        gpus = _gpu_stats_nvml(nv) if nv else _gpu_stats_smi()
    except Exception as exc:
        logger.debug("NVML query failed (%s); falling back to nvidia-smi", exc)
        gpus = _gpu_stats_smi()
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    arc = zfs_arc_reclaimable_gb()
    try:
        load = list(os.getloadavg())
    except OSError:
        load = None
    return {
        "time": time.time(),
        "gpus": gpus,
        "cpu": {
            "pct": psutil.cpu_percent(interval=None),
            "cores": psutil.cpu_count(logical=True),
            "load_avg": load,
        },
        "ram": {
            "used_gb": max(0.0, (vm.total - vm.available) / 2**30 - arc),
            "total_gb": vm.total / 2**30,
            "available_gb": vm.available / 2**30 + arc,
            "zfs_arc_gb": arc,
            "swap_used_gb": swap.used / 2**30,
            "swap_total_gb": swap.total / 2**30,
        },
        "container_mem": _cgroup_memory(),
        "disks": [d for d in (
            {**(_disk(cache_dir) or {}), "label": "Model cache"} if _disk(cache_dir) else None,
            {**(_disk(data_dir) or {}), "label": "Scenes"} if _disk(data_dir) else None,
        ) if d],
    }


def prime() -> None:
    """psutil's first cpu_percent() call returns 0; call once at startup."""
    try:
        import psutil

        psutil.cpu_percent(interval=None)
    except Exception:
        pass
