"""Compact SV16 copies of .ply splats for the lightweight (phone) viewer.

Same 16-bytes-per-splat format as the 3D-video frames (backends/sharp_video_worker.py,
pack_sv16) and the browser-side converter (frontend/src/splatData.ts, plyToSv16):
"SV16", uint32 count, float32 bmin[3], float32 bmax[3], then per splat
u16 x/y/z, u8 log-scales over [-10, 3], int8 quaternion xyz (w >= 0), u8 rgba.
About a quarter of the .ply size, and the phone doesn't have to convert it.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

LOG_SCALE_MIN = -10.0
LOG_SCALE_MAX = 3.0
SH_C0 = 0.28209479177387814
# Splats below ~0.4% opacity are invisible: leave them out (same cut as the browser)
MIN_OPACITY_LOGIT = -5.5

SV16_DTYPE = np.dtype(
    [
        ("x", "<u2"), ("y", "<u2"), ("z", "<u2"),
        ("sx", "u1"), ("sy", "u1"), ("sz", "u1"),
        ("qx", "i1"), ("qy", "i1"), ("qz", "i1"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1"),
    ]
)
assert SV16_DTYPE.itemsize == 16


def ply_to_sv16(ply_path: Path) -> bytes:
    from plyfile import PlyData

    v = PlyData.read(str(ply_path))["vertex"].data
    names = v.dtype.names
    need = ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    missing = [p for p in need if p not in names]
    if missing:
        raise ValueError(f"not a Gaussian splat (missing {', '.join(missing)})")
    f = lambda k: np.asarray(v[k], np.float32)  # noqa: E731
    keep = f("opacity") > MIN_OPACITY_LOGIT
    means = np.stack([f("x"), f("y"), f("z")], 1)[keep]
    log_scales = np.stack([f("scale_0"), f("scale_1"), f("scale_2")], 1)[keep]
    quats = np.stack([f("rot_0"), f("rot_1"), f("rot_2"), f("rot_3")], 1)[keep]
    if all(k in names for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
        rgb = np.stack([f("f_dc_0"), f("f_dc_1"), f("f_dc_2")], 1)[keep] * SH_C0 + 0.5
    elif all(k in names for k in ("red", "green", "blue")):
        rgb = np.stack([f("red"), f("green"), f("blue")], 1)[keep] / 255.0
    else:
        rgb = np.full((len(means), 3), 0.7, np.float32)
    opacity = 1.0 / (1.0 + np.exp(-f("opacity")[keep]))

    n = len(means)
    if n:
        bmin = means.min(axis=0).astype(np.float32)
        bmax = means.max(axis=0).astype(np.float32)
    else:
        bmin = np.zeros(3, np.float32)
        bmax = np.ones(3, np.float32)
    extent = np.maximum(bmax - bmin, 1e-6)
    out = np.empty(n, dtype=SV16_DTYPE)
    q = np.clip(np.round((means - bmin) / extent * 65535.0), 0, 65535).astype(np.uint16)
    out["x"], out["y"], out["z"] = q[:, 0], q[:, 1], q[:, 2]
    ls = np.clip(np.round((log_scales - LOG_SCALE_MIN) / (LOG_SCALE_MAX - LOG_SCALE_MIN) * 255.0), 0, 255)
    out["sx"], out["sy"], out["sz"] = ls[:, 0], ls[:, 1], ls[:, 2]
    qn = quats / np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)
    qn = qn * np.where(qn[:, :1] < 0, -1.0, 1.0)  # w >= 0 so it can be reconstructed
    qi = np.clip(np.round(qn[:, 1:] * 127.0), -127, 127).astype(np.int8)
    out["qx"], out["qy"], out["qz"] = qi[:, 0], qi[:, 1], qi[:, 2]
    c = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    out["r"], out["g"], out["b"] = c[:, 0], c[:, 1], c[:, 2]
    out["a"] = np.clip(np.round(opacity * 255.0), 0, 255).astype(np.uint8)
    bmax_stored = (bmin + extent).astype(np.float32)
    header = b"SV16" + np.uint32(n).tobytes() + bmin.tobytes() + bmax_stored.tobytes()
    return header + out.tobytes()


def cached_sv16(ply_path: Path) -> Path:
    """The SV16 copy next to the .ply, rebuilt whenever the .ply changes.

    The copy carries the .ply's modification time, and any difference means stale:
    reverting an edit moves an *older* .ply back into place, so "newer than" isn't enough.
    """
    out = ply_path.with_suffix(".sv16")
    src = ply_path.stat()
    try:
        if out.stat().st_mtime_ns == src.st_mtime_ns:
            return out
    except FileNotFoundError:
        pass
    data = ply_to_sv16(ply_path)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.utime(tmp, ns=(src.st_atime_ns, src.st_mtime_ns))
    tmp.replace(out)
    return out
