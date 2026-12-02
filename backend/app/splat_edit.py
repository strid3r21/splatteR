"""Apply browser-side splat edits: erased splats, layer placement and colour gain.

The editor sends, per layer, a bitmask of erased splats (in .ply row order), a 4x4
placement matrix (rotation x uniform scale + translation) and an RGB gain. Saving a
single untouched-placement layer keeps every original property and extra .ply element;
combined scenes are written as standard 3DGS vertices.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
CORE_PROPS = (
    ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
)


@dataclass
class LayerEdit:
    ply_path: Path
    removed_b64: str | None  # packed bitmask of erased rows (see decode_mask)
    matrix: np.ndarray  # 4x4
    gain: np.ndarray  # (3,)


def decode_mask(b64: str | None, count: int) -> np.ndarray | None:
    """Packed little-endian bitmask (bit i of byte i//8 = row i) -> bool array."""
    if not b64:
        return None
    raw = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    if raw.size != (count + 7) // 8:
        raise ValueError(f"erase mask has {raw.size} bytes, expected {(count + 7) // 8}")
    return np.unpackbits(raw, bitorder="little")[:count].astype(bool)


def split_matrix(m: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """4x4 -> (rotation 3x3, uniform scale, translation)."""
    a = m[:3, :3].astype(np.float64)
    s = float(np.cbrt(np.linalg.det(a)))
    if not np.isfinite(s) or s <= 1e-9:
        raise ValueError("placement matrix must have a positive uniform scale")
    r = a / s
    # project to the nearest rotation (guards against drift from the browser)
    u, _, vt = np.linalg.svd(r)
    r = u @ vt
    return r, s, m[:3, 3].astype(np.float64)


def _quat_from_rot(r: np.ndarray) -> np.ndarray:
    from .backends.geometry import quat_wxyz

    return np.asarray(quat_wxyz(r), dtype=np.float64)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (4,) wxyz times b (N,4) wxyz."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], -1)


def _is_identity(layer: LayerEdit) -> bool:
    return bool(np.allclose(layer.matrix, np.eye(4), atol=1e-7) and np.allclose(layer.gain, 1.0, atol=1e-6))


def _sh_rest_count(names: tuple[str, ...]) -> int:
    return sum(1 for n in names if n.startswith("f_rest_"))


def _apply_gain(dc: np.ndarray, gain: np.ndarray) -> np.ndarray:
    rgb = dc * SH_C0 + 0.5
    return ((rgb * gain[None, :]) - 0.5) / SH_C0


def compose(layers: list[LayerEdit], out_path: Path) -> int:
    """Write the edited/combined splat to out_path. Returns the splat count."""
    from plyfile import PlyData, PlyElement

    if not layers:
        raise ValueError("nothing to save")
    datas = [PlyData.read(str(layer.ply_path)) for layer in layers]
    masks: list[np.ndarray] = []
    for d, layer in zip(datas, layers):
        names = d["vertex"].data.dtype.names
        missing = [p for p in CORE_PROPS if p not in names]
        if missing:
            raise ValueError(f"{layer.ply_path.parent.name}: not a 3DGS splat (missing {', '.join(missing)})")
        n = d["vertex"].count
        try:
            removed = decode_mask(layer.removed_b64, n)
        except ValueError as exc:
            raise ValueError(f"{exc} (the scene changed since it was opened?)") from exc
        masks.append(~removed if removed is not None else np.ones(n, bool))
    if not any(m.any() for m in masks):
        raise ValueError("everything was erased")

    tmp = out_path.with_suffix(".ply.tmp")
    # One layer, nothing moved or recoloured: keep the file as-is minus erased rows
    if len(layers) == 1 and _is_identity(layers[0]):
        d = datas[0]
        v = d["vertex"].data
        keep = masks[0]
        elements = [PlyElement.describe(v[keep], "vertex")]
        elements += [e for e in d.elements if e.name != "vertex"]
        PlyData(elements, text=False, byte_order="<").write(str(tmp))
        tmp.replace(out_path)
        return int(keep.sum())

    # Keep view-dependent colour only when every layer has the same SH degree and none
    # is rotated (rotating SH coefficients isn't worth it for a few placed objects).
    rest_counts = {_sh_rest_count(d["vertex"].data.dtype.names) for d in datas}
    rotated = any(not np.allclose(split_matrix(layer.matrix)[0], np.eye(3), atol=1e-6) for layer in layers)
    n_rest = rest_counts.pop() if len(rest_counts) == 1 and not rotated else 0
    props = CORE_PROPS[:6] + [f"f_rest_{i}" for i in range(n_rest)] + CORE_PROPS[6:]
    dtype = [(p, "<f4") for p in props]

    parts = []
    for d, layer, keep in zip(datas, layers, masks):
        v = d["vertex"].data[keep]
        r, s, t = split_matrix(layer.matrix)
        out = np.empty(len(v), dtype=dtype)
        xyz = np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float64)
        xyz = (xyz * s) @ r.T + t
        out["x"], out["y"], out["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], -1).astype(np.float64)
        if not np.allclose(layer.gain, 1.0):
            dc = _apply_gain(dc, layer.gain)
        for i in range(3):
            out[f"f_dc_{i}"] = dc[:, i]
        for i in range(n_rest):
            out[f"f_rest_{i}"] = v[f"f_rest_{i}"] * (float(np.mean(layer.gain)) if not np.allclose(layer.gain, 1.0) else 1.0)
        out["opacity"] = v["opacity"]
        log_s = np.log(s)
        for i in range(3):
            out[f"scale_{i}"] = v[f"scale_{i}"].astype(np.float64) + log_s
        q = np.stack([v[f"rot_{i}"] for i in range(4)], -1).astype(np.float64)
        q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
        q = _quat_mul(_quat_from_rot(r), q)
        for i in range(4):
            out[f"rot_{i}"] = q[:, i]
        parts.append(out)
    merged = np.concatenate(parts)
    PlyData([PlyElement.describe(merged, "vertex")], text=False, byte_order="<").write(str(tmp))
    tmp.replace(out_path)
    return int(len(merged))
