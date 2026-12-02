"""Standalone FlashWorld worker (runs in /opt/flashworld-venv: torch 2.6 + pinned diffusers).

    /opt/flashworld-venv/bin/python flashworld_worker.py --image IMG --out-ply OUT.ply \
        --meta OUT.json --progress PROGRESS.txt [--deg 25] [--prompt TEXT] [--offload-vae]

FlashWorld (ICLR 2026) generates a whole 3D Gaussian scene from one image in a single
pass, given a camera path: all views come out of one model, so the fill behind people
and past the frame edges is consistent across viewpoints. We give it a 24-camera path
that sweeps left/right and up/down around the photo's viewpoint (photo = middle frame)
and export the Gaussians in the photo camera's frame with OpenCV axes (+x right, +y down,
+z forward), the same convention as Apple SHARP scenes.

Exit code 3 = CUDA out of memory (the caller retries with --offload-vae).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

FW_DIR = Path(os.getenv("SPLATTER_FLASHWORLD_DIR", "/opt/flashworld"))
CKPT_REPO = "imlixinyang/FlashWorld"
CKPT_REV = "6a8e88c6f88678ac098e4c82675f0aee555d6e5d"
N_FRAMES = 24
SH_C0 = 0.28209479177387814


def _rot_x(t):
    import numpy as np

    c, s = math.cos(t), math.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_y(t):
    import numpy as np

    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _quat_wxyz(m):
    import numpy as np

    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = 0.5 / math.sqrt(tr + 1.0)
        q = [0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def plan_path(deg: float, n: int = N_FRAMES, pivot: float = 1.0):
    """OpenGL c2w matrices (camera looks down -z): an S-shaped sweep around a pivot
    `pivot` units in front of the photo camera. Frame n//2 is the photo itself."""
    import numpy as np

    mid = n // 2
    theta = math.radians(deg)
    out = []
    for i in range(n):
        s = (i - mid) / mid
        rot = _rot_y(theta * s) @ _rot_x(0.5 * theta * math.sin(math.pi * s))
        c2w = np.eye(4)
        c2w[:3, :3] = rot
        c2w[:3, 3] = np.array([0.0, 0.0, -pivot]) + rot @ np.array([0.0, 0.0, pivot])
        out.append(c2w)
    return out, mid


def focal_px(img, w: int, h: int) -> float:
    """35 mm-equivalent focal length from EXIF (30 mm fallback, as Apple SHARP does)."""
    f35 = None
    try:
        exif = img.getexif()
        sub = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
        f35 = sub.get(0xA405) or exif.get(0xA405)  # FocalLengthIn35mmFilm
        if not f35:
            f = sub.get(0x920A) or exif.get(0x920A)  # FocalLength (assume 35 mm-ish if large)
            f35 = float(f) * (8.4 if f and float(f) < 10 else 1.0) if f else None
    except Exception:
        f35 = None
    f35 = float(f35) if f35 and float(f35) >= 1 else 30.0
    return f35 * math.hypot(w, h) / math.hypot(36.0, 24.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--out-ply", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--progress", type=Path, required=True)
    ap.add_argument("--deg", type=float, default=25.0)
    ap.add_argument("--prompt", type=str, default="")
    ap.add_argument("--offload-vae", action="store_true")
    args = ap.parse_args()

    def progress(msg: str) -> None:
        args.progress.write_text(msg, encoding="utf-8")
        print(msg, flush=True)

    sys.path.insert(0, str(FW_DIR))
    os.chdir(FW_DIR)
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image, ImageOps
    from plyfile import PlyData, PlyElement

    progress("Loading FlashWorld (Wan2.2-5B; first run downloads ~35 GB)...")
    t0 = time.time()
    from app import GenerationSystem  # noqa: E402  (pinned FlashWorld code)

    ckpt = hf_hub_download(CKPT_REPO, "model.ckpt", revision=CKPT_REV)
    try:
        system = GenerationSystem(
            ckpt_path=ckpt,
            device=torch.device("cuda"),
            offload_t5=True,
            offload_vae=args.offload_vae,
            offload_transformer_during_vae=True,
        )
    except torch.OutOfMemoryError:
        print("ERROR CUDA out of memory while loading", flush=True)
        return 3
    print(f"LOADED {time.time() - t0:.1f}s", flush=True)

    raw = Image.open(args.image)
    focal = focal_px(raw, *ImageOps.exif_transpose(raw).size)
    img = ImageOps.exif_transpose(raw).convert("RGB")
    w0, h0 = img.size
    # FlashWorld is trained at 480x704; portrait photos use the transposed canvas
    out_h, out_w = (480, 704) if w0 >= h0 else (704, 480)
    scale = out_h / h0 if out_h / h0 > out_w / w0 else out_w / w0
    crop_w, crop_h = int(out_w / scale), int(out_h / scale)
    left, top = (w0 - crop_w) // 2, (h0 - crop_h) // 2
    img = img.crop((left, top, left + crop_w, top + crop_h)).resize((out_w, out_h), Image.Resampling.LANCZOS)
    fx = fy = focal * scale
    cx, cy = (w0 / 2 - left) * scale, (h0 / 2 - top) * scale

    c2ws, mid = plan_path(args.deg)
    cams = torch.stack([
        torch.tensor([*_quat_wxyz(c[:3, :3]), *c[:3, 3], fx / out_w, fy / out_h, cx / out_w, cy / out_h],
                     dtype=torch.float32)
        for c in c2ws
    ])
    image = torch.from_numpy(np.asarray(img)).float().permute(2, 0, 1) / 255.0 * 2 - 1

    progress(f"FlashWorld generating the 3D scene ({out_w}x{out_h}, ±{args.deg:.0f}°)...")
    t1 = time.time()
    try:
        scene_params, _ref_w2c, t_norm = system.generate(cams, N_FRAMES, image, args.prompt, mid, out_h, out_w)
    except torch.OutOfMemoryError:
        print("ERROR CUDA out of memory while generating", flush=True)
        return 3
    print(f"GENERATED {time.time() - t1:.1f}s", flush=True)

    progress("Exporting Gaussians...")
    from utils import export_gaussians  # noqa: E402

    raw_ply = args.out_ply.with_suffix(".raw.ply")
    export_gaussians(scene_params.detach().cpu(), opacity_threshold=0.001, T_norm=t_norm, ply_path=str(raw_ply))
    v = PlyData.read(str(raw_ply))["vertex"].data
    raw_ply.unlink(missing_ok=True)

    # Model world = first path camera's frame (OpenGL). Map into the photo camera's frame,
    # then flip to OpenCV axes (180° about x): p' = F * inv(c2w_mid) * c2w_0 * p.
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    m = flip @ np.linalg.inv(c2ws[mid]) @ c2ws[0]
    rot = m[:3, :3]
    xyz = np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float64) @ rot.T + m[:3, 3]
    qw = np.stack([v[f"rot_{i}"] for i in range(4)], -1).astype(np.float64)
    qw /= np.maximum(np.linalg.norm(qw, axis=-1, keepdims=True), 1e-12)
    a = _quat_wxyz(rot)
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = qw[:, 0], qw[:, 1], qw[:, 2], qw[:, 3]
    quats = np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], -1)

    n = len(xyz)
    fields = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    out = np.zeros(n, dtype=[(f, "<f4") for f in fields])
    out["x"], out["y"], out["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    for i in range(3):  # keep the base colour; higher SH would need rotating too
        out[f"f_dc_{i}"] = v[f"f_dc_{i}"]
        out[f"scale_{i}"] = v[f"scale_{i}"]
    out["opacity"] = v["opacity"]
    for i in range(4):
        out[f"rot_{i}"] = quats[:, i]
    args.out_ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(out, "vertex")], text=False, byte_order="<").write(str(args.out_ply))

    # Depth of the central subject, for the viewer's orbit target
    z = xyz[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = xyz[:, 0] / z
        vv = xyz[:, 1] / z
    centre = (z > 0) & (np.abs(u) < 0.15) & (np.abs(vv) < 0.15)
    depth = float(np.median(z[centre])) if int(centre.sum()) > 50 else float(np.median(z[z > 0]))
    args.meta.write_text(json.dumps({
        "splats": int(n), "subject_depth": depth, "width": out_w, "height": out_h,
        "focal_px": fx, "deg": args.deg, "offload_vae": bool(args.offload_vae),
    }), encoding="utf-8")
    print(f"DONE {n} splats, subject depth {depth:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
