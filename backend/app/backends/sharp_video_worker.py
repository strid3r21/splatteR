"""Standalone worker: video frames -> per-frame Apple SHARP Gaussians in compact SV16 files.

Run as a subprocess (so the GPU is fully released afterwards and cancellation can kill it):

    python -m backend.app.backends.sharp_video_worker --frames DIR --out DIR --stride 3

SV16 frame file layout (little endian):
    header (32 bytes): b"SV16", uint32 count, float32 bbox_min[3], float32 bbox_max[3]
    count x 16-byte splats:
        uint16 x, y, z          position quantized inside the frame's bbox
        uint8  sx, sy, sz       log-scale quantized in [LOG_SCALE_MIN, LOG_SCALE_MAX]
        int8   qx, qy, qz       unit quaternion (w >= 0 implied) * 127
        uint8  r, g, b, a       sRGB colour and opacity
Coordinates are SHARP's camera frame (OpenCV: +X right, +Y down, +Z forward).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

LOG_SCALE_MIN = -10.0
LOG_SCALE_MAX = 3.0
SV16_DTYPE = np.dtype(
    [
        ("x", "<u2"), ("y", "<u2"), ("z", "<u2"),
        ("sx", "u1"), ("sy", "u1"), ("sz", "u1"),
        ("qx", "i1"), ("qy", "i1"), ("qz", "i1"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1"),
    ]
)
assert SV16_DTYPE.itemsize == 16


def pack_sv16(
    means: np.ndarray,
    scales: np.ndarray,
    quats_wxyz: np.ndarray,
    rgb: np.ndarray,
    opacity: np.ndarray,
) -> bytes:
    n = len(means)
    bmin = means.min(axis=0).astype(np.float32)
    bmax = means.max(axis=0).astype(np.float32)
    extent = np.maximum(bmax - bmin, 1e-6)
    out = np.empty(n, dtype=SV16_DTYPE)
    q = np.clip(np.round((means - bmin) / extent * 65535.0), 0, 65535).astype(np.uint16)
    out["x"], out["y"], out["z"] = q[:, 0], q[:, 1], q[:, 2]
    ls = np.log(np.maximum(scales, 1e-12))
    ls = np.clip(np.round((ls - LOG_SCALE_MIN) / (LOG_SCALE_MAX - LOG_SCALE_MIN) * 255.0), 0, 255)
    out["sx"], out["sy"], out["sz"] = ls[:, 0], ls[:, 1], ls[:, 2]
    qn = quats_wxyz / np.maximum(np.linalg.norm(quats_wxyz, axis=-1, keepdims=True), 1e-12)
    qn = qn * np.where(qn[:, :1] < 0, -1.0, 1.0)  # w >= 0 so it can be reconstructed
    qi = np.clip(np.round(qn[:, 1:] * 127.0), -127, 127).astype(np.int8)
    out["qx"], out["qy"], out["qz"] = qi[:, 0], qi[:, 1], qi[:, 2]
    c = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    out["r"], out["g"], out["b"] = c[:, 0], c[:, 1], c[:, 2]
    out["a"] = np.clip(np.round(opacity * 255.0), 0, 255).astype(np.uint8)
    header = b"SV16" + np.uint32(n).tobytes() + bmin.tobytes() + bmax.tobytes()
    return header + out.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--focal-35mm", type=float, default=28.0)
    ap.add_argument("--checkpoint", type=str, default="")
    ap.add_argument("--min-opacity", type=float, default=0.05)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from sharp.cli.predict import DEFAULT_MODEL_URL
    from sharp.models import PredictorParams, create_predictor
    from sharp.utils import color_space as cs_utils
    from sharp.utils import io as sharp_io
    from sharp.utils.gaussians import Gaussians3D, unproject_gaussians

    internal = 1536  # SHARP's fixed network resolution

    @torch.no_grad()
    def predict_thinned(image: np.ndarray, f_px: float, stride: int) -> tuple[Gaussians3D, float]:
        """sharp.cli.predict.predict_image, but ~4x faster for video:
        - the network runs in fp16 (post-processing stays fp32; it needs linalg.inv/SVD),
        - the pixel grid is thinned BEFORE unprojection, which runs a 3x3 SVD per splat.
        Measured on an RTX 4070 SUPER: 4.3 s -> 1.0 s per frame at stride 3, with
        positions within 0.1% of the full-precision, full-resolution result."""
        image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
        _, h, w = image_pt.shape
        disparity_factor = torch.tensor([f_px / w]).float().to(device)
        resized = F.interpolate(
            image_pt[None], size=(internal, internal), mode="bilinear", align_corners=True
        )
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            g_ndc = predictor(resized, disparity_factor)
        g_ndc = Gaussians3D(*[t.float() for t in g_ndc])
        n_total = g_ndc.mean_vectors.shape[1]
        side = math.isqrt(n_total // 2)
        scale_mult = 1.0
        if stride > 1 and 2 * side * side == n_total:
            # Two layers on a square pixel grid (layer-major): keep every `stride`-th pixel.
            idx = torch.arange(n_total, device=device).view(2, side, side)[:, ::stride, ::stride]
            g_ndc = Gaussians3D(*[t[:, idx.reshape(-1)] for t in g_ndc])
            scale_mult = float(stride)
        intr = torch.tensor(
            [[f_px, 0, w / 2, 0], [0, f_px, h / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        ).float().to(device)
        intr[0] *= internal / w
        intr[1] *= internal / h
        g = unproject_gaussians(g_ndc, torch.eye(4).to(device), intr, (internal, internal))
        return g, scale_mult

    frames = sorted(args.frames.glob("*.jpg")) + sorted(args.frames.glob("*.png"))
    if not frames:
        print("ERROR no frames", flush=True)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    if args.checkpoint:
        state_dict = torch.load(args.checkpoint, weights_only=True)
    else:
        state_dict = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=False)
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    predictor.eval().to(device)
    print(f"LOADED {time.time() - t0:.1f}s", flush=True)

    s = max(1, int(args.stride))
    depth_ema: float | None = None
    meta_frames = []
    for i, fp in enumerate(frames):
        img = np.asarray(Image.open(fp).convert("RGB"))
        h, w = img.shape[:2]
        f_px = float(sharp_io.convert_focallength(w, h, args.focal_35mm))
        g, scale_mult = predict_thinned(img, f_px, s)
        # Kept splats are enlarged to cover the thinned grid's gaps
        means = g.mean_vectors[0]
        scales = g.singular_values[0] * scale_mult
        quats = g.quaternions[0]
        rgb = cs_utils.linearRGB2sRGB(g.colors[0]).clamp(0, 1)
        opa = g.opacities[0]
        keep = opa > args.min_opacity
        means, scales, quats, rgb, opa = means[keep], scales[keep], quats[keep], rgb[keep], opa[keep]

        # Temporal depth stabilisation: SHARP's per-frame metric scale wobbles slightly,
        # which reads as "breathing". Rescale each frame about the camera so its central
        # depth follows a smoothed track (slow, real depth changes are preserved).
        z = means[:, 2]
        solid = z[opa > 0.5] if int((opa > 0.5).sum()) > 100 else z
        med = float(torch.median(solid).item())
        depth_ema = med if depth_ema is None else 0.8 * depth_ema + 0.2 * med
        k = depth_ema / max(med, 1e-6)
        means = means * k
        scales = scales * k

        blob = pack_sv16(
            means.float().cpu().numpy(),
            scales.float().cpu().numpy(),
            quats.float().cpu().numpy(),
            rgb.float().cpu().numpy(),
            opa.float().cpu().numpy(),
        )
        name = f"f{i:04d}.sv16"
        tmp = args.out / (name + ".tmp")
        tmp.write_bytes(blob)
        tmp.replace(args.out / name)
        meta_frames.append({"file": name, "count": int(len(means)), "median_depth": depth_ema})
        if i == 0:
            (args.out / "first_frame.json").write_text(
                json.dumps({"focal_px": f_px, "width": w, "height": h}), encoding="utf-8"
            )
        print(f"FRAME {i + 1}/{len(frames)}", flush=True)

    (args.out / "frames.json").write_text(json.dumps(meta_frames), encoding="utf-8")
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
