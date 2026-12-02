"""Standalone worker: images -> full-resolution Apple SHARP Gaussians as .npz files.

    python -m backend.app.backends.sharp_gaussians_worker --out DIR [--f-px F] IMG [IMG ...]

Each IMG becomes DIR/<stem>.npz with (all in SHARP's camera frame, OpenCV axes):
    means (N,3) float32, scales (N,3), quats_wxyz (N,4), rgb (N,3) sRGB, opacity (N,)
    side (grid side; splats are 2 x side x side, layer-major, row-major pixels),
    f_px, width, height
--f-px forces the focal length (used for the extended-parallax views, which are
rendered with the main photo's intrinsics); otherwise it comes from EXIF like
`sharp predict` (30 mm fallback).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--f-px", type=float, default=0.0)
    ap.add_argument("--checkpoint", type=str, default="")
    ap.add_argument("images", type=Path, nargs="+")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from sharp.cli.predict import DEFAULT_MODEL_URL
    from sharp.models import PredictorParams, create_predictor
    from sharp.utils import color_space as cs_utils
    from sharp.utils import io as sharp_io
    from sharp.utils.gaussians import Gaussians3D, unproject_gaussians

    internal = 1536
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

    args.out.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(args.images):
        image, _, f_px = sharp_io.load_rgb(path)
        image = np.ascontiguousarray(image[..., :3])
        if args.f_px > 0:
            f_px = args.f_px
        h, w = image.shape[:2]
        with torch.no_grad():
            image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
            disparity_factor = torch.tensor([f_px / w]).float().to(device)
            resized = F.interpolate(
                image_pt[None], size=(internal, internal), mode="bilinear", align_corners=True
            )
            # Network in fp16 (verified ~0.1% position error); post-processing in fp32
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                g_ndc = predictor(resized, disparity_factor)
            g_ndc = Gaussians3D(*[t.float() for t in g_ndc])
            intr = torch.tensor(
                [[f_px, 0, w / 2, 0], [0, f_px, h / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
            ).float().to(device)
            intr[0] *= internal / w
            intr[1] *= internal / h
            g = unproject_gaussians(g_ndc, torch.eye(4).to(device), intr, (internal, internal))
        n = g.mean_vectors.shape[1]
        side = math.isqrt(n // 2)
        if 2 * side * side != n:
            print(f"ERROR unexpected SHARP layout: {n} splats", flush=True)
            return 3
        np.savez(
            args.out / f"{path.stem}.npz",
            means=g.mean_vectors[0].float().cpu().numpy(),
            scales=g.singular_values[0].float().cpu().numpy(),
            quats_wxyz=g.quaternions[0].float().cpu().numpy(),
            rgb=cs_utils.linearRGB2sRGB(g.colors[0]).clamp(0, 1).float().cpu().numpy(),
            opacity=g.opacities[0].float().cpu().numpy(),
            side=side,
            f_px=f_px,
            width=w,
            height=h,
        )
        print(f"IMAGE {i + 1}/{len(args.images)}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
