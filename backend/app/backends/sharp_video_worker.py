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
    bbox: tuple[np.ndarray, np.ndarray] | None = None,
) -> bytes:
    """bbox: shared quantisation box (moving-camera videos draw static.sv16 under every
    frame, so all files must share one); default is this frame's own extent."""
    n = len(means)
    if bbox is not None:
        bmin = np.asarray(bbox[0], np.float32)
        bmax = np.asarray(bbox[1], np.float32)
    else:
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


# Subject only: a second-layer splat further than this times the first layer's depth
# is background seen past the subject's edge, not the subject itself.
SUBJECT_DEPTH_RATIO = 1.25

VDA_REPO = "depth-anything/Video-Depth-Anything-Large"
VDA_REV = "7aafbcb5c6af0bac741aad2b6471894fb4761afa"
VDA_FILE = "video_depth_anything_vitl.pth"


def video_disparity(vda_dir: str, images: list[np.ndarray], device) -> np.ndarray:
    """Temporally consistent relative disparity for all frames, (N, h, w) at <= 512 px."""
    import gc

    import cv2
    import torch
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, vda_dir)
    from video_depth_anything.video_depth import VideoDepthAnything  # noqa: E402

    model = VideoDepthAnything(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
    ckpt = hf_hub_download(VDA_REPO, VDA_FILE, revision=VDA_REV)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    model = model.to(device).eval()
    try:
        frames = np.stack(images)
        depths, _ = model.infer_video_depth(frames, 24, input_size=518, device=device.type)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    h, w = images[0].shape[:2]
    sc = min(1.0, 512 / max(h, w))
    size = (max(1, round(w * sc)), max(1, round(h * sc)))
    return np.stack([cv2.resize(d.astype(np.float32), size, interpolation=cv2.INTER_AREA) for d in depths])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=float, default=3.0)
    ap.add_argument("--focal-35mm", type=float, default=28.0)
    ap.add_argument("--checkpoint", type=str, default="")
    ap.add_argument("--min-opacity", type=float, default=0.05)
    ap.add_argument("--clean-edges", action="store_true", help="remove depth-edge rubber sheets")
    ap.add_argument("--bg-fill", action="store_true", help="fixed camera: shared background plate")
    ap.add_argument("--stable-depth", action="store_true", help="Video Depth Anything correction")
    ap.add_argument("--vda-dir", type=str, default="/opt/video-depth-anything")
    ap.add_argument("--static-iters", type=int, default=5000)
    ap.add_argument("--subject-only", action="store_true", help="cut away everything but the subject")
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
        if stride > 1.0 and 2 * side * side == n_total:
            # Two layers on a square pixel grid (layer-major): keep every `stride`-th pixel.
            # Fractional strides (custom splat counts) pick the nearest grid rows/columns.
            keep = torch.unique(torch.round(torch.arange(0, side, stride, device=device)).long().clamp(max=side - 1))
            idx = torch.arange(n_total, device=device).view(2, side, side)[:, keep][:, :, keep]
            g_ndc = Gaussians3D(*[t[:, idx.reshape(-1)] for t in g_ndc])
            scale_mult = side / float(len(keep))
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
    from backend.app.backends import video_enhance as ve

    images = [np.asarray(Image.open(fp).convert("RGB")) for fp in frames]
    h, w = images[0].shape[:2]
    s = max(1.0, float(args.stride))
    stats: dict = {"clean_edges": bool(args.clean_edges)}

    # Subject only: soft mattes per frame; no background plate or static scene is built
    mattes = None
    if args.subject_only:
        print("STAGE cutting out the subject", flush=True)
        from backend.app.backends.subject_matting import SubjectMatter, clean_matte

        matter = SubjectMatter(0)
        try:
            mattes = [clean_matte(matter(Image.fromarray(im))) for im in images]
        finally:
            matter.close()
        stats["subject_only"] = True
        stats["subject_coverage_pct"] = round(100 * float(np.median([(m > 0.5).mean() for m in mattes])), 2)

    # 2) Subject mattes + fixed-camera check + clean background plate
    masks = None
    plate = None
    if args.bg_fill and mattes is None:
        try:
            print("STAGE cutting out the moving subject", flush=True)
            from backend.app.backends.subject_matting import SubjectMatter

            matter = SubjectMatter(0)
            try:
                masks = [matter(Image.fromarray(im)) > 0.35 for im in images]
            finally:
                matter.close()
            import cv2

            small = [cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (256, max(16, round(256 * h / w)))) for im in images]
            small_m = [cv2.resize(m.astype(np.uint8), (256, small[0].shape[0])) > 0 for m in masks]
            small_m = [cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for m in small_m]
            static, score = ve.camera_is_static(small, small_m)
            stats["camera_static"] = bool(static)
            stats["camera_motion_score"] = round(score, 2)
            if static:
                dil = [cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0 for m in masks]
                plate, never = ve.clean_plate(images, dil)
                stats["plate_never_seen_pct"] = round(100 * float(never.mean()), 2)
                Image.fromarray(plate).save(args.out.parent / "background_plate.jpg", quality=90)
                print(f"BACKGROUND static camera (motion {score:.1f}); {100 * never.mean():.1f}% of the plate never visible", flush=True)
            else:
                print(f"BACKGROUND camera moves (motion {score:.1f}); per-frame backgrounds kept", flush=True)
        except Exception as exc:
            print(f"WARN background fill unavailable: {exc}", flush=True)
            stats["bg_fill"] = f"unavailable: {exc}"
            masks, plate = None, None

    # 1) Temporally consistent depth for the whole clip (Video Depth Anything)
    disp = None
    if args.stable_depth and stats.get("camera_static") is not False:
        # (moving cameras take their depth from the fused static scene instead)
        try:
            print("STAGE stable depth (Video Depth Anything)", flush=True)
            disp = video_disparity(args.vda_dir, images, device)
            stats["stable_depth"] = True
        except Exception as exc:  # optional: fall back to per-frame scale smoothing
            print(f"WARN stable depth unavailable: {exc}", flush=True)
            stats["stable_depth"] = f"unavailable: {exc}"

    t0 = time.time()
    if args.checkpoint:
        state_dict = torch.load(args.checkpoint, weights_only=True)
    else:
        state_dict = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=False)
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    predictor.eval().to(device)
    print(f"LOADED {time.time() - t0:.1f}s", flush=True)

    def run_sharp(img: np.ndarray, f_override: float | None = None):
        f_px = f_override or float(sharp_io.convert_focallength(w, h, args.focal_35mm))
        g, mult = predict_thinned(img, f_px, s)
        n = math.isqrt(g.mean_vectors.shape[1] // 2)
        return (
            g.mean_vectors[0].float().cpu().numpy(),
            (g.singular_values[0] * mult).float().cpu().numpy(),
            g.quaternions[0].float().cpu().numpy(),
            cs_utils.linearRGB2sRGB(g.colors[0]).clamp(0, 1).float().cpu().numpy(),
            g.opacities[0].float().cpu().numpy().reshape(-1),
            n,
            f_px,
        )

    # Moving camera: one fused static scene + per-frame moving subjects
    if masks is not None and plate is None and stats.get("camera_static") is False:
        from backend.app.backends.video_moving import build_moving_scene

        counts = [0] * len(images)

        def write_frame(i: int, parts: tuple, bbox: tuple) -> None:
            name = f"f{i:04d}.sv16"
            tmp = args.out / (name + ".tmp")
            tmp.write_bytes(pack_sv16(*parts, bbox=bbox))
            tmp.replace(args.out / name)
            counts[i] = int(len(parts[0]))

        def write_static(parts: tuple, bbox: tuple) -> None:
            (args.out / "static.sv16").write_bytes(pack_sv16(*parts, bbox=bbox))

        try:
            extra = build_moving_scene(
                frames, images, masks, run_sharp, write_frame, write_static,
                args.static_iters, args.min_opacity, bool(args.clean_edges), stats,
            )
        except Exception as exc:
            print(f"WARN moving-camera reconstruction failed ({exc}); using per-frame splats", flush=True)
            stats["moving_camera"] = f"failed: {exc}"
            extra = None
        if extra is not None:
            (args.out / "frames.json").write_text(json.dumps([
                {"file": f"f{i:04d}.sv16", "count": counts[i], "median_depth": extra["target_depth"]}
                for i in range(len(images))
            ]), encoding="utf-8")
            (args.out / "first_frame.json").write_text(
                json.dumps({"focal_px": extra["focal_px"], "width": w, "height": h}), encoding="utf-8"
            )
            (args.out / "moving.json").write_text(json.dumps(extra), encoding="utf-8")
            (args.out / "enhance.json").write_text(json.dumps(stats), encoding="utf-8")
            print(f"STATS {json.dumps(stats)}", flush=True)
            print("DONE", flush=True)
            return 0
        for f in args.out.glob("f*.sv16"):
            f.unlink()
        (args.out / "static.sv16").unlink(missing_ok=True)

    # VDA disparity -> SHARP depth mapping, fitted once on the first frames
    ab = None
    if disp is not None:
        ds, zs = [], []
        for k in range(min(8, len(images))):
            m_, _, _, _, o_, n_, _ = run_sharp(images[k])
            z0 = m_[: n_ * n_, 2].reshape(n_, n_)
            dg = ve.grid_sample(disp[k], n_)
            ok = (o_[: n_ * n_].reshape(n_, n_) > 0.5) & ~ve.depth_edges(z0)
            ds.append(dg[ok])
            zs.append(z0[ok])
        ab = ve.fit_disparity_to_depth(np.concatenate(ds), np.concatenate(zs))
        if ab is None:
            print("WARN stable depth: could not fit Video Depth Anything to SHARP; using scale smoothing", flush=True)
            stats["stable_depth"] = "fit failed"
        else:
            stats["vda_fit"] = [round(ab[0], 5), round(ab[1], 5)]

    # Background plate -> one shared splat
    bg = None
    if plate is not None:
        pm, ps, pq, pc, po, pn, _ = run_sharp(plate)
        if ab is not None:
            # Background depth from the median VDA disparity of background pixels
            bg_disp = np.median(np.stack([d for d in disp[:: max(1, len(disp) // 30)]]), axis=0)
            c = ve.depth_correction(pm[: pn * pn, 2].reshape(pn, pn), ve.grid_sample(bg_disp, pn), *ab).reshape(-1)
            c = np.concatenate([c, c])[:, None]
            pm, ps = pm * c, ps * c
        keep = po > args.min_opacity
        bg = (pm[keep], ps[keep], pq[keep], pc[keep], po[keep])
        bg_z0 = pm[: pn * pn, 2].reshape(pn, pn)
        stats["background_splats"] = int(keep.sum())

    depth_ema: float | None = None
    meta_frames = []
    removed_sheets = 0
    for i, img in enumerate(images):
        means, scales, quats, rgb, opa, n, f_px = run_sharp(img)
        nn = n * n
        keep = opa > args.min_opacity
        if args.clean_edges:
            sheet = ve.rubber_sheets(means, scales, quats, n)
            removed_sheets += int((sheet & keep).sum())
            keep &= ~sheet

        z0 = means[:nn, 2].reshape(n, n)
        if ab is not None:
            # Per-pixel pull towards Video Depth Anything's temporally consistent depth
            c = ve.depth_correction(z0, ve.grid_sample(disp[i], n), *ab).reshape(-1)
            c = np.concatenate([c, c])[:, None]
            means, scales = means * c, scales * c
        elif bg is not None and masks is not None:
            # Put the subject on the background plate's depth scale (also steadies it)
            fg_grid = ve.grid_sample(masks[i].astype(np.uint8) * 255, n) > 64
            k = ve.subject_scale(z0, bg_z0, fg_grid)
            if k is not None:
                means, scales = means * k, scales * k
        else:
            # Temporal depth stabilisation: SHARP's per-frame metric scale wobbles
            # slightly ("breathing"); follow a smoothed track of the central depth.
            z = means[:, 2]
            solid = z[opa > 0.5] if int((opa > 0.5).sum()) > 100 else z
            med = float(np.median(solid))
            depth_ema = med if depth_ema is None else 0.8 * depth_ema + 0.2 * med
            k = depth_ema / max(med, 1e-6)
            means, scales = means * k, scales * k

        if mattes is not None:
            # Subject only: pixels on the matte, opacity softened by it at the edges. The
            # second layer is what SHARP guesses lies behind; keep it only where it stays
            # on the subject (close behind the first layer), not the background beyond it.
            a_grid = ve.grid_sample((mattes[i] * 255).astype(np.uint8), n).astype(np.float32).reshape(-1) / 255.0
            z = means[:, 2]
            near = np.concatenate([np.ones(nn, bool), z[nn:] < SUBJECT_DEPTH_RATIO * z[:nn]])
            keep &= np.concatenate([a_grid, a_grid]) > 0.5
            keep &= near
            opa = opa * np.concatenate([a_grid, a_grid])
            if not keep.any():
                # nothing found in this frame: one invisible splat keeps the file valid
                keep[0] = True
                opa = opa.copy()
                opa[0] = 0.0
            means, scales, quats, rgb, opa = means[keep], scales[keep], quats[keep], rgb[keep], opa[keep]
        elif bg is not None and masks is not None:
            # Subject only from this frame; everything else from the shared background
            import cv2

            fg_grid = ve.grid_sample(masks[i].astype(np.uint8) * 255, n) > 64
            fg_grid = cv2.dilate(fg_grid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            fg = np.concatenate([fg_grid.reshape(-1), fg_grid.reshape(-1)])
            keep &= fg
            parts = [(means[keep], scales[keep], quats[keep], rgb[keep], opa[keep]), bg]
            means, scales, quats, rgb, opa = (np.concatenate([p[j] for p in parts]) for j in range(5))
        else:
            means, scales, quats, rgb, opa = means[keep], scales[keep], quats[keep], rgb[keep], opa[keep]

        blob = pack_sv16(means, scales, quats, rgb, opa)
        name = f"f{i:04d}.sv16"
        tmp = args.out / (name + ".tmp")
        tmp.write_bytes(blob)
        tmp.replace(args.out / name)
        zc = means[:, 2]
        meta_frames.append({"file": name, "count": int(len(means)), "median_depth": float(np.median(zc[zc > 0])) if (zc > 0).any() else 1.0})
        if i == 0:
            (args.out / "first_frame.json").write_text(
                json.dumps({"focal_px": f_px, "width": w, "height": h}), encoding="utf-8"
            )
        print(f"FRAME {i + 1}/{len(images)}", flush=True)

    stats["rubber_sheets_removed"] = removed_sheets
    (args.out / "frames.json").write_text(json.dumps(meta_frames), encoding="utf-8")
    (args.out / "enhance.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"STATS {json.dumps(stats)}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
