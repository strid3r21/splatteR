"""Register extra subject photos to the main photo's camera with VGGT (feed-forward SfM)."""

from __future__ import annotations

import gc
import importlib.util
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

VGGT_MODEL_ID = "facebook/VGGT-1B"


def vggt_available() -> bool:
    return importlib.util.find_spec("vggt") is not None


@dataclass
class Registration:
    c2ws: np.ndarray  # (N, 4, 4) OpenCV c2w; index 0 (main photo) is identity
    ks: np.ndarray  # (N, 3, 3) pixel intrinsics in the `image_size` square grid
    subject_depth: float  # distance from main camera to the subject along +Z
    kept: list[int]  # indices of input images that registered reliably


def register_views(
    image_paths: list[Path],
    image_size: int,
    gpu_index: int = 0,
) -> Registration:
    """Jointly estimate camera poses/intrinsics for square `image_size` photos.

    Image 0 is the main photo and defines the world frame. Extra photos that VGGT
    cannot place plausibly (far away, facing away from the subject, or low
    confidence) are dropped instead of being allowed to corrupt SEVA conditioning.
    """
    import torch
    from vggt.models.vggt import VGGT  # type: ignore
    from vggt.utils.load_fn import load_and_preprocess_images  # type: ignore
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # type: ignore

    dev_idx = max(0, min(gpu_index, torch.cuda.device_count() - 1))
    device = torch.device(f"cuda:{dev_idx}")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(dev_idx)[0] >= 8 else torch.float16

    model = None
    try:
        logger.info("Registering %d views with VGGT on cuda:%d", len(image_paths), dev_idx)
        model = VGGT.from_pretrained(VGGT_MODEL_ID).to(device).eval()
        images = load_and_preprocess_images([str(p) for p in image_paths]).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
            preds = model(images)
        extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
        w2c = extri[0].float().cpu().numpy()  # (N, 3, 4)
        k_vggt = intri[0].float().cpu().numpy()  # (N, 3, 3) in VGGT's input grid
        depth = preds["depth"][0, ..., 0].float().cpu().numpy()  # (N, h, w)
        conf = preds["depth_conf"][0].float().cpu().numpy()  # (N, h, w)
        vggt_h, vggt_w = int(images.shape[-2]), int(images.shape[-1])
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    n = len(image_paths)
    c2ws = np.zeros((n, 4, 4), dtype=np.float64)
    for i in range(n):
        m = np.eye(4)
        m[:3, :4] = w2c[i]
        c2ws[i] = np.linalg.inv(m)
    # Re-anchor so the main photo is exactly the identity pose
    c2ws = np.linalg.inv(c2ws[0])[None] @ c2ws

    # Inputs are pre-cropped squares, so VGGT's "crop" preprocessing is a pure resize
    sx = image_size / float(vggt_w)
    sy = image_size / float(vggt_h)
    ks = k_vggt.copy()
    ks[:, 0, :] *= sx
    ks[:, 1, :] *= sy

    # Subject depth: robust central depth of the main photo
    h, w = depth.shape[1:]
    center = depth[0, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    center_conf = conf[0, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    valid = center[(center_conf > np.percentile(center_conf, 30)) & (center > 0)]
    subject_depth = float(np.median(valid)) if valid.size > 0 else float(np.median(depth[0]))
    subject_depth = max(subject_depth, 1e-3)
    subject = np.array([0.0, 0.0, subject_depth])

    main_conf = float(np.median(conf[0]))
    kept = [0]
    for i in range(1, n):
        pos = c2ws[i, :3, 3]
        fwd = c2ws[i, :3, 2]
        to_subj = subject - pos
        dist = float(np.linalg.norm(to_subj))
        facing = float(np.dot(fwd, to_subj / (dist + 1e-8)))
        rel_conf = float(np.median(conf[i])) / (main_conf + 1e-8)
        ok = dist < 4.0 * subject_depth and facing > 0.5 and rel_conf > 0.25
        logger.info(
            "VGGT view %d: dist=%.2fx subject, facing=%.2f, conf=%.2fx main -> %s",
            i,
            dist / subject_depth,
            facing,
            rel_conf,
            "kept" if ok else "DROPPED",
        )
        if ok:
            kept.append(i)

    return Registration(
        c2ws=c2ws.astype(np.float32),
        ks=ks.astype(np.float32),
        subject_depth=subject_depth,
        kept=kept,
    )


@dataclass
class FrameReconstruction:
    c2ws: np.ndarray  # (N, 4, 4) OpenCV c2w, world = frame 0's camera (kept frames only)
    ks: np.ndarray  # (N, 3, 3) pixel intrinsics for frames of size `frame_wh`
    points: np.ndarray  # (M, 3) confident VGGT world points
    colors: np.ndarray  # (M, 3) their RGB in [0, 1]
    kept: list[int]  # indices of the input frames that were kept
    frame_conf: list[float]  # median depth confidence per input frame


def reconstruct_frames(
    image_paths: list[Path],
    frame_wh: tuple[int, int],
    gpu_index: int = 0,
    max_points: int = 200_000,
    min_rel_conf: float = 0.35,
) -> FrameReconstruction:
    """Cameras + dense point cloud for a set of video frames (all the same size) with VGGT.

    VGGT's default preprocessing resizes to width 518 (height rounded to 14 px) and
    centre-crops anything taller than 518; intrinsics are mapped back through exactly
    that transform to the `frame_wh` grid the splat is trained at. Frames whose depth
    confidence is far below the median (motion blur, the video model changing the
    scene) are dropped.
    """
    import torch
    from vggt.models.vggt import VGGT  # type: ignore
    from vggt.utils.load_fn import load_and_preprocess_images  # type: ignore
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # type: ignore

    dev_idx = max(0, min(gpu_index, torch.cuda.device_count() - 1))
    device = torch.device(f"cuda:{dev_idx}")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(dev_idx)[0] >= 8 else torch.float16

    model = None
    try:
        logger.info("Reconstructing %d frames with VGGT on cuda:%d", len(image_paths), dev_idx)
        model = VGGT.from_pretrained(VGGT_MODEL_ID).to(device).eval()
        images = load_and_preprocess_images([str(p) for p in image_paths]).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
            preds = model(images)
        extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
        w2c = extri[0].float().cpu().numpy()
        k_vggt = intri[0].float().cpu().numpy()
        world = preds["world_points"][0].float().cpu().numpy()  # (N, h, w, 3)
        wconf = preds["world_points_conf"][0].float().cpu().numpy()  # (N, h, w)
        dconf = preds["depth_conf"][0].float().cpu().numpy()
        rgb = images.permute(0, 2, 3, 1).float().cpu().numpy()  # (N, h, w, 3) in [0, 1]
        vh, vw = int(images.shape[-2]), int(images.shape[-1])
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

    n = len(image_paths)
    fw, fh = frame_wh
    # Undo VGGT's resize (width -> 518) and centre crop (height > 518)
    scale = vw / float(fw)
    resized_h = round(fh * scale / 14) * 14
    top = max(0, (resized_h - vh) // 2)
    sy = resized_h / float(fh)
    ks = k_vggt.copy().astype(np.float64)
    ks[:, 1, 2] += top
    ks[:, 0, :] /= scale
    ks[:, 1, :] /= sy
    ks[:, 2, :] = [0.0, 0.0, 1.0]

    c2ws = np.zeros((n, 4, 4), dtype=np.float64)
    for i in range(n):
        m = np.eye(4)
        m[:3, :4] = w2c[i]
        c2ws[i] = np.linalg.inv(m)

    frame_conf = [float(np.median(dconf[i])) for i in range(n)]
    med = float(np.median(frame_conf)) or 1e-8
    kept = [i for i in range(n) if frame_conf[i] >= min_rel_conf * med]
    for i in range(n):
        if i not in kept:
            logger.info("VGGT frame %d dropped (confidence %.2fx median)", i, frame_conf[i] / med)

    pts = world[kept].reshape(-1, 3)
    cols = rgb[kept].reshape(-1, 3)
    conf = wconf[kept].reshape(-1)
    good = np.isfinite(pts).all(axis=1) & (conf > np.percentile(conf, 40))
    pts, cols = pts[good], cols[good]
    if len(pts) > max_points:
        idx = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        pts, cols = pts[idx], cols[idx]
    logger.info("VGGT: kept %d/%d frames, %d confident points", len(kept), n, len(pts))
    return FrameReconstruction(
        c2ws=c2ws[kept].astype(np.float32),
        ks=ks[kept].astype(np.float32),
        points=pts.astype(np.float32),
        colors=np.clip(cols, 0, 1).astype(np.float32),
        kept=kept,
        frame_conf=frame_conf,
    )
