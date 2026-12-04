"""Camera poses + sparse points for orbit-video frames with COLMAP's global mapper (GLOMAP).

Classic structure from motion: SIFT features, sequential matching (videos are ordered,
so each frame is matched with its neighbours, plus the first and last frames with each
other to close a 360° loop), then global rotation averaging + positioning + bundle
adjustment. It is sub-pixel accurate at the full frame resolution, which a feed-forward
model (VGGT, which sees 518 px frames) is not; that difference is what lets a 3DGS stay
sharp when it is viewed away from the first frame.
"""

from __future__ import annotations

import importlib.util
import logging
import shutil
import threading
from pathlib import Path

import numpy as np

from .pose_estimator import FrameReconstruction

logger = logging.getLogger(__name__)


def colmap_available() -> bool:
    if importlib.util.find_spec("pycolmap") is None:
        return False
    import pycolmap  # type: ignore

    return hasattr(pycolmap, "global_mapping")


def _matrix(rigid) -> np.ndarray:
    m = np.eye(4)
    m[:3, :4] = np.asarray(rigid.matrix(), dtype=np.float64)
    return m


def reconstruct_frames_colmap(
    image_paths: list[Path],
    frame_wh: tuple[int, int],
    work_dir: Path,
    cancel: threading.Event | None = None,
    export_dir: Path | None = None,
    max_points: int = 200_000,
    loop_frames: int = 10,
) -> FrameReconstruction | None:
    """Poses for `image_paths` (one folder, all `frame_wh`); None if it can't place most frames.

    World frame = the first registered frame's camera, like VGGT's, so callers treat
    both the same way. `export_dir` receives the untouched COLMAP model (cameras.bin,
    images.bin, points3D.bin).
    """
    import pycolmap  # type: ignore

    img_dir = image_paths[0].parent
    names = [p.name for p in image_paths]
    n = len(names)
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True)
    db = work_dir / "database.db"

    def cancelled() -> bool:
        return cancel is not None and cancel.is_set()

    # One pinhole camera for the whole clip (video frames share the lens; generated video
    # has no lens distortion, and the trainer needs plain pinhole intrinsics)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_PINHOLE"
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = max(frame_wh)
    extraction.sift.max_num_features = 8192
    pycolmap.extract_features(
        db, img_dir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader, extraction_options=extraction,
    )
    if cancelled():
        return None

    seq = pycolmap.SequentialPairingOptions()
    seq.overlap = 12
    seq.quadratic_overlap = True
    pycolmap.match_sequential(db, pairing_options=seq)
    if cancelled():
        return None

    # Loop closure: the end of an orbit comes back round to its start. Pairs that don't
    # overlap (a half orbit) simply fail verification.
    k = min(loop_frames, n // 4)
    if k >= 2:
        pairs = work_dir / "loop_pairs.txt"
        pairs.write_text(
            "".join(f"{names[i]} {names[j]}\n" for i in range(n - k, n) for j in range(k) if i - j > seq.overlap),
            encoding="utf-8",
        )
        imported = pycolmap.ImportedPairingOptions()
        imported.match_list_path = pairs
        pycolmap.match_image_pairs(db, pairing_options=imported)
    if cancelled():
        return None

    opts = pycolmap.GlobalPipelineOptions()
    opts.image_names = names
    recs = pycolmap.global_mapping(db, img_dir, work_dir / "sparse", opts)
    if not recs:
        logger.warning("COLMAP global mapper could not reconstruct the frames")
        return None
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    if export_dir is not None:
        # The raw COLMAP model, for training the frames in another 3DGS tool (LichtFeld...)
        shutil.rmtree(export_dir, ignore_errors=True)
        export_dir.mkdir(parents=True)
        rec.write(export_dir)
    by_name = {img.name: img for img in rec.images.values() if img.has_pose}
    kept = [i for i, name in enumerate(names) if name in by_name]
    logger.info("COLMAP (global mapper): placed %d/%d frames, %d points", len(kept), n, len(rec.points3D))
    if len(kept) < max(8, int(0.6 * n)):
        return None

    w2cs = []
    ks = []
    for i in kept:
        img = by_name[names[i]]
        rigid = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        w2cs.append(_matrix(rigid))
        cam = rec.cameras[img.camera_id]
        sx = frame_wh[0] / float(cam.width)
        sy = frame_wh[1] / float(cam.height)
        kk = np.asarray(cam.calibration_matrix(), dtype=np.float64).copy()
        kk[0] *= sx
        kk[1] *= sy
        kk[2] = [0.0, 0.0, 1.0]
        ks.append(kk)
    w2cs = np.stack(w2cs)
    # Re-express everything in the first kept frame's camera, scaled so the cameras sit at
    # about the distances VGGT would give (median camera-to-centroid distance ~ 1)
    ref = w2cs[0]
    c2ws = np.stack([ref @ np.linalg.inv(m) for m in w2cs])

    pts, cols = [], []
    for p in rec.points3D.values():
        if p.track.length() >= 3 and p.error < 2.0:
            pts.append(p.xyz)
            cols.append(p.color)
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    cols = np.asarray(cols, dtype=np.float64).reshape(-1, 3) / 255.0
    if len(pts):
        pts = pts @ ref[:3, :3].T + ref[:3, 3]
    scale = float(np.median(np.linalg.norm(c2ws[:, :3, 3] - c2ws[:, :3, 3].mean(axis=0), axis=-1))) or 1.0
    c2ws[:, :3, 3] /= scale
    pts /= scale
    if len(pts) > max_points:
        sel = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        pts, cols = pts[sel], cols[sel]

    return FrameReconstruction(
        c2ws=c2ws.astype(np.float32),
        ks=np.stack(ks).astype(np.float32),
        points=pts.astype(np.float32),
        colors=np.clip(cols, 0, 1).astype(np.float32),
        kept=kept,
        frame_conf=[1.0 if i in kept else 0.0 for i in range(n)],
    )
