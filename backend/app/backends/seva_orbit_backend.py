"""Stable Virtual Camera (SEVA) 360° Orbit + gsplat unified 3DGS backend."""

from __future__ import annotations

import gc
import importlib.util
import json
import logging
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import settings
from ..models import CameraPreset
from .base import JobCancelled, SplatBackend, check_cancelled, run_cancellable
from .gsplat_trainer import train_gsplat_from_orbit
from .orbit_planner import default_intrinsics, plan_orbit_rings
from .pose_estimator import register_views, vggt_available
from .backdrop import append_backdrop
from .subject_matting import (
    SUBJECT_BG,
    SubjectCrop,
    SubjectMatter,
    clean_matte,
    composite_on_bg,
    crop_square,
    matte_coverage,
    save_matte,
    subject_crop_box,
)

logger = logging.getLogger(__name__)

SEVA_REPO_DIR = Path(os.getenv("SEVA_REPO_DIR", "/opt/stable-virtual-camera"))
SEVA_RES = 576  # SEVA demo.py default H = W = 576 (center-crop "cover" transform)
SEVA_T = 21  # SEVA's default context window (frames per forward pass)
OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)


@dataclass
class PreparedInputs:
    paths: list[Path]
    c2ws: np.ndarray
    ks: np.ndarray
    subject_depth: float
    n_extra: int  # extra photos requested (some may be dropped)
    subject_only: bool = False
    main_alpha: np.ndarray | None = None  # full-resolution matte of the main photo
    main_box: SubjectCrop | None = None  # main photo's square crop, in source pixels


def _save_seva_frames(
    out_dir: Path, frame_paths: list[Path], c2ws: np.ndarray, ks: np.ndarray
) -> None:
    """Keep SEVA's posed frames (JPEG + cameras.json) with the scene for diagnosis/retraining."""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        cams = []
        for i, (p, c2w, k) in enumerate(zip(frame_paths, c2ws, ks)):
            name = f"{i:03d}.jpg"
            Image.open(p).convert("RGB").save(out_dir / name, quality=90)
            cams.append({"file": name, "c2w_opencv": c2w.tolist(), "K": k.tolist()})
        (out_dir / "cameras.json").write_text(json.dumps({"frames": cams}), encoding="utf-8")
    except Exception as exc:
        logger.warning("Could not save SEVA frames: %s", exc)


def _square_crop(im: Image.Image, size: int = SEVA_RES) -> Image.Image:
    """Center-crop to a square and resize to SEVA's generation resolution.

    SEVA center-crops to 576x576 anyway; doing it ourselves keeps every image and
    intrinsics matrix in one consistent 576x576 pixel grid.
    """
    im = im.convert("RGB")
    side = min(im.size)
    left = (im.width - side) // 2
    top = (im.height - side) // 2
    return im.crop((left, top, left + side, top + side)).resize(
        (size, size), Image.Resampling.LANCZOS
    )


def _seva_frame_intrinsics(
    frame: dict[str, Any],
    src_wh: tuple[int, int],
    actual_wh: tuple[int, int],
) -> np.ndarray:
    """Return pixel intrinsics for a SEVA transforms.json frame in the actual image grid.

    SEVA's demo.py builds K in the pixel units of the *input* image, then center-crops
    images to its generation size (H x W) and labels frames with that w/h — without
    rescaling the saved K. Detect which grid K lives in (by its principal point) and
    apply the same cover-resize + center-crop SEVA applied to the pixels.
    """
    actual_w, actual_h = float(actual_wh[0]), float(actual_wh[1])
    meta_w = float(frame.get("w") or actual_w)
    meta_h = float(frame.get("h") or actual_h)
    fx = float(frame.get("fl_x", 0.0)) or 0.5 * meta_w / math.tan(math.radians(27.0))
    fy = float(frame.get("fl_y", 0.0)) or fx
    cx = float(frame.get("cx", meta_w * 0.5))
    cy = float(frame.get("cy", meta_h * 0.5))

    ref_w, ref_h = meta_w, meta_h
    src_w, src_h = float(src_wh[0]), float(src_wh[1])
    centered_in_meta = abs(cx - meta_w * 0.5) <= 1.5 and abs(cy - meta_h * 0.5) <= 1.5
    centered_in_src = abs(cx - src_w * 0.5) <= 1.5 and abs(cy - src_h * 0.5) <= 1.5
    if not centered_in_meta and centered_in_src:
        ref_w, ref_h = src_w, src_h

    s = max(actual_w / ref_w, actual_h / ref_h)
    fx *= s
    fy *= s
    cx = cx * s - (ref_w * s - actual_w) * 0.5
    cy = cy * s - (ref_h * s - actual_h) * 0.5
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _as_bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in {"1", "true", "yes", "on"}
    return bool(v)


def _load_matter(gpu_index: int) -> SubjectMatter | None:
    try:
        t0 = time.perf_counter()
        matter = SubjectMatter(gpu_index)
        logger.info("Subject matting model loaded in %.1fs", time.perf_counter() - t0)
        return matter
    except Exception as exc:
        logger.warning("Subject cut-out unavailable (%s); using the full scene", exc)
        return None


def _matte_frames(
    frame_paths: list[Path], gpu_index: int, out_dir: Path, cancel_event: Any
) -> list[np.ndarray] | None:
    """BiRefNet mattes for every orbit frame (saved as PNGs for diagnosis)."""
    matter = _load_matter(gpu_index)
    if matter is None:
        return None
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        masks: list[np.ndarray] = []
        covers: list[float] = []
        for i, p in enumerate(frame_paths):
            check_cancelled(cancel_event)
            m = clean_matte(matter(Image.open(p)))
            masks.append(m)
            covers.append(matte_coverage(m))
            save_matte(m, out_dir / f"{i:03d}.png")
        logger.info(
            "Orbit frame mattes: subject coverage min %.1f%% / median %.1f%% / max %.1f%%",
            100 * min(covers), 100 * float(np.median(covers)), 100 * max(covers),
        )
        return masks
    finally:
        matter.close()


class SevaOrbitBackend(SplatBackend):
    """Outside-in 360° orbit via Stability AI SEVA + unified gsplat 3DGS training."""

    id = "seva_orbit"
    name = "SEVA 360° Orbit"
    description = "Multi-ring orbit around subjects + gsplat. Extra photos improve likeness."
    recommended_vram_gb = 24
    scene_type = "scene"
    default_camera = CameraPreset(
        camera_up=[0.0, -1.0, 0.0],
        initial_position=[0.0, -0.18, -2.0],
        initial_look_at=[0.0, 0.0, 0.0],
    )

    def check_availability(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("seva") is None and not (SEVA_REPO_DIR / "demo.py").exists():
            return (
                False,
                "Stable Virtual Camera (SEVA) is not installed in this image. "
                "Rebuild the splatter image.",
            )
        if importlib.util.find_spec("gsplat") is None:
            return False, "`gsplat` is not installed in this image."
        if not (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")):
            return (
                False,
                "Requires HF_TOKEN (accept terms on Hugging Face).",
            )
        return True, None

    def _prepare_inputs(
        self,
        image_path: Path,
        extra_views: list[Path],
        work_dir: Path,
        gpu_index: int,
        progress_cb: Any,
        matter: Any = None,
    ) -> PreparedInputs:
        """Square-crop all input photos and give each a camera pose.

        With `matter` (subject-only mode) every photo is cut out, composited onto a flat
        background and cropped square around the subject, so SEVA orbits the subject
        itself rather than the centre of the photo. The main photo is always index 0
        with the identity pose.
        """
        staged_dir = work_dir / "staged"
        staged_dir.mkdir(parents=True, exist_ok=True)
        seva_in: list[Path] = []  # what SEVA sees
        reg_in: list[Path] = []  # what VGGT registers (keeps real backgrounds to match on)
        mattes: list[np.ndarray] = []
        main_alpha: np.ndarray | None = None
        main_box: SubjectCrop | None = None
        for i, src_path in enumerate([image_path, *extra_views]):
            try:
                im = Image.open(src_path).convert("RGB")
                if matter is None:
                    out = staged_dir / f"view_{i:02d}.png"
                    _square_crop(im).save(out)
                    seva_in.append(out)
                    reg_in.append(out)
                    continue
                alpha = clean_matte(matter(im))
                cover = matte_coverage(alpha)
                box = subject_crop_box(alpha)
                if box is None or cover < 0.01 or cover > 0.95:
                    if i == 0:
                        logger.warning(
                            "Subject cut-out found no clear subject (coverage %.1f%%); "
                            "using the full scene instead",
                            100 * cover,
                        )
                        return self._prepare_inputs(
                            image_path, extra_views, work_dir, gpu_index, progress_cb, None
                        )
                    logger.warning("Skipping extra photo %s: no clear subject", src_path.name)
                    continue
                if i == 0:
                    main_alpha, main_box = alpha, box
                    logger.info(
                        "Subject cut-out: subject covers %.1f%% of the photo; crop %.0fpx square at (%.0f, %.0f)",
                        100 * cover, box.side, box.x0, box.y0,
                    )
                out = staged_dir / f"view_{i:02d}.png"
                crop_square(composite_on_bg(im, alpha), box, SEVA_RES).save(out)
                reg = staged_dir / f"reg_{i:02d}.png"
                crop_square(im, box, SEVA_RES).save(reg)
                a_img = Image.fromarray((alpha * 255 + 0.5).astype(np.uint8))
                mattes.append(np.asarray(crop_square(a_img, box, SEVA_RES), np.float32) / 255.0)
                seva_in.append(out)
                reg_in.append(reg)
            except JobCancelled:
                raise
            except Exception as exc:
                if i == 0:
                    raise
                logger.warning("Skipping unreadable extra photo %s: %s", src_path, exc)

        prepared = PreparedInputs(
            paths=seva_in[:1],
            c2ws=np.eye(4, dtype=np.float32)[None],
            ks=default_intrinsics(SEVA_RES)[None],
            subject_depth=2.0,
            n_extra=len(seva_in) - 1,
            subject_only=matter is not None,
            main_alpha=main_alpha,
            main_box=main_box,
        )
        if len(seva_in) == 1:
            return prepared
        if not vggt_available():
            logger.warning(
                "%d extra photo(s) supplied but VGGT is not installed; using the main photo only.",
                len(seva_in) - 1,
            )
            return prepared

        if callable(progress_cb):
            progress_cb(8, f"Estimating camera poses for {len(seva_in)} photos (VGGT)...")
        reg = register_views(reg_in, SEVA_RES, gpu_index=gpu_index)
        kept = reg.kept
        logger.info(
            "Using %d/%d extra photo(s) as SEVA input views (subject depth %.3f)",
            len(kept) - 1,
            len(seva_in) - 1,
            reg.subject_depth,
        )
        prepared.paths = [seva_in[i] for i in kept]
        prepared.c2ws = reg.c2ws[kept]
        prepared.ks = reg.ks[kept]
        prepared.subject_depth = reg.subject_depth
        return prepared

    def _run_seva(
        self,
        input_paths: list[Path],
        input_c2ws: np.ndarray,
        input_ks: np.ndarray,
        target_c2ws: np.ndarray,
        target_k: np.ndarray,
        work_dir: Path,
        seed: int,
        orbit_video_out: Path,
        gpu_index: int = 0,
        num_steps: int = 30,
        cancel_event: Any = None,
    ) -> tuple[list[Path], np.ndarray, np.ndarray]:
        """Run SEVA `img2trajvid`: P posed input photos -> our planned target trajectory.

        All images are 576x576 squares and every K is in that pixel grid, so SEVA's
        crop transform is the identity and intrinsics need no reconciliation.
        """
        env = os.environ.copy()
        env.setdefault("HF_HOME", str(settings.CACHE_DIR / "huggingface"))
        env.setdefault("TORCH_HOME", str(settings.CACHE_DIR / "torch"))
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        # ReconfusionParser scene folder: images/, transforms.json (OpenGL), split file
        data_dir = work_dir / "seva_in"
        scene_dir = data_dir / "scene"
        (scene_dir / "images").mkdir(parents=True, exist_ok=True)
        frames: list[dict[str, Any]] = []
        n_in = len(input_paths)
        all_c2ws = np.concatenate([input_c2ws, target_c2ws], axis=0)
        all_ks = np.concatenate([input_ks, np.repeat(target_k[None], len(target_c2ws), 0)], 0)
        for i, (c2w, k) in enumerate(zip(all_c2ws, all_ks)):
            rel: str | None = None
            if i < n_in:
                rel = f"images/input_{i:02d}.png"
                shutil.copy2(input_paths[i], scene_dir / rel)
            frames.append(
                {
                    "fl_x": float(k[0, 0]),
                    "fl_y": float(k[1, 1]),
                    "cx": float(k[0, 2]),
                    "cy": float(k[1, 2]),
                    "w": SEVA_RES,
                    "h": SEVA_RES,
                    "file_path": rel,
                    "transform_matrix": (c2w @ OPENCV_TO_OPENGL).tolist(),
                }
            )
        (scene_dir / "transforms.json").write_text(json.dumps({"frames": frames}), encoding="utf-8")
        (scene_dir / f"train_test_split_{n_in}.json").write_text(
            json.dumps(
                {
                    "train_ids": list(range(n_in)),
                    "test_ids": list(range(n_in, len(all_c2ws))),
                }
            ),
            encoding="utf-8",
        )

        task_name = "img2trajvid"
        save_subdir = work_dir.name
        # SEVA's context window is T=21 frames. When all inputs + targets fit in one window,
        # a single pass generates every view jointly. The two-pass trajectory-prior mode
        # would turn ALL targets into first-pass "anchors" and then regenerate the same
        # views again in a second pass: 3x the work for no new views (verified by counting
        # SEVA's own chunk schedule: 63 vs 21 frame-batches for a 20-view orbit).
        single_pass = n_in + len(target_c2ws) <= SEVA_T
        seva_out_root = SEVA_REPO_DIR / "work_dirs" / "demo" / task_name / save_subdir
        # SEVA's recommended sparse-view settings (docs/CLI_USAGE.md): two-pass with
        # trajectory prior + interp-gt chunking. A higher first-pass cfg helps the
        # single-photo case where most of the orbit is unseen.
        cmd = [
            "python",
            str(SEVA_REPO_DIR / "demo.py"),
            "--data_path",
            str(data_dir),
            "--data_items",
            "scene",
            "--task",
            task_name,
            "--num_inputs",
            str(n_in),
            "--cfg",
            "4.0,2.0" if n_in == 1 else "3.0,2.0",
            "--guider",
            "1,2",
            "--use_traj_prior",
            "False" if single_pass else "True",
            "--chunk_strategy",
            "nearest-gt" if single_pass else "interp-gt",
            "--num_steps",
            str(num_steps),
            "--video_save_fps",
            "10",
            "--seed",
            str(seed),
            "--save_subdir",
            save_subdir,
        ]

        logger.info(
            "Running SEVA img2trajvid: %d input view(s) -> %d target views (%s, %d steps)",
            n_in,
            len(target_c2ws),
            "single pass" if single_pass else "two-pass trajectory prior",
            num_steps,
        )
        markers: dict[str, float | None] = {"forward(s)": None}
        t_start = time.perf_counter()
        try:
            proc = run_cancellable(
                cmd, cancel_event, markers=markers, cwd=str(SEVA_REPO_DIR), env=env
            )
            total = time.perf_counter() - t_start
            if markers["forward(s)"] is not None:
                logger.info(
                    "SEVA time split: model load + setup %.1fs, sampling + decode %.1fs",
                    markers["forward(s)"],
                    total - markers["forward(s)"],
                )
        finally:
            # SEVA writes into its repo dir; never leave a cancelled/failed run behind
            if seva_out_root.exists() and not (work_dir / "seva_out").exists():
                shutil.move(str(seva_out_root), str(work_dir / "seva_out"))
        # Move SEVA's outputs into our temp dir so they are cleaned up with it
        out_dir = work_dir / "seva_out"
        if seva_out_root.exists():
            shutil.move(str(seva_out_root), str(out_dir))
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-1800:]
            raise RuntimeError(f"SEVA generation failed (exit {proc.returncode}): {tail}")
        if not out_dir.exists():
            raise RuntimeError(f"SEVA finished but produced no output in {seva_out_root}.")

        all_mp4s = sorted(out_dir.rglob("*.mp4"))
        mp4s = [p for p in all_mp4s if p.name == "samples-rgb.mp4" and "first-pass" not in p.parts]
        mp4s = mp4s or [p for p in all_mp4s if "samples-rgb" in p.name] or all_mp4s
        if mp4s:
            shutil.copy2(mp4s[0], orbit_video_out)

        # SEVA writes transforms.json (OpenGL c2w) mapping every saved image (inputs +
        # generated targets) to its camera; convert back to OpenCV for gsplat.
        frame_paths: list[Path] = []
        c2w_rows: list[np.ndarray] = []
        k_rows: list[np.ndarray] = []
        tf_files = sorted(out_dir.rglob("transforms.json"))
        if tf_files:
            tf_path = tf_files[0]
            meta = json.loads(tf_path.read_text(encoding="utf-8"))
            for f in meta.get("frames", []):
                rel = f.get("file_path")
                mat = f.get("transform_matrix")
                if not rel or mat is None:
                    continue
                img_file = (tf_path.parent / rel).resolve()
                if not img_file.exists():
                    continue
                c2w = np.array(mat, dtype=np.float32)
                if c2w.shape == (3, 4):
                    c2w = np.vstack([c2w, np.array([[0, 0, 0, 1]], dtype=np.float32)])
                with Image.open(img_file) as im_check:
                    actual_wh = im_check.size
                frame_paths.append(img_file)
                c2w_rows.append(c2w @ OPENCV_TO_OPENGL)  # diag(1,-1,-1,1) is its own inverse
                k_rows.append(_seva_frame_intrinsics(f, (SEVA_RES, SEVA_RES), actual_wh))

        if len(frame_paths) < len(all_c2ws):
            # Fall back to our own planned poses: input/ then samples-rgb/ in order
            inputs = sorted((p for p in out_dir.rglob("*.png") if p.parent.name == "input"))
            samples = sorted(
                p
                for p in out_dir.rglob("*.png")
                if p.parent.name == "samples-rgb" and "first-pass" not in p.parts
            )
            if len(inputs) != n_in or len(samples) != len(target_c2ws):
                raise RuntimeError(
                    f"SEVA output mismatch: {len(inputs)} inputs / {len(samples)} targets, "
                    f"expected {n_in} / {len(target_c2ws)}."
                )
            frame_paths = [*inputs, *samples]
            c2w_rows = list(all_c2ws)
            k_rows = list(all_ks)
            logger.info("Using planned poses for %d SEVA frames", len(frame_paths))
        else:
            logger.info("Loaded %d posed frames from SEVA transforms.json", len(frame_paths))

        c2ws = np.stack(c2w_rows, axis=0).astype(np.float32)
        ks = np.stack(k_rows, axis=0).astype(np.float32)

        # Center the world on the point all cameras look at so the viewer orbits it
        origins = c2ws[:, :3, 3]
        viewdirs = c2ws[:, :3, 2]
        viewdirs = viewdirs / (np.linalg.norm(viewdirs, axis=-1, keepdims=True) + 1e-8)
        eye = np.eye(3, dtype=np.float32)[None, :, :]
        proj = eye - viewdirs[:, :, None] * viewdirs[:, None, :]
        try:
            lookat_center = np.linalg.lstsq(
                proj.sum(axis=0), (proj @ origins[:, :, None]).sum(axis=0)[:, 0], rcond=None
            )[0].astype(np.float32)
        except Exception:
            lookat_center = origins.mean(axis=0).astype(np.float32)
        c2ws[:, :3, 3] -= lookat_center[None, :]

        return frame_paths, c2ws, ks

    def generate(
        self,
        image_path: Path,
        output_ply_path: Path,
        params: dict[str, Any] | None = None,
    ) -> None:
        available, reason = self.check_availability()
        if not available:
            raise RuntimeError(reason or "SEVA 360° Orbit backend is unavailable.")

        params = params or {}
        progress_cb = params.get("_progress_cb")
        cancel_event = params.get("_cancel_event")
        seed = int(params.get("seed", 23))
        frames_per_ring = max(8, min(40, int(params.get("num_frames", 16))))
        num_rings = max(1, min(3, int(params.get("orbit_rings", 2))))
        iterations = max(600, min(8000, int(params.get("iterations", 3000))))
        gpu_index = int(params.get("gpu_index", 0))
        seva_steps = max(10, min(50, int(params.get("seva_steps", 30))))
        extra_views = [Path(p) for p in (params.get("extra_views") or []) if Path(p).exists()]
        subject_only = _as_bool(params.get("subject_only", True))
        want_backdrop = _as_bool(params.get("backdrop", False))
        scene_dir = output_ply_path.parent

        orbit_video_out = output_ply_path.parent / "orbit.mp4"

        timings: dict[str, float] = {}
        stage_t = time.perf_counter()

        def _mark(stage: str) -> None:
            nonlocal stage_t
            now = time.perf_counter()
            timings[stage] = round(now - stage_t, 1)
            stage_t = now
            logger.info("SEVA pipeline stage '%s' took %.1fs", stage, timings[stage])

        with tempfile.TemporaryDirectory(prefix="splatter_seva_") as tmp_dir:
            work_dir = Path(tmp_dir)
            matter = None
            if subject_only:
                if callable(progress_cb):
                    progress_cb(6, "Cutting out the subject (BiRefNet)...")
                matter = _load_matter(gpu_index)
            try:
                prep = self._prepare_inputs(
                    image_path, extra_views, work_dir, gpu_index, progress_cb, matter
                )
            finally:
                if matter is not None:
                    matter.close()  # free VRAM for SEVA; reloaded for the output frames
            input_paths, input_c2ws, input_ks = prep.paths, prep.c2ws, prep.ks
            subject_depth, n_extra = prep.subject_depth, prep.n_extra
            check_cancelled(cancel_event)
            n_inputs = len(input_paths)
            target_c2ws = plan_orbit_rings(subject_depth, frames_per_ring, num_rings)
            _mark(
                "prepare_inputs"
                + ("+matting" if matter is not None else "")
                + ("+vggt" if n_inputs > 1 or n_extra else "")
            )

            if callable(progress_cb):
                progress_cb(
                    15,
                    f"Generating {len(target_c2ws)} orbit views ({num_rings} ring"
                    f"{'s' if num_rings > 1 else ''}, {n_inputs} input photo"
                    f"{'s' if n_inputs > 1 else ''}) with SEVA...",
                )
            frame_paths, c2ws, ks = self._run_seva(
                input_paths=input_paths,
                input_c2ws=input_c2ws,
                input_ks=input_ks,
                target_c2ws=target_c2ws,
                target_k=input_ks[0],
                work_dir=work_dir,
                seed=seed,
                orbit_video_out=orbit_video_out,
                gpu_index=gpu_index,
                num_steps=seva_steps,
                cancel_event=cancel_event,
            )
            _mark(f"seva_generate({len(target_c2ws)} views, {seva_steps} steps)")
            _save_seva_frames(output_ply_path.parent / "seva_frames", frame_paths, c2ws, ks)
            vlm_meta = params.get("_vlm_meta")
            if isinstance(vlm_meta, dict):
                vlm_meta["seva_input_views"] = n_inputs
                vlm_meta["seva_extra_photos_dropped"] = n_extra - (n_inputs - 1)
                vlm_meta["seva_orbit_rings"] = num_rings
                vlm_meta["subject_only"] = prep.subject_only

            # Subject mattes for every frame (inputs + generated) to supervise alpha
            alpha_masks: list[np.ndarray] | None = None
            if prep.subject_only:
                if callable(progress_cb):
                    progress_cb(48, f"Cutting out the subject in {len(frame_paths)} orbit views...")
                alpha_masks = _matte_frames(frame_paths, gpu_index, scene_dir / "masks", cancel_event)
                _mark("matting_orbit_frames")

            # Optional VLM multi-view consistency critic before gsplat training
            frame_weights: list[float] | None = None
            vlm_client = params.get("_vlm_client")
            vlm_model = str(params.get("vlm_model") or "").strip() or None
            if (
                params.get("use_vlm")
                and params.get("vlm_critique", True)
                and vlm_client is not None
                and getattr(vlm_client, "configured", False)
            ):
                if callable(progress_cb):
                    progress_cb(50, "VLM critiquing orbit frames for 3D consistency...")
                try:
                    orig_im = Image.open(image_path).convert("RGB")
                    scores = vlm_client.critique_orbit_frames(
                        original_image=orig_im,
                        frame_paths=frame_paths,
                        model_override=vlm_model,
                    )
                    if scores:
                        frame_weights = [
                            1.0 if i < n_inputs else scores.get(i, 0.85)
                            for i in range(len(frame_paths))
                        ]
                        dropped = sum(1 for w in frame_weights if w < 0.25)
                        logger.info(
                            "VLM frame critic scored %d frames (dropped %d low-quality frames)",
                            len(frame_weights),
                            dropped,
                        )
                        vlm_meta = params.get("_vlm_meta")
                        if isinstance(vlm_meta, dict):
                            vlm_meta["critic_scores"] = [round(w, 2) for w in frame_weights]
                            vlm_meta["critic_dropped_frames"] = dropped
                except Exception as exc:
                    logger.warning("VLM orbit frame critique skipped: %s", exc)

            gc.collect()
            # Generate a 1-second Apple SHARP front-view point cloud to geometrically
            # initialize gsplat so subjects start at accurate 3D depth on step 0!
            sharp_init_ply: Path | None = None
            if shutil.which("sharp") is not None:
                try:
                    if callable(progress_cb):
                        progress_cb(52, "Running Apple SHARP for 3D geometric initialization...")
                    sharp_in = work_dir / "sharp_init_in"
                    sharp_out = work_dir / "sharp_init_out"
                    sharp_in.mkdir(parents=True, exist_ok=True)
                    sharp_out.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(frame_paths[0], sharp_in / "frame0.png")
                    s_env = os.environ.copy()
                    s_env.setdefault("TORCH_HOME", str(settings.CACHE_DIR / "torch"))
                    s_env.setdefault("HF_HOME", str(settings.CACHE_DIR / "huggingface"))
                    s_env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
                    s_cmd = ["sharp", "predict", "-i", str(sharp_in), "-o", str(sharp_out)]
                    if settings.SHARP_CHECKPOINT:
                        s_cmd.extend(["-c", settings.SHARP_CHECKPOINT])
                    s_proc = run_cancellable(s_cmd, cancel_event, env=s_env)
                    if s_proc.returncode == 0:
                        plys = sorted(sharp_out.rglob("*.ply"))
                        if plys:
                            sharp_init_ply = plys[0]
                except Exception as exc:
                    logger.warning("SHARP geometric init skipped: %s", exc)

            _mark("vlm_critic+sharp_init")
            if callable(progress_cb):
                progress_cb(55, "Starting unified gsplat 3DGS training...")
            psnr = train_gsplat_from_orbit(
                frame_paths=frame_paths,
                c2w_list=c2ws,
                ks_list=ks,
                output_ply_path=output_ply_path,
                num_points=60_000,
                iterations=iterations,
                scene_radius=1.6,
                gpu_index=gpu_index,
                progress_cb=progress_cb,
                frame_weights=frame_weights,
                init_sharp_ply=sharp_init_ply,
                anchor_views=list(range(n_inputs)),
                alpha_masks=alpha_masks,
                bg_rgb=SUBJECT_BG,
            )
            _mark(f"gsplat_train({iterations} iters)")

            backdrop_added = 0
            if prep.subject_only and want_backdrop and prep.main_alpha is not None:
                if callable(progress_cb):
                    progress_cb(96, "Adding the photo's background as a backdrop...")
                try:
                    backdrop_added = append_backdrop(
                        output_ply_path,
                        Image.open(image_path).convert("RGB"),
                        prep.main_alpha,
                        prep.main_box,
                        c2ws[0],
                        ks[0],
                    )
                except Exception as exc:
                    logger.warning("Backdrop skipped: %s", exc)
            logger.info("SEVA pipeline timings (s): %s", timings)

            # Export exact viewer camera pose matching SEVA frame 0 so the 3D viewer
            # opens upright on the exact front view and orbits cleanly around (0, 0, 0).
            camera_override = params.get("_camera_override")
            if isinstance(camera_override, dict) and len(c2ws) > 0:
                cam_up = -c2ws[:, :3, 1].mean(axis=0)
                cam_up = cam_up / (np.linalg.norm(cam_up) + 1e-8)
                cam_pos = c2ws[0, :3, 3]
                camera_override["camera_up"] = [round(float(v), 4) for v in cam_up]
                camera_override["initial_position"] = [round(float(v), 4) for v in cam_pos]
                camera_override["initial_look_at"] = [0.0, 0.0, 0.0]
                # Full scenes: stop zoom-out before the viewer leaves the camera ring
                # and sees the unconstrained outside of the reconstruction.
                orbit_r = float(np.median(np.linalg.norm(c2ws[:, :3, 3], axis=-1)))
                # A subject-only splat has nothing to fly through: allow a wider zoom-out
                free_zoom = prep.subject_only and not backdrop_added
                camera_override["max_distance"] = round((2.6 if free_zoom else 1.7) * orbit_r, 4)

            vlm_meta = params.get("_vlm_meta")
            if isinstance(vlm_meta, dict):
                vlm_meta["gsplat_psnr_db"] = round(psnr, 2)
                vlm_meta["stage_timings_s"] = timings
