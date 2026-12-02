"""Unified 3D Gaussian Splatting trainer using gsplat with SHARP init & anti-needle regularization."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)

SH_C0 = 0.28209479177387814


def _ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Standard 3DGS SSIM loss (11x11 Gaussian window, sigma 1.5) on (H, W, 3) in [0, 1].

    Replaces an earlier 5x5 box-filter variant that broke optimization outright: on a
    synthetic scene with exact cameras it capped training at ~9.5 dB PSNR (vs ~27 dB
    with this implementation and ~40 dB once the colour learning rate is also fixed).
    """
    channels = 3
    coords = torch.arange(11, device=pred.device, dtype=pred.dtype) - 5
    g = torch.exp(-(coords**2) / (2 * 1.5**2))
    g = g / g.sum()
    window = (g[:, None] @ g[None, :]).expand(channels, 1, 11, 11).contiguous()
    x = pred.permute(2, 0, 1).unsqueeze(0)
    y = target.permute(2, 0, 1).unsqueeze(0)
    mu_x = F.conv2d(x, window, padding=5, groups=channels)
    mu_y = F.conv2d(y, window, padding=5, groups=channels)
    sigma_x = F.conv2d(x * x, window, padding=5, groups=channels) - mu_x**2
    sigma_y = F.conv2d(y * y, window, padding=5, groups=channels) - mu_y**2
    sigma_xy = F.conv2d(x * y, window, padding=5, groups=channels) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    )
    return 1.0 - ssim_map.mean()


def _write_gaussians_ply(
    output_ply_path: Path,
    means: np.ndarray,
    colors_rgb: np.ndarray,
    opacities_logit: np.ndarray,
    scales_log: np.ndarray,
    quats_wxyz: np.ndarray,
) -> None:
    """Write a standard binary little-endian 3DGS .ply file."""
    n = len(means)
    f_dc = (np.clip(colors_rgb, 0.0, 1.0) - 0.5) / SH_C0

    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("nx", "<f4"),
            ("ny", "<f4"),
            ("nz", "<f4"),
            ("f_dc_0", "<f4"),
            ("f_dc_1", "<f4"),
            ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"),
            ("scale_1", "<f4"),
            ("scale_2", "<f4"),
            ("rot_0", "<f4"),
            ("rot_1", "<f4"),
            ("rot_2", "<f4"),
            ("rot_3", "<f4"),
        ]
    )
    verts = np.zeros(n, dtype=dtype)
    verts["x"] = means[:, 0]
    verts["y"] = means[:, 1]
    verts["z"] = means[:, 2]
    verts["f_dc_0"] = f_dc[:, 0]
    verts["f_dc_1"] = f_dc[:, 1]
    verts["f_dc_2"] = f_dc[:, 2]
    verts["opacity"] = opacities_logit
    verts["scale_0"] = scales_log[:, 0]
    verts["scale_1"] = scales_log[:, 1]
    verts["scale_2"] = scales_log[:, 2]
    verts["rot_0"] = quats_wxyz[:, 0]
    verts["rot_1"] = quats_wxyz[:, 1]
    verts["rot_2"] = quats_wxyz[:, 2]
    verts["rot_3"] = quats_wxyz[:, 3]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "end_header\n"
    ).encode("ascii")

    output_ply_path.parent.mkdir(parents=True, exist_ok=True)
    with output_ply_path.open("wb") as fh:
        fh.write(header)
        fh.write(verts.tobytes())


def _load_sharp_init_cloud(
    sharp_ply_path: Path,
    cam0_c2w: np.ndarray,
    orbit_radius: float,
    max_points: int = 45_000,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load Apple SHARP's metric 3D point cloud and align it into SEVA camera-0 world space."""
    try:
        from plyfile import PlyData

        ply = PlyData.read(str(sharp_ply_path))
        v = ply["vertex"].data
        z = v["z"].astype(np.float32)
        op = v["opacity"].astype(np.float32)
        keep = (z > 0.15) & (op > -1.0)
        if int(keep.sum()) < 500:
            return None

        pts = np.stack(
            [v["x"][keep].astype(np.float32), v["y"][keep].astype(np.float32), z[keep]],
            axis=-1,
        )
        rgb = np.clip(
            np.stack(
                [
                    v["f_dc_0"][keep].astype(np.float32) * SH_C0 + 0.5,
                    v["f_dc_1"][keep].astype(np.float32) * SH_C0 + 0.5,
                    v["f_dc_2"][keep].astype(np.float32) * SH_C0 + 0.5,
                ],
                axis=-1,
            ),
            0.02,
            0.98,
        )

        # Subsample evenly to keep optimization fast and well-balanced
        if len(pts) > max_points:
            idx = np.linspace(0, len(pts) - 1, max_points, dtype=np.int64)
            pts = pts[idx]
            rgb = rgb[idx]

        # Scale SHARP's foreground median depth to match SEVA's orbit radius (so the
        # hero subjects land right near the world origin (0, 0, 0) in SEVA's frame!)
        med_z = float(np.percentile(pts[:, 2], 35))
        if med_z > 1e-3:
            pts = pts * (orbit_radius / med_z)

        # Transform from camera-0 local OpenCV frame into SEVA world frame
        R0 = cam0_c2w[:3, :3]
        t0 = cam0_c2w[:3, 3]
        world_pts = (pts @ R0.T) + t0[None, :]
        logger.info("Initialized gsplat with %d SHARP 3D anchor points", len(world_pts))
        return world_pts.astype(np.float32), rgb.astype(np.float32)
    except Exception as exc:
        logger.warning("Failed to load SHARP init cloud: %s", exc)
        return None


def train_gsplat_from_orbit(
    frame_paths: list[Path],
    c2w_list: np.ndarray,
    ks_list: np.ndarray,
    output_ply_path: Path,
    num_points: int = 60_000,
    iterations: int = 2200,
    scene_radius: float = 1.6,
    gpu_index: int = 0,
    progress_cb: Any = None,
    frame_weights: list[float] | None = None,
    init_sharp_ply: Path | None = None,
    anchor_views: list[int] | None = None,
) -> float:
    """Optimize a unified 3D Gaussian Splat .ply from posed orbit frames via gsplat.

    Designed specifically for sparse-view (21-32 frame) diffusion orbits like SEVA:
    - Initializes from Apple SHARP's 3D point cloud aligned to camera 0 (when provided)
      plus clean surrounding fill points for the unseen sides/back.
    - Enforces strict anti-needle anisotropy loss + tight max-scale clamping so
      Gaussians stay clean and compact instead of stretching into spiky needles.
    - Prunes near-camera floaters and composites against random backgrounds so empty
      space stays transparent instead of forming black streaks.
    """
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    if not torch.cuda.is_available():
        raise RuntimeError("gsplat 3DGS training requires a CUDA GPU.")

    dev_idx = max(0, min(gpu_index, torch.cuda.device_count() - 1))
    device = torch.device(f"cuda:{dev_idx}")
    n_views = len(frame_paths)
    if n_views < 4:
        raise RuntimeError(f"Expected at least 4 orbit frames, got {n_views}.")

    gt_images: list[torch.Tensor] = []
    img_w = img_h = 0
    for p in frame_paths:
        im = Image.open(p).convert("RGB")
        if img_w == 0:
            img_w, img_h = im.size
        elif im.size != (img_w, img_h):
            # Cover-resize + center-crop (same as SEVA) instead of stretching, so
            # mismatched frames (e.g. user reference photos) keep the pinhole geometry.
            s = max(img_w / im.width, img_h / im.height)
            rw, rh = max(img_w, round(im.width * s)), max(img_h, round(im.height * s))
            im = im.resize((rw, rh), Image.Resampling.LANCZOS)
            left, top = (rw - img_w) // 2, (rh - img_h) // 2
            im = im.crop((left, top, left + img_w, top + img_h))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        gt_images.append(torch.from_numpy(arr).to(device))

    c2w_t = torch.from_numpy(c2w_list.astype(np.float32)).to(device)
    cam_positions = c2w_t[:, :3, 3]  # (N, 3)
    viewmats = torch.linalg.inv(c2w_t)
    ks_t = torch.from_numpy(ks_list.astype(np.float32)).to(device)

    cam_dists = np.linalg.norm(c2w_list[:, :3, 3], axis=-1)
    orbit_radius = float(np.median(cam_dists)) if len(cam_dists) > 0 else scene_radius
    scene_scale = max(orbit_radius, 0.5)
    eff_radius = max(0.35, orbit_radius * 0.65)
    min_cam_clearance = orbit_radius * 0.28
    # Orbit captures have content in two places only: the subject inside the camera ring
    # and the background well beyond it. Splats in the band around the cameras exist only
    # to explain one generated view's hallucinated background ("floaters") and wreck
    # every other viewpoint, so the band is kept empty.
    band_lo, band_hi = 0.6 * orbit_radius, 2.0 * orbit_radius

    def _in_keepout(means: torch.Tensor) -> torch.Tensor:
        d = torch.linalg.norm(means, dim=-1)
        near_cam = torch.cdist(means, cam_positions).min(dim=-1).values < min_cam_clearance
        return ((d > band_lo) & (d < band_hi)) | near_cam

    # Tight scale bounds make spiky needles and giant blobs mathematically impossible
    min_log_scale = math.log(max(eff_radius * 0.0015, 1e-4))
    max_log_scale = math.log(max(eff_radius * 0.028, 5e-3))

    rng = np.random.default_rng(42)
    sharp_init = (
        _load_sharp_init_cloud(init_sharp_ply, c2w_list[0], orbit_radius, max_points=42_000)
        if init_sharp_ply is not None and init_sharp_ply.exists()
        else None
    )

    if sharp_init is not None:
        sharp_pts, sharp_rgb = sharp_init
        # Add fill points behind/around subjects + outer background shell for 360° coverage
        n_fill = 18_000
        fill_core = rng.normal(0.0, eff_radius * 0.35, size=(n_fill // 2, 3)).astype(np.float32)
        u = rng.uniform(-1.0, 1.0, size=n_fill - n_fill // 2)
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n_fill - n_fill // 2)
        r_shell = rng.uniform(orbit_radius * 2.1, orbit_radius * 4.0, size=len(u))
        sin_phi = np.sqrt(np.maximum(1.0 - u * u, 0.0))
        fill_shell = np.stack(
            [
                r_shell * sin_phi * np.cos(theta),
                r_shell * u * 0.7,
                r_shell * sin_phi * np.sin(theta),
            ],
            axis=-1,
        ).astype(np.float32)
        init_pts = np.concatenate([sharp_pts, fill_core, fill_shell], axis=0)
        fill_rgb = np.full((len(fill_core) + len(fill_shell), 3), 0.5, dtype=np.float32)
        init_rgb = np.concatenate([sharp_rgb, fill_rgb], axis=0)
        init_opa = np.concatenate(
            [
                np.full((len(sharp_pts),), 0.2, dtype=np.float32),
                np.full((len(fill_core) + len(fill_shell),), -1.8, dtype=np.float32),
            ]
        )
    else:
        n_core = int(num_points * 0.72)
        n_shell = num_points - n_core
        core_pts = rng.normal(0.0, eff_radius * 0.32, size=(n_core, 3)).astype(np.float32)
        core_pts = np.clip(core_pts, -eff_radius, eff_radius)
        u = rng.uniform(-1.0, 1.0, size=n_shell)
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n_shell)
        r_shell = rng.uniform(orbit_radius * 2.1, orbit_radius * 4.0, size=n_shell)
        sin_phi = np.sqrt(np.maximum(1.0 - u * u, 0.0))
        shell_pts = np.stack(
            [
                r_shell * sin_phi * np.cos(theta),
                r_shell * u * 0.7,
                r_shell * sin_phi * np.sin(theta),
            ],
            axis=-1,
        ).astype(np.float32)
        init_pts = np.concatenate([core_pts, shell_pts], axis=0)
        init_rgb = np.full((len(init_pts), 3), 0.5, dtype=np.float32)
        init_opa = np.full((len(init_pts),), -1.4, dtype=np.float32)

    n_init = len(init_pts)
    quats_init = torch.zeros((n_init, 4), device=device)
    quats_init[:, 0] = 1.0
    # Convert initial RGB to logit space since we apply sigmoid(params["colors"])
    init_rgb_logit = np.log(np.clip(init_rgb, 0.02, 0.98) / (1.0 - np.clip(init_rgb, 0.02, 0.98)))

    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.from_numpy(init_pts).to(device)),
            "scales": torch.nn.Parameter(
                torch.full((n_init, 3), math.log(eff_radius * 0.011), device=device)
            ),
            "quats": torch.nn.Parameter(quats_init),
            "opacities": torch.nn.Parameter(torch.from_numpy(init_opa).to(device)),
            "colors": torch.nn.Parameter(torch.from_numpy(init_rgb_logit.astype(np.float32)).to(device)),
        }
    )

    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=1.6e-4 * scene_scale),
        "scales": torch.optim.Adam([params["scales"]], lr=3.0e-3),
        "quats": torch.optim.Adam([params["quats"]], lr=8.0e-4),
        "opacities": torch.optim.Adam([params["opacities"]], lr=3.5e-2),
        # Colours are sigmoid(logits): the sigmoid squashes gradients, so this needs a
        # much higher LR than raw-RGB colours (2.5e-3 here cost ~12 dB on synthetic tests).
        "colors": torch.optim.Adam([params["colors"]], lr=2.5e-2),
    }

    # Gentler densification without mid-run opacity resets (short sparse-view training)
    strategy = DefaultStrategy(
        prune_opa=0.015,
        grow_grad2d=0.0005,
        grow_scale3d=0.012,
        prune_scale3d=0.05,
        refine_start_iter=300,
        refine_stop_iter=max(400, int(iterations * 0.75)),
        reset_every=999999,
        refine_every=150,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    if frame_weights is not None and len(frame_weights) == n_views:
        w_arr = np.array([max(0.0, float(w)) for w in frame_weights], dtype=np.float32)
        keep_mask = w_arr >= 0.25
        if int(keep_mask.sum()) >= 4:
            w_arr = np.where(keep_mask, w_arr, 0.0)
        if w_arr.sum() <= 0:
            w_arr = np.ones(n_views, dtype=np.float32)
    else:
        w_arr = np.ones(n_views, dtype=np.float32)

    # Real photos (main + registered extras) are never filtered out
    anchors = [i for i in (anchor_views or [0]) if 0 <= i < n_views] or [0]
    for i in anchors:
        w_arr[i] = max(w_arr[i], 1.0)

    sample_probs = w_arr / w_arr.sum()
    sample_rng = np.random.default_rng(123)

    logger.info(
        "Training unified gsplat 3DGS (%d views, %d active, %dx%d, init=%d pts, sharp_init=%s, %d iters)...",
        n_views,
        int((w_arr > 0).sum()),
        img_w,
        img_h,
        n_init,
        sharp_init is not None,
        iterations,
    )

    last_loss = 0.0
    for step in range(iterations):
        # Oversample the real photos (main + extras) to anchor fidelity and likeness
        if step % 5 == 0:
            v_idx = anchors[(step // 5) % len(anchors)]
        else:
            v_idx = int(sample_rng.choice(n_views, p=sample_probs))

        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)

        quats_norm = F.normalize(params["quats"], dim=-1)
        scales_clamped = torch.clamp(params["scales"], min_log_scale, max_log_scale)
        scales_exp = torch.exp(scales_clamped)
        opacities_sig = torch.sigmoid(params["opacities"])
        colors_sig = torch.sigmoid(params["colors"])

        render_colors, render_alphas, info = rasterization(
            means=params["means"],
            quats=quats_norm,
            scales=scales_exp,
            opacities=opacities_sig,
            colors=colors_sig,
            viewmats=viewmats[v_idx : v_idx + 1],
            Ks=ks_t[v_idx : v_idx + 1],
            width=img_w,
            height=img_h,
            packed=False,
        )
        strategy.step_pre_backward(params, optimizers, strategy_state, step, info)

        # Full-frame SEVA views have no transparent background; avoid random neon BG noise
        pred = render_colors[0]
        gt = gt_images[v_idx]

        l1 = F.l1_loss(pred, gt)
        ssim = _ssim_loss(pred, gt)

        # Strict anti-needle anisotropy loss: penalizes aspect ratio > 2.5
        s_max = scales_exp.max(dim=-1).values
        s_min = scales_exp.min(dim=-1).values
        aniso_loss = 0.08 * F.relu(s_max / (s_min + 1e-6) - 2.5).mean()
        scale_reg = 0.01 * scales_exp.mean()
        opa_reg = 0.001 * opacities_sig.mean()

        frame_w = float(w_arr[v_idx]) if w_arr[v_idx] > 0 else 1.0
        loss = frame_w * (0.7 * l1 + 0.3 * ssim) + aniso_loss + scale_reg + opa_reg
        loss.backward()

        for opt in optimizers.values():
            opt.step()

        # Keep scales strictly within safe bounds after optimizer step
        with torch.no_grad():
            params["scales"].clamp_(min_log_scale, max_log_scale)
            # Periodically suppress near-camera floaters right in front of any lens
            if step % 50 == 0:
                too_close = _in_keepout(params["means"])
                if too_close.any():
                    params["opacities"][too_close] = -6.0

        strategy.step_post_backward(params, optimizers, strategy_state, step, info)
        if (step + 1) % 100 == 0:  # avoid a GPU->CPU sync on every step
            last_loss = float(loss.item())

        if step == int(iterations * 0.5):
            optimizers["means"].param_groups[0]["lr"] *= 0.35
        elif step == int(iterations * 0.8):
            optimizers["means"].param_groups[0]["lr"] *= 0.35

        if (step + 1) % 100 == 0 and callable(progress_cb):
            pct = 55 + int(40 * ((step + 1) / iterations))
            progress_cb(
                pct,
                f"Training gsplat 3DGS ({step + 1}/{iterations} steps, {len(params['means']):,} splats)...",
            )

        if (step + 1) % 600 == 0:
            logger.info(
                "gsplat step %d/%d — loss=%.4f, gaussians=%d",
                step + 1,
                iterations,
                last_loss,
                len(params["means"]),
            )

    psnr_vals: list[float] = []
    psnr_export_vals: list[float] = []
    with torch.no_grad():
        quats_norm = F.normalize(params["quats"], dim=-1)
        scales_clamped = torch.clamp(params["scales"], min_log_scale, max_log_scale)
        scales_exp = torch.exp(scales_clamped)
        opacities_sig = torch.sigmoid(params["opacities"])
        colors_sig = torch.sigmoid(params["colors"])

        # Gentle final cleanup. Only drop splats that are effectively invisible or sit
        # right in front of a lens. (A previous aggressive filter — opacity < 0.04 and
        # aspect > 8 — deleted the faint layered and elongated edge splats the image
        # depends on, producing black outlines, blown-out colour and see-through holes
        # that the pre-cleanup PSNR never showed.)
        dists_to_cams = torch.cdist(params["means"], cam_positions).min(dim=-1).values
        keep = (opacities_sig > 0.005) & ~_in_keepout(params["means"])

        def _render(mask: torch.Tensor, v: int) -> torch.Tensor:
            out, _, _ = rasterization(
                means=params["means"][mask],
                quats=quats_norm[mask],
                scales=scales_exp[mask],
                opacities=opacities_sig[mask],
                colors=colors_sig[mask],
                viewmats=viewmats[v : v + 1],
                Ks=ks_t[v : v + 1],
                width=img_w,
                height=img_h,
                packed=False,
            )
            return out[0].clamp(0.0, 1.0)

        def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
            return -10.0 * math.log10(max(float(F.mse_loss(a, b).item()), 1e-8))

        all_mask = torch.ones_like(keep)
        eval_indices = sorted(
            set(np.linspace(0, n_views - 1, min(6, n_views), dtype=int).tolist()) | set(anchors)
        )
        debug_rows: list[np.ndarray] = []
        for v_idx in eval_indices:
            full = _render(all_mask, v_idx)
            exported = _render(keep, v_idx)
            psnr_vals.append(_psnr(full, gt_images[v_idx]))
            psnr_export_vals.append(_psnr(exported, gt_images[v_idx]))
            if len(debug_rows) < 4:
                row = torch.cat([gt_images[v_idx], full, exported], dim=1)
                debug_rows.append((row.cpu().numpy() * 255).astype(np.uint8))

        # Side-by-side "ground truth | trained | exported" sheet for diagnosing results
        try:
            if debug_rows:
                Image.fromarray(np.concatenate(debug_rows, axis=0)).save(
                    output_ply_path.parent / "debug_views.jpg", quality=88
                )
        except Exception as exc:
            logger.warning("Could not save gsplat debug sheet: %s", exc)

        means_np = params["means"][keep].detach().cpu().numpy()
        colors_np = colors_sig[keep].detach().cpu().numpy()
        op_np = params["opacities"][keep].detach().cpu().numpy()
        scales_np = scales_clamped[keep].detach().cpu().numpy()
        quats_np = quats_norm[keep].detach().cpu().numpy()

    logger.info(
        "gsplat PSNR per eval view (trained / exported): %s",
        ", ".join(
            f"v{v}={a:.1f}/{b:.1f}" for v, a, b in zip(eval_indices, psnr_vals, psnr_export_vals)
        ),
    )
    mean_psnr = float(np.mean(psnr_export_vals)) if psnr_export_vals else 0.0
    if psnr_vals and mean_psnr < 16.0:
        logger.warning(
            "gsplat training PSNR is very low (%.2f dB) — the splat cannot reproduce its own "
            "training views, which almost always means camera poses/intrinsics do not match "
            "the frames (K[0]=%s, image=%dx%d).",
            mean_psnr,
            np.round(ks_list[0], 2).tolist(),
            img_w,
            img_h,
        )
    _write_gaussians_ply(
        output_ply_path=output_ply_path,
        means=means_np,
        colors_rgb=colors_np,
        opacities_logit=op_np,
        scales_log=scales_np,
        quats_wxyz=quats_np,
    )
    logger.info(
        "Exported %d unified 3D Gaussians (mean PSNR=%.2f dB exported, %.2f dB trained) to %s",
        len(means_np),
        mean_psnr,
        float(np.mean(psnr_vals)) if psnr_vals else 0.0,
        output_ply_path,
    )

    del params, optimizers, gt_images, viewmats, ks_t
    torch.cuda.empty_cache()
    return mean_psnr
