"""Unified 3D Gaussian Splatting trainer using gsplat + DefaultStrategy densification."""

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
    """Fast 3-channel SSIM loss on (H, W, 3) float tensors in [0, 1]."""
    x = pred.permute(2, 0, 1).unsqueeze(0)
    y = target.permute(2, 0, 1).unsqueeze(0)
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = F.avg_pool2d(x, 5, stride=1, padding=2)
    mu_y = F.avg_pool2d(y, 5, stride=1, padding=2)
    sigma_x = F.avg_pool2d(x * x, 5, stride=1, padding=2) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, 5, stride=1, padding=2) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 5, stride=1, padding=2) - mu_x * mu_y
    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return (1.0 - ssim_map).mean()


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


def train_gsplat_from_orbit(
    frame_paths: list[Path],
    c2w_list: np.ndarray,
    ks_list: np.ndarray,
    output_ply_path: Path,
    num_points: int = 50_000,
    iterations: int = 2400,
    scene_radius: float = 1.6,
    gpu_index: int = 0,
    progress_cb: Any = None,
    frame_weights: list[float] | None = None,
) -> float:
    """Optimize a unified 3D Gaussian Splat .ply from posed orbit frames via gsplat.

    Uses gsplat's DefaultStrategy (adaptive clone/split/prune/opacity-reset) so
    Gaussians converge crisply onto the subject & scene geometry.

    Args:
        frame_paths: List of N RGB image files.
        c2w_list: (N, 4, 4) camera-to-world matrices in OpenCV convention (X right, Y down, Z forward).
        ks_list: (N, 3, 3) camera intrinsic matrices matching each frame's pixel dimensions.
        output_ply_path: Destination .ply path.
        num_points: Initial Gaussian count distributed inside the scene volume.
        iterations: Number of Adam optimization steps.
        scene_radius: Fallback radius if camera distances are degenerate.
        gpu_index: CUDA GPU index to run training on.
        progress_cb: Optional progress callback (pct: int, stage: str).
        frame_weights: Optional per-frame consistency scores (0..1) from VLM critic.

    Returns:
        Final average PSNR (dB) over training views.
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

    # Load ground-truth frames and ensure intrinsics match exact pixel dimensions
    gt_images: list[torch.Tensor] = []
    img_w = img_h = 0
    for p in frame_paths:
        im = Image.open(p).convert("RGB")
        if img_w == 0:
            img_w, img_h = im.size
        elif im.size != (img_w, img_h):
            im = im.resize((img_w, img_h), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        gt_images.append(torch.from_numpy(arr).to(device))

    # Precompute world-to-camera (viewmats) and intrinsics on GPU
    c2w_t = torch.from_numpy(c2w_list.astype(np.float32)).to(device)
    viewmats = torch.linalg.inv(c2w_t)
    ks_t = torch.from_numpy(ks_list.astype(np.float32)).to(device)

    # Derive actual scene radius from camera ring distance to origin
    cam_dists = np.linalg.norm(c2w_list[:, :3, 3], axis=-1)
    orbit_radius = float(np.median(cam_dists)) if len(cam_dists) > 0 else scene_radius
    scene_scale = max(orbit_radius, 0.5)
    eff_radius = max(0.35, orbit_radius * 0.65)

    # Initialize Gaussians: dense core around subject + outer background shell
    n_core = int(num_points * 0.72)
    n_shell = num_points - n_core

    rng = np.random.default_rng(42)
    # Core volume (Gaussian ball around origin where the subjects sit)
    core_pts = rng.normal(0.0, eff_radius * 0.32, size=(n_core, 3)).astype(np.float32)
    core_pts = np.clip(core_pts, -eff_radius, eff_radius)

    # Outer spherical shell for surrounding scenery/trees/background
    u = rng.uniform(-1.0, 1.0, size=n_shell)
    theta = rng.uniform(0.0, 2.0 * math.pi, size=n_shell)
    r_shell = rng.uniform(orbit_radius * 1.15, orbit_radius * 2.5, size=n_shell)
    sin_phi = np.sqrt(np.maximum(1.0 - u * u, 0.0))
    shell_pts = np.stack(
        [
            r_shell * sin_phi * np.cos(theta),
            r_shell * u * 0.75,
            r_shell * sin_phi * np.sin(theta),
        ],
        axis=-1,
    ).astype(np.float32)

    init_pts = np.concatenate([core_pts, shell_pts], axis=0)
    quats_init = torch.zeros((num_points, 4), device=device)
    quats_init[:, 0] = 1.0

    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.from_numpy(init_pts).to(device)),
            "scales": torch.nn.Parameter(
                torch.full((num_points, 3), math.log(eff_radius * 0.015), device=device)
            ),
            "quats": torch.nn.Parameter(quats_init),
            "opacities": torch.nn.Parameter(
                torch.full((num_points,), -1.4, device=device)
            ),
            "colors": torch.nn.Parameter(torch.zeros((num_points, 3), device=device)),
        }
    )

    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=1.6e-4 * scene_scale),
        "scales": torch.optim.Adam([params["scales"]], lr=5.0e-3),
        "quats": torch.optim.Adam([params["quats"]], lr=1.0e-3),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5.0e-2),
        "colors": torch.optim.Adam([params["colors"]], lr=1.5e-2),
    }

    strategy = DefaultStrategy(
        prune_opa=0.01,
        grow_grad2d=0.00025,
        grow_scale3d=0.015,
        prune_scale3d=0.12,
        refine_start_iter=250,
        refine_stop_iter=max(300, int(iterations * 0.8)),
        reset_every=900,
        refine_every=100,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    # Build per-frame quality weights (e.g. from VLM orbit frame critic)
    if frame_weights is not None and len(frame_weights) == n_views:
        w_arr = np.array([max(0.0, float(w)) for w in frame_weights], dtype=np.float32)
        keep_mask = w_arr >= 0.25
        if int(keep_mask.sum()) >= 4:
            w_arr = np.where(keep_mask, w_arr, 0.0)
        if w_arr.sum() <= 0:
            w_arr = np.ones(n_views, dtype=np.float32)
    else:
        w_arr = np.ones(n_views, dtype=np.float32)

    sample_probs = w_arr / w_arr.sum()
    sample_rng = np.random.default_rng(123)

    logger.info(
        "Training unified gsplat 3DGS (%d views, %d active, %dx%d, orbit_r=%.2f, %d iters)...",
        n_views,
        int((w_arr > 0).sum()),
        img_w,
        img_h,
        orbit_radius,
        iterations,
    )

    last_loss = 0.0
    for step in range(iterations):
        # Slightly oversample view 0 (the real original input photo) to anchor fidelity
        if step % 6 == 0:
            v_idx = 0
        else:
            v_idx = int(sample_rng.choice(n_views, p=sample_probs))

        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)

        quats_norm = F.normalize(params["quats"], dim=-1)
        scales_exp = torch.exp(torch.clamp(params["scales"], -8.0, 1.0))
        opacities_sig = torch.sigmoid(params["opacities"])
        colors_sig = torch.sigmoid(params["colors"])

        renders, _, info = rasterization(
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

        pred = renders[0]
        gt = gt_images[v_idx]

        l1 = F.l1_loss(pred, gt)
        ssim = _ssim_loss(pred, gt)
        scale_reg = 0.004 * scales_exp.mean()
        frame_w = float(w_arr[v_idx]) if w_arr[v_idx] > 0 else 1.0
        loss = frame_w * (0.8 * l1 + 0.2 * ssim) + scale_reg
        loss.backward()

        for opt in optimizers.values():
            opt.step()

        strategy.step_post_backward(params, optimizers, strategy_state, step, info)
        last_loss = float(loss.item())

        # Smooth LR decay on means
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

    # Measure final mean PSNR across a sample of views
    psnr_vals: list[float] = []
    with torch.no_grad():
        quats_norm = F.normalize(params["quats"], dim=-1)
        scales_exp = torch.exp(torch.clamp(params["scales"], -8.0, 1.0))
        opacities_sig = torch.sigmoid(params["opacities"])
        colors_sig = torch.sigmoid(params["colors"])

        eval_indices = np.linspace(0, n_views - 1, min(6, n_views), dtype=int)
        for v_idx in eval_indices:
            renders, _, _ = rasterization(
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
            mse = float(F.mse_loss(renders[0], gt_images[v_idx]).item())
            psnr_vals.append(-10.0 * math.log10(max(mse, 1e-8)))

        # Prune near-transparent floaters before exporting
        keep = opacities_sig > 0.02
        if int(keep.sum().item()) < 1000:
            keep = torch.ones_like(opacities_sig, dtype=torch.bool)

        means_np = params["means"][keep].detach().cpu().numpy()
        colors_np = colors_sig[keep].detach().cpu().numpy()
        op_np = params["opacities"][keep].detach().cpu().numpy()
        scales_np = torch.clamp(params["scales"][keep], -8.0, 1.0).detach().cpu().numpy()
        quats_np = quats_norm[keep].detach().cpu().numpy()

    mean_psnr = float(np.mean(psnr_vals)) if psnr_vals else 0.0
    _write_gaussians_ply(
        output_ply_path=output_ply_path,
        means=means_np,
        colors_rgb=colors_np,
        opacities_logit=op_np,
        scales_log=scales_np,
        quats_wxyz=quats_np,
    )
    logger.info(
        "Exported %d unified 3D Gaussians (mean PSNR=%.2f dB) to %s",
        len(means_np),
        mean_psnr,
        output_ply_path,
    )

    del params, optimizers, gt_images, viewmats, ks_t
    torch.cuda.empty_cache()
    return mean_psnr
