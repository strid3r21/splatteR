"""Unified 3D Gaussian Splatting trainer using gsplat from posed multi-view frames."""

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
    num_points: int = 80_000,
    iterations: int = 1800,
    scene_radius: float = 1.6,
    gpu_index: int = 0,
    progress_cb: Any = None,
    frame_weights: list[float] | None = None,
) -> None:
    """Optimize a unified 3D Gaussian Splat .ply from posed orbit frames via gsplat.

    Args:
        frame_paths: List of N RGB image files.
        c2w_list: (N, 4, 4) camera-to-world matrices in OpenCV convention (X right, Y down, Z forward).
        ks_list: (N, 3, 3) camera intrinsic matrices for each frame.
        output_ply_path: Destination .ply path.
        num_points: Initial Gaussian count distributed inside the scene volume.
        iterations: Number of Adam optimization steps.
        scene_radius: Approximate radius of the subject/scene volume around origin.
        gpu_index: CUDA GPU index to run training on.
    """
    from gsplat import rasterization

    if not torch.cuda.is_available():
        raise RuntimeError("gsplat 3DGS training requires a CUDA GPU.")

    dev_idx = max(0, min(gpu_index, torch.cuda.device_count() - 1))
    device = torch.device(f"cuda:{dev_idx}")
    n_views = len(frame_paths)
    if n_views < 4:
        raise RuntimeError(f"Expected at least 4 orbit frames, got {n_views}.")

    # Load ground-truth frames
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
    eff_radius = max(0.4, orbit_radius * 0.75)

    # Initialize Gaussians: dense core around subject + outer background shell
    n_core = int(num_points * 0.72)
    n_shell = num_points - n_core

    rng = np.random.default_rng(42)
    # Core volume (Gaussian ball around origin)
    core_pts = rng.normal(0.0, eff_radius * 0.35, size=(n_core, 3)).astype(np.float32)
    core_pts = np.clip(core_pts, -eff_radius, eff_radius)

    # Outer spherical shell for surrounding scenery/background
    u = rng.uniform(-1.0, 1.0, size=n_shell)
    theta = rng.uniform(0.0, 2.0 * math.pi, size=n_shell)
    r_shell = rng.uniform(orbit_radius * 1.15, orbit_radius * 2.6, size=n_shell)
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
    means = torch.nn.Parameter(torch.from_numpy(init_pts).to(device))
    scales = torch.nn.Parameter(
        torch.full((num_points, 3), math.log(eff_radius * 0.014), device=device)
    )
    quats = torch.nn.Parameter(torch.zeros((num_points, 4), device=device))
    with torch.no_grad():
        quats[:, 0] = 1.0
    opacities = torch.nn.Parameter(torch.full((num_points,), -1.5, device=device))
    colors = torch.nn.Parameter(torch.zeros((num_points, 3), device=device))

    optimizer = torch.optim.Adam(
        [
            {"params": [means], "lr": 1.6e-3},
            {"params": [scales], "lr": 5.0e-3},
            {"params": [quats], "lr": 1.0e-3},
            {"params": [opacities], "lr": 5.0e-2},
            {"params": [colors], "lr": 2.5e-3},
        ]
    )

    # Build per-frame quality weights (e.g. from VLM orbit frame critic)
    if frame_weights is not None and len(frame_weights) == n_views:
        w_arr = np.array([max(0.0, float(w)) for w in frame_weights], dtype=np.float32)
        # Drop severely corrupted frames (< 0.25) as long as we keep at least 4 views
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
        "Training unified gsplat 3DGS (%d views, %d active, %dx%d, %d Gaussians, %d iters)...",
        n_views,
        int((w_arr > 0).sum()),
        img_w,
        img_h,
        num_points,
        iterations,
    )

    for step in range(iterations):
        # Slightly oversample view 0 (the real original input photo) to anchor fidelity
        if step % 6 == 0:
            v_idx = 0
        else:
            v_idx = int(sample_rng.choice(n_views, p=sample_probs))

        optimizer.zero_grad(set_to_none=True)

        quats_norm = F.normalize(quats, dim=-1)
        scales_exp = torch.exp(torch.clamp(scales, -8.0, 1.5))
        opacities_sig = torch.sigmoid(opacities)
        colors_sig = torch.sigmoid(colors)

        renders, _, _ = rasterization(
            means=means,
            quats=quats_norm,
            scales=scales_exp,
            opacities=opacities_sig,
            colors=colors_sig,
            viewmats=viewmats[v_idx : v_idx + 1],
            Ks=ks_t[v_idx : v_idx + 1],
            width=img_w,
            height=img_h,
        )
        pred = renders[0]
        gt = gt_images[v_idx]

        l1 = F.l1_loss(pred, gt)
        ssim = _ssim_loss(pred, gt)
        # Mild scale regularization prevents giant blurry floater blobs
        scale_reg = 0.005 * scales_exp.mean()
        frame_w = float(w_arr[v_idx]) if w_arr[v_idx] > 0 else 1.0
        loss = frame_w * (0.8 * l1 + 0.2 * ssim) + scale_reg
        loss.backward()
        optimizer.step()

        # Recycle dead/transparent floaters onto opaque surfaces during early-mid training
        if step in (450, 900, 1350):
            with torch.no_grad():
                op_sig = torch.sigmoid(opacities)
                dead = op_sig < 0.02
                alive = op_sig > 0.25
                n_dead = int(dead.sum().item())
                n_alive = int(alive.sum().item())
                if n_dead > 0 and n_alive > 100:
                    alive_idx = torch.nonzero(alive, as_tuple=False).squeeze(-1)
                    pick = alive_idx[torch.randint(0, n_alive, (n_dead,), device=device)]
                    jitter = torch.randn((n_dead, 3), device=device) * (eff_radius * 0.012)
                    means[dead] = means[pick] + jitter
                    scales[dead] = scales[pick] - 0.25
                    opacities[dead] = -0.8
                    colors[dead] = colors[pick]

        # Decay position LR smoothly for crisp convergence
        if step == int(iterations * 0.5):
            optimizer.param_groups[0]["lr"] = 5.0e-4
        elif step == int(iterations * 0.8):
            optimizer.param_groups[0]["lr"] = 1.5e-4

        if (step + 1) % 100 == 0 and callable(progress_cb):
            pct = 55 + int(40 * ((step + 1) / iterations))
            progress_cb(pct, f"Training gsplat 3DGS ({step + 1}/{iterations} steps)...")

        if (step + 1) % 450 == 0:
            logger.info("gsplat step %d/%d — loss=%.4f", step + 1, iterations, float(loss.item()))

    # Prune near-transparent floaters before exporting
    with torch.no_grad():
        op_sig = torch.sigmoid(opacities)
        keep = op_sig > 0.03
        if int(keep.sum().item()) < 1000:
            keep = torch.ones_like(op_sig, dtype=torch.bool)

        means_np = means[keep].detach().cpu().numpy()
        colors_np = torch.sigmoid(colors[keep]).detach().cpu().numpy()
        op_np = opacities[keep].detach().cpu().numpy()
        scales_np = torch.clamp(scales[keep], -8.0, 1.5).detach().cpu().numpy()
        quats_np = F.normalize(quats[keep], dim=-1).detach().cpu().numpy()

    _write_gaussians_ply(
        output_ply_path=output_ply_path,
        means=means_np,
        colors_rgb=colors_np,
        opacities_logit=op_np,
        scales_log=scales_np,
        quats_wxyz=quats_np,
    )
    logger.info("Exported %d unified 3D Gaussians to %s", len(means_np), output_ply_path)

    del means, scales, quats, opacities, colors, gt_images, viewmats, ks_t
    torch.cuda.empty_cache()
