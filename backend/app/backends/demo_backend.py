"""Lightweight CPU-only Quick Preview backend for testing without GPU weights."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..models import CameraPreset
from .base import SplatBackend

SH_C0 = 0.28209479177387814


class DemoBackend(SplatBackend):
    """Generates a valid binary 3DGS .ply relief splat from image pixels on CPU."""

    id = "demo"
    name = "Quick Preview"
    description = "Instant CPU relief splat for viewer testing."
    recommended_vram_gb = 0
    scene_type = "preview"
    default_camera = CameraPreset(
        camera_up=[0.0, -1.0, 0.0],
        initial_position=[0.0, 0.0, -2.6],
        initial_look_at=[0.0, 0.0, 0.0],
    )

    def check_availability(self) -> tuple[bool, str | None]:
        return True, None

    def generate(
        self,
        image_path: Path,
        output_ply_path: Path,
        params: dict[str, Any] | None = None,
    ) -> None:
        params = params or {}
        max_dim = int(params.get("max_dim", 192))
        depth_strength = float(params.get("depth_strength", 0.55))

        img = Image.open(image_path).convert("RGB")
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        w, h = img.size
        rgb = np.asarray(img, dtype=np.float32) / 255.0

        # Create normalized screen grid (OpenCV convention: X right, Y down, Z forward)
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        ys = np.linspace(-h / w, h / w, h, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)

        # Pseudo-depth from luminance + subtle bowl curvature for 3D parallax feel
        luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        radial = np.clip(grid_x**2 + grid_y**2, 0.0, 2.0)
        z = (1.0 - luma) * depth_strength + 0.12 * radial - 0.3

        n = w * h
        x_flat = grid_x.reshape(-1)
        y_flat = grid_y.reshape(-1)
        z_flat = z.reshape(-1)

        # Convert RGB [0,1] to 0th-order Spherical Harmonics DC coefficients
        f_dc = (rgb.reshape(-1, 3) - 0.5) / SH_C0

        # Splat scale proportional to pixel spacing (in log space for 3DGS PLY)
        pixel_step = 2.0 / max(w, 1)
        log_scale_xy = math.log(pixel_step * 0.85)
        log_scale_z = math.log(pixel_step * 0.45)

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

        vertices = np.zeros(n, dtype=dtype)
        vertices["x"] = x_flat
        vertices["y"] = y_flat
        vertices["z"] = z_flat
        vertices["f_dc_0"] = f_dc[:, 0]
        vertices["f_dc_1"] = f_dc[:, 1]
        vertices["f_dc_2"] = f_dc[:, 2]
        # Logit opacity (~0.97 after sigmoid)
        vertices["opacity"] = 3.5
        vertices["scale_0"] = log_scale_xy
        vertices["scale_1"] = log_scale_xy
        vertices["scale_2"] = log_scale_z
        # Identity quaternion (w=1, x=0, y=0, z=0)
        vertices["rot_0"] = 1.0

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
            fh.write(vertices.tobytes())
