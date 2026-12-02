"""Multi-ring outside-in orbit trajectories (OpenCV convention: +X right, +Y down, +Z forward)."""

from __future__ import annotations

import math

import numpy as np

# Camera heights (degrees above the main photo's eye level) per number of rings.
# Ordered low -> high so a serpentine path only ever steps between adjacent rings,
# which keeps SEVA's anchor interpolation (second pass) between similar views.
RING_ELEVATIONS_DEG: dict[int, list[float]] = {
    1: [0.0],
    2: [0.0, 28.0],
    3: [-12.0, 0.0, 28.0],
}


def look_at_c2w(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """OpenCV camera-to-world matrix at `position` looking at `target`, world-down = +Y."""
    forward = target - position
    forward = forward / (np.linalg.norm(forward) + 1e-8)
    world_down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(world_down, forward)
    if np.linalg.norm(right) < 1e-6:  # looking straight up/down
        right = np.array([1.0, 0.0, 0.0])
    right = right / (np.linalg.norm(right) + 1e-8)
    down = np.cross(forward, right)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = forward
    c2w[:3, 3] = position
    return c2w


def plan_orbit_rings(
    subject_depth: float,
    frames_per_ring: int,
    num_rings: int,
) -> np.ndarray:
    """Plan target camera poses orbiting the subject in front of the main camera.

    The main photo's camera is the identity pose at the origin and the subject sits at
    (0, 0, subject_depth). Each ring circles the subject at the same distance, at a
    fixed elevation. The eye-level ring skips azimuth 0 (that view IS the input photo).
    Rings are traversed serpentine (alternating direction) so consecutive targets stay
    close together, which SEVA's `interp` chunking relies on.

    Returns (M, 4, 4) float32 OpenCV c2w matrices in trajectory order.
    """
    num_rings = max(1, min(3, int(num_rings)))
    frames_per_ring = max(8, int(frames_per_ring))
    r = float(subject_depth)
    target = np.array([0.0, 0.0, r])

    poses: list[np.ndarray] = []
    for ring_idx, elev_deg in enumerate(RING_ELEVATIONS_DEG[num_rings]):
        e = math.radians(elev_deg)
        ks = list(range(frames_per_ring))
        if abs(elev_deg) < 1e-6:
            ks = ks[1:]  # azimuth 0 at eye level == the input photo
        if ring_idx % 2 == 1:
            ks = ks[::-1]
        for k in ks:
            a = 2.0 * math.pi * k / frames_per_ring
            offset = np.array(
                [
                    r * math.cos(e) * math.sin(a),
                    -r * math.sin(e),  # up is -Y in OpenCV
                    -r * math.cos(e) * math.cos(a),
                ]
            )
            poses.append(look_at_c2w(target + offset, target))
    return np.stack(poses, axis=0).astype(np.float32)


def default_intrinsics(size: int, fov_rad: float = 0.9424777960769379) -> np.ndarray:
    """Square pinhole K matching SEVA's default 54° field of view."""
    focal = 0.5 * size / math.tan(0.5 * fov_rad)
    return np.array(
        [[focal, 0.0, size * 0.5], [0.0, focal, size * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
