"""Backend registry for splatteR."""

from __future__ import annotations

from .base import SplatBackend
from .flashworld_backend import FlashWorldBackend
from .orbit_video_backend import OrbitVideoBackend
from .sharp_backend import SharpBackend
from .sharp_video_backend import SharpVideoBackend


def build_registry() -> dict[str, SplatBackend]:
    registry: dict[str, SplatBackend] = {
        "sharp": SharpBackend(),
        "flashworld": FlashWorldBackend(),
        "sharp_video": SharpVideoBackend(),
        "video_orbit": OrbitVideoBackend(),
    }
    return registry


BACKENDS: dict[str, SplatBackend] = build_registry()
