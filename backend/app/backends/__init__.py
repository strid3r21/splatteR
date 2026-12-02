"""Backend registry for splatteR."""

from __future__ import annotations

from ..config import settings
from .base import SplatBackend
from .demo_backend import DemoBackend
from .flashworld_backend import FlashWorldBackend
from .orbit_video_backend import OrbitVideoBackend
from .seva_orbit_backend import SevaOrbitBackend
from .sharp_backend import SharpBackend
from .sharp_video_backend import SharpVideoBackend


def build_registry() -> dict[str, SplatBackend]:
    registry: dict[str, SplatBackend] = {
        "sharp": SharpBackend(),
        "flashworld": FlashWorldBackend(),
        "seva_orbit": SevaOrbitBackend(),
        "sharp_video": SharpVideoBackend(),
        "video_orbit": OrbitVideoBackend(),
    }
    if settings.ENABLE_DEMO_BACKEND:
        registry["demo"] = DemoBackend()
    return registry


BACKENDS: dict[str, SplatBackend] = build_registry()
