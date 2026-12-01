"""Backend registry for splatteR."""

from __future__ import annotations

from ..config import settings
from .base import SplatBackend
from .demo_backend import DemoBackend
from .seva_orbit_backend import SevaOrbitBackend
from .sharp_backend import SharpBackend
from .trellis_backend import TrellisBackend


def build_registry() -> dict[str, SplatBackend]:
    registry: dict[str, SplatBackend] = {
        "sharp": SharpBackend(),
        "seva_orbit": SevaOrbitBackend(),
        "trellis": TrellisBackend(),
    }
    if settings.ENABLE_DEMO_BACKEND:
        registry["demo"] = DemoBackend()
    return registry


BACKENDS: dict[str, SplatBackend] = build_registry()
