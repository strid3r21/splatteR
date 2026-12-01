"""Abstract base class for 3D Gaussian Splat generation backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..models import BackendInfo, CameraPreset


class SplatBackend(ABC):
    """Base interface for image-to-Gaussian-Splat generators."""

    id: str
    name: str
    description: str
    recommended_vram_gb: int
    scene_type: str = "scene"
    default_camera: CameraPreset = CameraPreset()

    @abstractmethod
    def check_availability(self) -> tuple[bool, str | None]:
        """Return (is_available, optional_reason_if_unavailable)."""

    @abstractmethod
    def generate(
        self,
        image_path: Path,
        output_ply_path: Path,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Generate a 3DGS .ply file at output_ply_path from image_path."""

    def info(self) -> BackendInfo:
        available, reason = self.check_availability()
        return BackendInfo(
            id=self.id,
            name=self.name,
            description=self.description,
            available=available,
            reason=reason,
            recommended_vram_gb=self.recommended_vram_gb,
            scene_type=self.scene_type,  # type: ignore[arg-type]
            default_camera=self.default_camera,
        )
