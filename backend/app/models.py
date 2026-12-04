"""Pydantic models for splatteR API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class CameraPreset(BaseModel):
    camera_up: list[float] = Field(default_factory=lambda: [0.0, -1.0, 0.0])
    initial_position: list[float] = Field(default_factory=lambda: [0.0, 0.0, -0.5])
    initial_look_at: list[float] = Field(default_factory=lambda: [0.0, 0.0, 2.5])
    # Optional orbit-distance limit: beyond it the viewer would see parts of the splat
    # that no training view covered (e.g. the back of the background shell).
    max_distance: float | None = None


class BackendInfo(BaseModel):
    id: str
    name: str
    description: str
    available: bool
    reason: str | None = None
    recommended_vram_gb: int
    scene_type: Literal["scene", "object", "preview"]
    input_type: Literal["image", "video"] = "image"
    default_camera: CameraPreset


class GpuInfo(BaseModel):
    index: int
    name: str
    total_vram_mb: int
    free_vram_mb: int | None = None
    # "local:N" (this server) or "node:<name>:N" (a remote GPU node)
    id: str = ""
    node: str | None = None
    online: bool = True
    enabled: bool = True


class VlmStatus(BaseModel):
    configured: bool = False
    api_url: str = ""
    default_model: str = ""
    available_models: list[str] = Field(default_factory=list)


class SystemInfo(BaseModel):
    app_name: str
    default_backend: str
    cuda_available: bool
    gpus: list[GpuInfo]
    backends: list[BackendInfo]
    vlm: VlmStatus = Field(default_factory=VlmStatus)
    media_folder: bool = False  # a media folder is mounted for "Server folder" picking


class SceneRecord(BaseModel):
    id: str
    name: str
    owner: str = "admin"
    backend: str
    kind: Literal["image", "video"] = "image"
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    progress: int = 0
    stage: str | None = None
    created_at: datetime
    completed_at: datetime | None = None
    duration_seconds: float | None = None
    error: str | None = None
    image_url: str | None = None
    orbit_url: str | None = None
    # Orbit videos solved with COLMAP: the frames + camera model as a COLMAP project zip
    colmap_url: str | None = None
    # The generated starting view, kept when the user saves their own view / pivot
    camera_default: CameraPreset | None = None
    ply_url: str | None = None
    ply_size_bytes: int | None = None
    video_url: str | None = None  # SV16 3D-video manifest
    video_size_bytes: int | None = None
    source_video_url: str | None = None
    camera: CameraPreset = Field(default_factory=CameraPreset)
    params: dict[str, object] = Field(default_factory=dict)
    vlm_analysis: dict[str, object] | None = None
    favorite: bool = False
