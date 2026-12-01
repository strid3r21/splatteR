"""Pydantic models for splatteR API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class CameraPreset(BaseModel):
    camera_up: list[float] = Field(default_factory=lambda: [0.0, -1.0, 0.0])
    initial_position: list[float] = Field(default_factory=lambda: [0.0, 0.0, -0.5])
    initial_look_at: list[float] = Field(default_factory=lambda: [0.0, 0.0, 2.5])


class BackendInfo(BaseModel):
    id: str
    name: str
    description: str
    available: bool
    reason: str | None = None
    recommended_vram_gb: int
    scene_type: Literal["scene", "object", "preview"]
    default_camera: CameraPreset


class GpuInfo(BaseModel):
    index: int
    name: str
    total_vram_mb: int
    free_vram_mb: int | None = None


class SystemInfo(BaseModel):
    app_name: str
    default_backend: str
    cuda_available: bool
    gpus: list[GpuInfo]
    backends: list[BackendInfo]


class SceneRecord(BaseModel):
    id: str
    name: str
    owner: str = "admin"
    backend: str
    status: Literal["queued", "running", "completed", "failed"]
    progress: int = 0
    stage: str | None = None
    created_at: datetime
    completed_at: datetime | None = None
    duration_seconds: float | None = None
    error: str | None = None
    image_url: str | None = None
    orbit_url: str | None = None
    ply_url: str | None = None
    ply_size_bytes: int | None = None
    camera: CameraPreset = Field(default_factory=CameraPreset)
    params: dict[str, object] = Field(default_factory=dict)
