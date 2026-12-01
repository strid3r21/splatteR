"""FastAPI application for splatteR."""

from __future__ import annotations

import logging
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .backends import BACKENDS
from .config import settings
from .models import GpuInfo, SceneRecord, SystemInfo
from .storage import SceneStorage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("splatter")

settings.ensure_dirs()
storage = SceneStorage(settings.DATA_DIR)

# Single-worker queue prevents concurrent GPU jobs from OOMing 12GB GPUs
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="splatter-worker")

app = FastAPI(title="splatteR API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_coop_coep_headers(request: Request, call_next: Any) -> Any:
    response = await call_next(request)
    # Enables SharedArrayBuffer for fast WASM splat sorting on localhost / HTTPS.
    # On plain HTTP LAN IPs, browsers ignore these and the frontend auto-falls back.
    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    response.headers.setdefault("Cross-Origin-Embedder-Policy", "require-corp")
    return response


def detect_gpus() -> tuple[bool, list[GpuInfo]]:
    """Detect NVIDIA CUDA GPUs via PyTorch or nvidia-smi."""
    gpus: list[GpuInfo] = []
    try:
        import torch

        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                free_mb: int | None = None
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(idx)
                    free_mb = int(free_bytes // (1024 * 1024))
                except Exception:
                    pass
                gpus.append(
                    GpuInfo(
                        index=idx,
                        name=props.name,
                        total_vram_mb=int(props.total_memory // (1024 * 1024)),
                        free_vram_mb=free_mb,
                    )
                )
            return True, gpus
    except Exception:
        pass

    # Fallback to nvidia-smi when torch isn't installed
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    gpus.append(
                        GpuInfo(
                            index=int(parts[0]),
                            name=parts[1],
                            total_vram_mb=int(float(parts[2])),
                            free_vram_mb=int(float(parts[3])),
                        )
                    )
            return len(gpus) > 0, gpus
    except Exception:
        pass

    return False, gpus


def _pick_default_backend() -> str:
    preferred = settings.DEFAULT_BACKEND
    if preferred in BACKENDS:
        ok, _ = BACKENDS[preferred].check_availability()
        if ok:
            return preferred
    for backend_id, backend in BACKENDS.items():
        ok, _ = backend.check_availability()
        if ok:
            return backend_id
    return preferred


def _run_generation_job(scene_id: str, backend_id: str, image_path: Path) -> None:
    record = storage.get(scene_id)
    if record is None:
        return

    backend = BACKENDS.get(backend_id)
    if backend is None:
        record.status = "failed"
        record.error = f"Unknown backend: {backend_id}"
        storage.save(record)
        return

    record.status = "running"
    storage.save(record)

    t0 = time.perf_counter()
    output_ply = storage.scene_dir(scene_id) / "scene.ply"
    try:
        backend.generate(image_path, output_ply, params=record.params)
        elapsed = round(time.perf_counter() - t0, 2)
        record.status = "completed"
        record.completed_at = datetime.now(timezone.utc)
        record.duration_seconds = elapsed
        record.ply_url = f"/api/scenes/{scene_id}/splat.ply"
        record.ply_size_bytes = output_ply.stat().st_size if output_ply.exists() else None
        if storage.get_orbit_path(scene_id) is not None:
            record.orbit_url = f"/api/scenes/{scene_id}/orbit.mp4"
        storage.save(record)
        logger.info("Scene %s completed in %.2fs using %s", scene_id, elapsed, backend_id)
    except Exception as exc:
        logger.exception("Scene %s failed with backend %s", scene_id, backend_id)
        record.status = "failed"
        record.completed_at = datetime.now(timezone.utc)
        record.duration_seconds = round(time.perf_counter() - t0, 2)
        record.error = str(exc)
        storage.save(record)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "app": settings.APP_NAME}


@app.get("/api/system", response_model=SystemInfo)
def system_info() -> SystemInfo:
    cuda_available, gpus = detect_gpus()
    return SystemInfo(
        app_name=settings.APP_NAME,
        default_backend=_pick_default_backend(),
        cuda_available=cuda_available,
        gpus=gpus,
        backends=[backend.info() for backend in BACKENDS.values()],
    )


@app.get("/api/scenes", response_model=list[SceneRecord])
def list_scenes() -> list[SceneRecord]:
    return storage.list_all()


@app.get("/api/scenes/{scene_id}", response_model=SceneRecord)
def get_scene(scene_id: str) -> SceneRecord:
    record = storage.get(scene_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    return record


@app.post("/api/scenes/generate", response_model=SceneRecord)
async def generate_scene(
    file: UploadFile = File(...),
    left_image: UploadFile | None = File(default=None),
    right_image: UploadFile | None = File(default=None),
    back_image: UploadFile | None = File(default=None),
    backend: str = Form(default=""),
    name: str = Form(default=""),
    prompt: str = Form(default=""),
    seed: int = Form(default=23),
    num_frames: int = Form(default=21),
    iterations: int = Form(default=1800),
    gpu_index: int = Form(default=0),
) -> SceneRecord:
    chosen_backend_id = backend.strip() or _pick_default_backend()
    chosen_backend = BACKENDS.get(chosen_backend_id)
    if chosen_backend is None:
        raise HTTPException(
            status_code=400, detail=f"Unknown backend '{chosen_backend_id}'"
        )

    available, reason = chosen_backend.check_availability()
    if not available:
        raise HTTPException(
            status_code=400,
            detail=reason or f"Backend '{chosen_backend_id}' is unavailable",
        )

    original_name = file.filename or "image.png"
    ext = Path(original_name).suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Please upload PNG, JPG, or WEBP.",
        )

    content = await file.read()
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {settings.MAX_UPLOAD_MB} MB.",
        )

    scene_id = uuid.uuid4().hex[:12]
    scene_dir = storage.scene_dir(scene_id)
    image_path = scene_dir / f"input{ext}"
    image_path.write_bytes(content)

    # Save optional labeled context views (left / right / back)
    context_views: dict[str, str] = {}
    for label, upload in (
        ("left", left_image),
        ("right", right_image),
        ("back", back_image),
    ):
        if upload is not None and upload.filename:
            ref_ext = Path(upload.filename).suffix.lower()
            if ref_ext in {".png", ".jpg", ".jpeg", ".webp"}:
                ref_bytes = await upload.read()
                if 0 < len(ref_bytes) <= max_bytes:
                    ref_path = scene_dir / f"ref_{label}{ref_ext}"
                    ref_path.write_bytes(ref_bytes)
                    context_views[label] = str(ref_path)

    display_name = name.strip() or Path(original_name).stem
    record = SceneRecord(
        id=scene_id,
        name=display_name,
        backend=chosen_backend_id,
        status="queued",
        created_at=datetime.now(timezone.utc),
        image_url=f"/api/scenes/{scene_id}/image",
        camera=chosen_backend.default_camera,
        params={
            "seed": seed,
            "prompt": prompt.strip(),
            "context_views": context_views,
            "num_frames": num_frames,
            "iterations": iterations,
            "gpu_index": gpu_index,
        },
    )
    storage.save(record)

    executor.submit(_run_generation_job, scene_id, chosen_backend_id, image_path)
    return record


@app.post("/api/scenes/import-ply", response_model=SceneRecord)
async def import_ply(
    file: UploadFile = File(...),
    name: str = Form(default=""),
) -> SceneRecord:
    original_name = file.filename or "imported.ply"
    if Path(original_name).suffix.lower() != ".ply":
        raise HTTPException(status_code=400, detail="Please upload a .ply file.")

    content = await file.read()
    scene_id = uuid.uuid4().hex[:12]
    scene_dir = storage.scene_dir(scene_id)
    ply_path = scene_dir / "scene.ply"
    ply_path.write_bytes(content)

    now = datetime.now(timezone.utc)
    record = SceneRecord(
        id=scene_id,
        name=name.strip() or Path(original_name).stem,
        backend="imported",
        status="completed",
        created_at=now,
        completed_at=now,
        duration_seconds=0.0,
        ply_url=f"/api/scenes/{scene_id}/splat.ply",
        ply_size_bytes=len(content),
    )
    storage.save(record)
    return record


@app.get("/api/scenes/{scene_id}/image")
def get_scene_image(scene_id: str) -> FileResponse:
    path = storage.get_image_path(scene_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Input image not found")
    return FileResponse(path)


@app.get("/api/scenes/{scene_id}/orbit.mp4")
def get_scene_orbit(scene_id: str) -> FileResponse:
    path = storage.get_orbit_path(scene_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Orbit preview video not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/scenes/{scene_id}/splat.ply")
def get_scene_ply(scene_id: str) -> FileResponse:
    path = storage.get_ply_path(scene_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Splat .ply file not found")
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=f"{scene_id}.ply",
    )


@app.delete("/api/scenes/{scene_id}")
def delete_scene(scene_id: str) -> JSONResponse:
    if not storage.delete(scene_id):
        raise HTTPException(status_code=404, detail="Scene not found")
    return JSONResponse({"deleted": scene_id})


# Serve compiled frontend static files when present (Docker / production)
if settings.FRONTEND_DIST_DIR.exists():
    assets_dir = settings.FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        candidate = settings.FRONTEND_DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(settings.FRONTEND_DIST_DIR / "index.html")
