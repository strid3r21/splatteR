"""FastAPI application for splatteR."""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .auth import COOKIE_NAME, SESSION_TTL_SECONDS, PublicUser, UserRecord, UserStore
from .backends import BACKENDS
from .backends.base import JobCancelled
from .config import settings
from .models import GpuInfo, SceneRecord, SystemInfo, VlmStatus
from .storage import SceneStorage
from .vlm import (
    VlmClient,
    append_floating_overlays_to_ply,
    extract_and_clean_overlays,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("splatter")
MAX_EXTRA_VIEWS = 7  # main + 7 extras = 8 inputs, SEVA's sparse-view regime (P <= 8)

settings.ensure_dirs()
storage = SceneStorage(settings.DATA_DIR)
user_store = UserStore(settings.DATA_DIR)

# Single-worker queue prevents concurrent GPU jobs from OOMing 12GB GPUs
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="splatter-worker")
# scene_id -> cancel flag, checked at every progress update and by backend subprocess loops
_cancel_events: dict[str, threading.Event] = {}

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


def _free_gpu_memory() -> None:
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_generation_job(scene_id: str, backend_id: str, image_path: Path) -> None:
    cancel_event = _cancel_events.setdefault(scene_id, threading.Event())
    try:
        _run_generation_job_inner(scene_id, backend_id, image_path, cancel_event)
    finally:
        _cancel_events.pop(scene_id, None)


def _run_generation_job_inner(
    scene_id: str, backend_id: str, image_path: Path, cancel_event: threading.Event
) -> None:
    record = storage.get(scene_id)
    if record is None or record.status == "cancelled" or cancel_event.is_set():
        return

    backend = BACKENDS.get(backend_id)
    if backend is None:
        record.status = "failed"
        record.error = f"Unknown backend: {backend_id}"
        storage.save(record)
        return

    record.status = "running"
    record.progress = 5
    record.stage = "Starting..."
    storage.save(record)

    def _report_progress(pct: int, stage: str) -> None:
        if cancel_event.is_set():
            raise JobCancelled()
        record.progress = max(0, min(100, int(pct)))
        record.stage = stage
        storage.save(record)

    t0 = time.perf_counter()
    output_ply = storage.scene_dir(scene_id) / "scene.ply"
    try:
        from PIL import Image

        run_params = dict(record.params)
        run_params["_progress_cb"] = _report_progress
        run_params["_cancel_event"] = cancel_event

        working_image_path = image_path
        floating_layers: list[dict[str, Any]] = []
        vlm_meta: dict[str, Any] = {}
        fov_deg = 55.0

        use_vlm = bool(run_params.get("use_vlm", False))
        vlm_model = str(run_params.get("vlm_model") or "").strip() or None
        float_overlays = bool(run_params.get("float_overlays", True))
        user_prompt = str(run_params.get("prompt") or "").strip()

        vlm_client = VlmClient()
        run_params["_vlm_client"] = vlm_client
        run_params["_vlm_meta"] = vlm_meta
        camera_override: dict[str, Any] = {}
        run_params["_camera_override"] = camera_override


        if use_vlm and vlm_client.configured:
            _report_progress(8, "VLM analyzing scene, overlays & depth layers...")
            try:
                src_img = Image.open(image_path).convert("RGB")
                analysis = vlm_client.analyze_scene(
                    image=src_img,
                    user_prompt=user_prompt,
                    model_override=vlm_model,
                )
                vlm_meta.update(analysis.model_dump())
                fov_deg = float(analysis.fov_deg or 55.0)
                record.vlm_analysis = vlm_meta
                storage.save(record)

                # Extract & inpaint 2D overlays (e.g. "08 / 03" camera timestamp)
                if analysis.overlays:
                    _report_progress(12, "Extracting 2D overlays & cleaning background...")
                    cleaned_img, floating_layers = extract_and_clean_overlays(
                        src_img,
                        analysis.overlays,
                        force_float=float_overlays,
                    )
                    cleaned_path = storage.scene_dir(scene_id) / "cleaned_input.png"
                    cleaned_img.save(cleaned_path)
                    working_image_path = cleaned_path
                    vlm_meta["extracted_overlays"] = [ov.label for ov in analysis.overlays]

            except Exception as exc:
                logger.warning("VLM scene analysis failed (continuing without VLM): %s", exc)
                vlm_meta["vlm_error"] = str(exc)
                record.vlm_analysis = vlm_meta
                storage.save(record)

        backend.generate(working_image_path, output_ply, params=run_params)

        if camera_override:
            from .models import CameraPreset

            record.camera = CameraPreset(
                camera_up=camera_override.get("camera_up", record.camera.camera_up),
                initial_position=camera_override.get(
                    "initial_position", record.camera.initial_position
                ),
                initial_look_at=camera_override.get(
                    "initial_look_at", record.camera.initial_look_at
                ),
            )

        # Append floating 3D foreground Gaussian splats for extracted overlays (e.g. timestamps)
        if floating_layers and output_ply.exists():
            _report_progress(96, "Floating extracted 2D overlays into 3D space...")
            added_cnt = append_floating_overlays_to_ply(
                ply_path=output_ply,
                floating_layers=floating_layers,
                fov_deg=fov_deg,
            )
            vlm_meta["floating_overlay_splats"] = added_cnt

        elapsed = round(time.perf_counter() - t0, 2)
        record.status = "completed"
        record.progress = 100
        record.stage = "Completed"
        record.completed_at = datetime.now(timezone.utc)
        record.duration_seconds = elapsed
        record.ply_url = f"/api/scenes/{scene_id}/splat.ply"
        record.ply_size_bytes = output_ply.stat().st_size if output_ply.exists() else None
        if vlm_meta:
            record.vlm_analysis = vlm_meta
        if storage.get_orbit_path(scene_id) is not None:
            record.orbit_url = f"/api/scenes/{scene_id}/orbit.mp4"
        storage.save(record)
        logger.info("Scene %s completed in %.2fs using %s", scene_id, elapsed, backend_id)
    except JobCancelled:
        logger.info("Scene %s cancelled by user", scene_id)
        _free_gpu_memory()
        if storage.get(scene_id) is None:
            return  # scene was deleted while running; don't recreate its folder
        record.status = "cancelled"
        record.stage = "Cancelled"
        record.error = None
        record.completed_at = datetime.now(timezone.utc)
        record.duration_seconds = round(time.perf_counter() - t0, 2)
        storage.save(record)
    except Exception as exc:
        logger.exception("Scene %s failed with backend %s", scene_id, backend_id)
        record.status = "failed"
        record.completed_at = datetime.now(timezone.utc)
        record.duration_seconds = round(time.perf_counter() - t0, 2)
        record.error = str(exc)
        storage.save(record)


class LoginRequest(BaseModel):
    username: str
    password: str


class CreateUserRequest(BaseModel):
    username: str
    password: str
    role: str = "user"


class SetPasswordRequest(BaseModel):
    password: str


def get_current_user(request: Request) -> UserRecord:
    token = request.cookies.get(COOKIE_NAME)
    user = user_store.verify_session_token(token)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


def require_admin(user: UserRecord = Depends(get_current_user)) -> UserRecord:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


def _get_owned_scene(scene_id: str, user: UserRecord) -> SceneRecord:
    record = storage.get(scene_id)
    if record is None or record.owner != user.username:
        raise HTTPException(status_code=404, detail="Scene not found")
    return record


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "app": settings.APP_NAME}


@app.post("/api/auth/login", response_model=PublicUser)
def login(body: LoginRequest, response: Response) -> PublicUser:
    user = user_store.authenticate(body.username, body.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = user_store.create_session_token(user.username)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
    )
    return PublicUser(
        username=user.username,
        role=user.role,
        created_at=user.created_at,
        scene_count=len(storage.list_all(owner=user.username)),
    )


@app.post("/api/auth/logout")
def logout(response: Response) -> JSONResponse:
    response.delete_cookie(key=COOKIE_NAME, samesite="lax")
    return JSONResponse({"status": "logged_out"})


@app.get("/api/auth/me", response_model=PublicUser)
def auth_me(user: UserRecord = Depends(get_current_user)) -> PublicUser:
    return PublicUser(
        username=user.username,
        role=user.role,
        created_at=user.created_at,
        scene_count=len(storage.list_all(owner=user.username)),
    )


@app.get("/api/admin/users", response_model=list[PublicUser])
def admin_list_users(_: UserRecord = Depends(require_admin)) -> list[PublicUser]:
    all_scenes = storage.list_all()
    counts: dict[str, int] = {}
    for s in all_scenes:
        counts[s.owner] = counts.get(s.owner, 0) + 1
    return [
        PublicUser(
            username=u.username,
            role=u.role,
            created_at=u.created_at,
            scene_count=counts.get(u.username, 0),
        )
        for u in user_store.list_users()
    ]


@app.post("/api/admin/users", response_model=PublicUser)
def admin_create_user(
    body: CreateUserRequest, _: UserRecord = Depends(require_admin)
) -> PublicUser:
    role = "admin" if body.role == "admin" else "user"
    try:
        u = user_store.create_user(body.username, body.password, role=role)  # type: ignore[arg-type]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PublicUser(
        username=u.username, role=u.role, created_at=u.created_at, scene_count=0
    )


@app.put("/api/admin/users/{username}/password")
def admin_set_password(
    username: str,
    body: SetPasswordRequest,
    _: UserRecord = Depends(require_admin),
) -> JSONResponse:
    try:
        user_store.set_password(username, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"updated": username.strip().lower()})


@app.delete("/api/admin/users/{username}")
def admin_delete_user(
    username: str, admin: UserRecord = Depends(require_admin)
) -> JSONResponse:
    target = username.strip().lower()
    if target == admin.username:
        raise HTTPException(status_code=400, detail="Cannot delete your own admin account.")
    if not user_store.delete_user(target):
        raise HTTPException(status_code=404, detail="User not found")
    return JSONResponse({"deleted": target})


@app.get("/api/system", response_model=SystemInfo)
def system_info(_: UserRecord = Depends(get_current_user)) -> SystemInfo:
    cuda_available, gpus = detect_gpus()
    vlm_client = VlmClient()
    vlm_models = vlm_client.list_models() if vlm_client.configured else []
    return SystemInfo(
        app_name=settings.APP_NAME,
        default_backend=_pick_default_backend(),
        cuda_available=cuda_available,
        gpus=gpus,
        backends=[backend.info() for backend in BACKENDS.values()],
        vlm=VlmStatus(
            configured=vlm_client.configured,
            api_url=vlm_client.api_url,
            default_model=vlm_client.model or (vlm_models[0] if vlm_models else ""),
            available_models=vlm_models,
        ),
    )


@app.get("/api/scenes", response_model=list[SceneRecord])
def list_scenes(user: UserRecord = Depends(get_current_user)) -> list[SceneRecord]:
    return storage.list_all(owner=user.username)


@app.get("/api/scenes/{scene_id}", response_model=SceneRecord)
def get_scene(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> SceneRecord:
    return _get_owned_scene(scene_id, user)


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _resolve_backend(backend: str) -> str:
    chosen_backend_id = backend.strip() or _pick_default_backend()
    chosen_backend = BACKENDS.get(chosen_backend_id)
    if chosen_backend is None:
        raise HTTPException(status_code=400, detail=f"Unknown backend '{chosen_backend_id}'")
    available, reason = chosen_backend.check_availability()
    if not available:
        raise HTTPException(
            status_code=400,
            detail=reason or f"Backend '{chosen_backend_id}' is unavailable",
        )
    return chosen_backend_id


async def _save_extra_uploads(
    uploads: list[UploadFile], scene_dir: Path, extra_views: list[str]
) -> None:
    """Append uploaded extra photos (any angle) to extra_views, up to MAX_EXTRA_VIEWS."""
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    for upload in uploads:
        if len(extra_views) >= MAX_EXTRA_VIEWS:
            break
        if upload is None or not upload.filename:
            continue
        ref_ext = Path(upload.filename).suffix.lower()
        if ref_ext not in IMAGE_EXTS:
            continue
        ref_bytes = await upload.read()
        if 0 < len(ref_bytes) <= max_bytes:
            ref_path = scene_dir / f"extra_{len(extra_views):02d}{ref_ext}"
            ref_path.write_bytes(ref_bytes)
            extra_views.append(str(ref_path))


def _queue_scene(
    scene_id: str,
    image_path: Path,
    backend_id: str,
    name: str,
    owner: str,
    params: dict[str, Any],
) -> SceneRecord:
    record = SceneRecord(
        id=scene_id,
        name=name,
        owner=owner,
        backend=backend_id,
        status="queued",
        created_at=datetime.now(timezone.utc),
        image_url=f"/api/scenes/{scene_id}/image",
        camera=BACKENDS[backend_id].default_camera,
        params=params,
    )
    storage.save(record)
    _cancel_events[scene_id] = threading.Event()
    executor.submit(_run_generation_job, scene_id, backend_id, image_path)
    return record


def _settings_params(
    seed: int,
    prompt: str,
    num_frames: int,
    orbit_rings: int,
    seva_steps: int,
    iterations: int,
    gpu_index: int,
    use_vlm: bool,
    vlm_model: str,
    float_overlays: bool,
    vlm_critique: bool,
) -> dict[str, Any]:
    return {
        "seed": seed,
        "prompt": prompt.strip(),
        "num_frames": num_frames,
        "orbit_rings": orbit_rings,
        "seva_steps": seva_steps,
        "iterations": iterations,
        "gpu_index": gpu_index,
        "use_vlm": use_vlm,
        "vlm_model": vlm_model.strip(),
        "float_overlays": float_overlays,
        "vlm_critique": vlm_critique,
    }


@app.post("/api/scenes/generate", response_model=SceneRecord)
async def generate_scene(
    file: UploadFile = File(...),
    left_image: UploadFile | None = File(default=None),
    right_image: UploadFile | None = File(default=None),
    back_image: UploadFile | None = File(default=None),
    extra_images: list[UploadFile] = File(default=[]),
    backend: str = Form(default=""),
    name: str = Form(default=""),
    prompt: str = Form(default=""),
    seed: int = Form(default=23),
    num_frames: int = Form(default=21),
    orbit_rings: int = Form(default=2),
    seva_steps: int = Form(default=30),
    iterations: int = Form(default=3000),
    gpu_index: int = Form(default=0),
    use_vlm: bool = Form(default=False),
    vlm_model: str = Form(default=""),
    float_overlays: bool = Form(default=True),
    vlm_critique: bool = Form(default=True),
    user: UserRecord = Depends(get_current_user),
) -> SceneRecord:
    chosen_backend_id = _resolve_backend(backend)

    original_name = file.filename or "image.png"
    ext = Path(original_name).suffix.lower()
    if ext not in IMAGE_EXTS:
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

    # Extra photos of the subject (any angle): poses are estimated jointly with the main
    # photo, so no angle labels are needed. Legacy left/right/back fields count as extras.
    extra_views: list[str] = []
    legacy = [u for u in (left_image, right_image, back_image) if u is not None]
    await _save_extra_uploads([*legacy, *(extra_images or [])], scene_dir, extra_views)

    params = _settings_params(
        seed, prompt, num_frames, orbit_rings, seva_steps, iterations, gpu_index,
        use_vlm, vlm_model, float_overlays, vlm_critique,
    )
    params["extra_views"] = extra_views
    return _queue_scene(
        scene_id,
        image_path,
        chosen_backend_id,
        name.strip() or Path(original_name).stem,
        user.username,
        params,
    )


@app.post("/api/scenes/{scene_id}/retry", response_model=SceneRecord)
async def retry_scene(
    scene_id: str,
    extra_images: list[UploadFile] = File(default=[]),
    keep_extra_views: bool = Form(default=True),
    backend: str = Form(default=""),
    name: str = Form(default=""),
    prompt: str = Form(default=""),
    seed: int = Form(default=23),
    num_frames: int = Form(default=21),
    orbit_rings: int = Form(default=2),
    seva_steps: int = Form(default=30),
    iterations: int = Form(default=3000),
    gpu_index: int = Form(default=0),
    use_vlm: bool = Form(default=False),
    vlm_model: str = Form(default=""),
    float_overlays: bool = Form(default=True),
    vlm_critique: bool = Form(default=True),
    user: UserRecord = Depends(get_current_user),
) -> SceneRecord:
    """Re-run a scene's input photo (and optionally its extra photos) as a NEW scene
    with new settings, leaving the original untouched for comparison."""
    source = _get_owned_scene(scene_id, user)
    src_image = storage.get_image_path(scene_id)
    if src_image is None:
        raise HTTPException(status_code=400, detail="Original input image is missing.")
    chosen_backend_id = _resolve_backend(backend or source.backend)

    new_id = uuid.uuid4().hex[:12]
    new_dir = storage.scene_dir(new_id)
    image_path = new_dir / src_image.name
    shutil.copy2(src_image, image_path)

    extra_views: list[str] = []
    if keep_extra_views:
        for old in source.params.get("extra_views") or []:
            old_p = Path(str(old))
            if old_p.exists() and len(extra_views) < MAX_EXTRA_VIEWS:
                dst = new_dir / f"extra_{len(extra_views):02d}{old_p.suffix.lower()}"
                shutil.copy2(old_p, dst)
                extra_views.append(str(dst))
    await _save_extra_uploads(list(extra_images or []), new_dir, extra_views)

    params = _settings_params(
        seed, prompt, num_frames, orbit_rings, seva_steps, iterations, gpu_index,
        use_vlm, vlm_model, float_overlays, vlm_critique,
    )
    params["extra_views"] = extra_views
    params["retry_of"] = scene_id
    return _queue_scene(
        new_id,
        image_path,
        chosen_backend_id,
        name.strip() or source.name,
        user.username,
        params,
    )


@app.post("/api/scenes/{scene_id}/cancel", response_model=SceneRecord)
def cancel_scene(scene_id: str, user: UserRecord = Depends(get_current_user)) -> SceneRecord:
    record = _get_owned_scene(scene_id, user)
    if record.status not in ("queued", "running"):
        return record
    event = _cancel_events.setdefault(scene_id, threading.Event())
    event.set()
    if record.status == "queued":
        # Not started yet: mark it now; the worker skips it when its turn comes.
        record.status = "cancelled"
        record.stage = "Cancelled"
        record.completed_at = datetime.now(timezone.utc)
        storage.save(record)
    else:
        logger.info("Cancellation requested for running scene %s", scene_id)
    return record


@app.post("/api/scenes/import-ply", response_model=SceneRecord)
async def import_ply(
    file: UploadFile = File(...),
    name: str = Form(default=""),
    user: UserRecord = Depends(get_current_user),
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
        owner=user.username,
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
def get_scene_image(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    _get_owned_scene(scene_id, user)
    path = storage.get_image_path(scene_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Input image not found")
    return FileResponse(path)


@app.get("/api/scenes/{scene_id}/debug.jpg")
def get_scene_debug_sheet(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    """Ground truth | trained | exported renders for a few training views."""
    _get_owned_scene(scene_id, user)
    path = storage.scene_dir(scene_id) / "debug_views.jpg"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No debug sheet for this scene")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/scenes/{scene_id}/orbit.mp4")
def get_scene_orbit(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    _get_owned_scene(scene_id, user)
    path = storage.get_orbit_path(scene_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Orbit preview video not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/scenes/{scene_id}/splat.ply")
def get_scene_ply(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    _get_owned_scene(scene_id, user)
    path = storage.get_ply_path(scene_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Splat .ply file not found")
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=f"{scene_id}.ply",
    )


@app.delete("/api/scenes/{scene_id}")
def delete_scene(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> JSONResponse:
    _get_owned_scene(scene_id, user)
    event = _cancel_events.get(scene_id)
    if event is not None:
        event.set()  # stop a queued/running job before its files disappear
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
