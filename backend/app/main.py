"""FastAPI application for splatteR."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import COOKIE_NAME, SESSION_TTL_SECONDS, PublicApiKey, PublicUser, UserRecord, UserStore
from .mcp_server import McpHooks, create_mcp_router
from .backends import BACKENDS
from .backends.base import JobCancelled
from .joblog import JOB_LOG_NAME, capture_job_log
from . import media, sv16, sysstats
from .backends.sharp_video_backend import AUDIO_NAME, MAX_DURATION_S, VIDEO_DIR_NAME, extract_audio
from .config import settings
from .models import GpuInfo, SceneRecord, SystemInfo, VlmStatus
from .storage import SceneStorage
from .remote import GpuSettings, parse_slot, run_remote
from .vlm import (
    VlmClient,
    append_floating_overlays_to_ply,
    extract_and_clean_overlays,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
for _h in logging.getLogger().handlers:
    _h.setLevel(logging.INFO)  # DEBUG detail (child-process output) only goes to job.log
logger = logging.getLogger("splatter")
sysstats.prime()
SCENE_ID_RE = re.compile(r"[0-9a-f]{12}")
VIDEO_FILE_RE = re.compile(r"manifest\.json|f\d{4}\.sv16|static\.sv16|audio\.m4a")
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
PARALLAX_STRENGTHS = {"subtle", "standard", "wide", "xwide", "max", "orbit"}

if not settings.ADMIN_PASSWORD_EXPLICIT:
    logging.getLogger("splatter").warning(
        "SPLATTER_ADMIN_PASSWORD is not set: the admin account uses the built-in default "
        "password. Set it in the container template."
    )
settings.ensure_dirs()
storage = SceneStorage(settings.DATA_DIR)
user_store = UserStore(settings.DATA_DIR)
gpu_settings = GpuSettings(settings.DATA_DIR)  # remote GPU nodes + which GPUs may be used
gpu_settings.start()  # checks the nodes every few seconds

# One single-worker queue PER GPU slot ("local:N" or "node:<name>:N"): a GPU never runs two
# jobs at once (no OOM), but jobs on different GPUs (or machines) run in parallel.
_gpu_executors: dict[str, ThreadPoolExecutor] = {}
_gpu_load: dict[str, int] = {}  # queued + running jobs per GPU slot
_queue_lock = threading.Lock()
# scene_id -> cancel flag, checked at every progress update and by backend subprocess loops
_cancel_events: dict[str, threading.Event] = {}

app = FastAPI(title="splatteR API", version="1.0.0")

# No CORS middleware: the UI is served same-origin (and Vite dev proxies /api). The old
# allow_origins=["*"] + allow_credentials=True reflected ANY site's origin with cookies.


@app.middleware("http")
async def add_coop_coep_headers(request: Request, call_next: Any) -> Any:
    response = await call_next(request)
    # Enables SharedArrayBuffer for fast WASM splat sorting on localhost / HTTPS.
    # On plain HTTP LAN IPs, browsers ignore these and the frontend auto-falls back.
    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    response.headers.setdefault("Cross-Origin-Embedder-Policy", "require-corp")
    # Private app: ask search engines and other crawlers not to index, follow, cache or
    # preview anything (every response, so it also covers images and splat files)
    response.headers["X-Robots-Tag"] = "noindex, nofollow, noarchive, nosnippet, noimageindex"
    return response


ROBOTS_TXT = "User-agent: *\nDisallow: /\n"


@app.get("/robots.txt", include_in_schema=False)
def robots_txt() -> Response:
    """Tell every crawler to stay out of the whole site."""
    return Response(ROBOTS_TXT, media_type="text/plain")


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
    try:  # glibc keeps freed heap (merges of millions of splats) unless asked to return it
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _run_generation_job(scene_id: str, backend_id: str, image_path: Path) -> None:
    cancel_event = _cancel_events.setdefault(scene_id, threading.Event())
    record = storage.get(scene_id)
    header = {
        "scene": scene_id,
        "backend": backend_id,
        "name": record.name if record else "?",
        "params": {k: v for k, v in (record.params if record else {}).items() if not k.startswith("_")},
    }
    try:
        if record is None:  # deleted while queued: don't recreate its folder
            return
        with capture_job_log(storage.scene_dir(scene_id), header):
            _run_generation_job_inner(scene_id, backend_id, image_path, cancel_event)
    finally:
        _free_gpu_memory()  # hand cached VRAM back before the next job's worker starts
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
        overlay_mode = str(run_params.get("overlay_mode") or "").lower() or (
            "float" if run_params.get("float_overlays", True) else "auto"
        )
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
                if analysis.overlays and overlay_mode != "keep":
                    _report_progress(
                        12,
                        "Removing date stamps / text overlays..."
                        if overlay_mode == "remove"
                        else "Extracting 2D overlays & cleaning background...",
                    )
                    cleaned_img, floating_layers = extract_and_clean_overlays(
                        src_img,
                        analysis.overlays,
                        mode=overlay_mode,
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

        node, gpu_idx = parse_slot(str(record.params.get("gpu_slot") or "local:0"))
        if node:
            cfg = gpu_settings.nodes.get(node)
            if cfg is None:
                raise RuntimeError(f"The GPU node '{node}' was removed from the settings.")
            run_remote(cfg, gpu_idx, backend_id, working_image_path, output_ply, run_params, _report_progress)
        else:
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
                max_distance=camera_override.get("max_distance"),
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
        video_dir = storage.scene_dir(scene_id) / VIDEO_DIR_NAME
        if (video_dir / "manifest.json").exists():
            record.video_url = f"/api/scenes/{scene_id}/{VIDEO_DIR_NAME}/manifest.json"
            record.video_size_bytes = sum(p.stat().st_size for p in video_dir.iterdir())
        elif output_ply.exists():
            record.ply_url = f"/api/scenes/{scene_id}/splat.ply"
            record.ply_size_bytes = output_ply.stat().st_size
        else:
            raise RuntimeError("Generation finished without producing any output.")
        if vlm_meta:
            record.vlm_analysis = vlm_meta
        if storage.get_orbit_path(scene_id) is not None:
            record.orbit_url = f"/api/scenes/{scene_id}/orbit.mp4"
        if (storage.scene_dir(scene_id) / "colmap_sparse" / "images.bin").is_file():
            record.colmap_url = f"/api/scenes/{scene_id}/colmap.zip"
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


class SetPinRequest(BaseModel):
    password: str
    pin: str | None = None  # None removes the PIN


class PinRequest(BaseModel):
    pin: str


def _public_user(user: UserRecord, scene_count: int | None = None) -> PublicUser:
    return PublicUser(
        username=user.username,
        role=user.role,
        created_at=user.created_at,
        scene_count=len(storage.list_all(owner=user.username)) if scene_count is None else scene_count,
        pin_enabled=bool(user.pin_hash),
    )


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
    if not SCENE_ID_RE.fullmatch(scene_id):
        raise HTTPException(status_code=404, detail="Scene not found")
    record = storage.get(scene_id)
    if record is None or record.owner != user.username:
        raise HTTPException(status_code=404, detail="Scene not found")
    return record


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "app": settings.APP_NAME}


_LOGIN_MAX_FAILURES = 5
_LOGIN_WINDOW_S = 15 * 60
_login_failures: dict[tuple[str, str], list[float]] = {}
_login_lock = threading.Lock()


def _login_lockout_remaining(key: tuple[str, str]) -> int:
    """Seconds until another attempt is allowed (exponential backoff past 5 failures)."""
    now = time.time()
    with _login_lock:
        recent = [t for t in _login_failures.get(key, []) if now - t < _LOGIN_WINDOW_S]
        _login_failures[key] = recent
        if len(recent) < _LOGIN_MAX_FAILURES:
            return 0
        delay = min(_LOGIN_WINDOW_S, 30 * 2 ** (len(recent) - _LOGIN_MAX_FAILURES))
        return max(0, int(recent[-1] + delay - now))


@app.post("/api/auth/login", response_model=PublicUser)
def login(body: LoginRequest, request: Request, response: Response) -> PublicUser:
    key = (request.client.host if request.client else "?", body.username.strip().lower())
    wait_s = _login_lockout_remaining(key)
    if wait_s > 0:
        raise HTTPException(
            status_code=429, detail=f"Too many failed logins. Try again in {wait_s}s."
        )
    user = user_store.authenticate(body.username, body.password)
    if user is None:
        with _login_lock:
            _login_failures.setdefault(key, []).append(time.time())
        raise HTTPException(status_code=401, detail="Invalid username or password")
    with _login_lock:
        _login_failures.pop(key, None)
    token = user_store.create_session_token(user.username)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
    )
    return _public_user(user)


@app.post("/api/auth/logout")
def logout(response: Response) -> JSONResponse:
    response.delete_cookie(key=COOKIE_NAME, samesite="lax")
    return JSONResponse({"status": "logged_out"})


@app.get("/api/auth/me", response_model=PublicUser)
def auth_me(user: UserRecord = Depends(get_current_user)) -> PublicUser:
    return _public_user(user)


@app.put("/api/auth/pin", response_model=PublicUser)
def auth_set_pin(body: SetPinRequest, request: Request, user: UserRecord = Depends(get_current_user)) -> PublicUser:
    """Set, change or remove your app lock PIN (your password confirms it)."""
    key = ("pin-set:" + (request.client.host if request.client else "?"), user.username)
    wait_s = _login_lockout_remaining(key)
    if wait_s > 0:
        raise HTTPException(status_code=429, detail=f"Too many wrong passwords. Try again in {wait_s}s.")
    if user_store.authenticate(user.username, body.password) is None:
        with _login_lock:
            _login_failures.setdefault(key, []).append(time.time())
        raise HTTPException(status_code=403, detail="Wrong password")
    with _login_lock:
        _login_failures.pop(key, None)
    try:
        rec = user_store.set_pin(user.username, body.pin)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _public_user(rec)


_PIN_MAX_FAILURES = 5
_pin_failures: dict[str, int] = {}


@app.post("/api/auth/pin/verify")
def auth_verify_pin(body: PinRequest, response: Response, user: UserRecord = Depends(get_current_user)) -> JSONResponse:
    """Unlock the app. Too many wrong PINs sign you out (sign in again with your password)."""
    if not user.pin_hash:
        return JSONResponse({"ok": True})
    if user_store.verify_pin(user.username, body.pin):
        with _login_lock:
            _pin_failures.pop(user.username, None)
        return JSONResponse({"ok": True})
    with _login_lock:
        n = _pin_failures.get(user.username, 0) + 1
        _pin_failures[user.username] = n
    if n >= _PIN_MAX_FAILURES:
        with _login_lock:
            _pin_failures.pop(user.username, None)
        out = JSONResponse(
            {"detail": "Too many wrong PINs. Sign in again with your password."}, status_code=423
        )
        out.delete_cookie(key=COOKIE_NAME, samesite="lax")
        return out
    left = _PIN_MAX_FAILURES - n
    return JSONResponse(
        {"detail": f"Wrong PIN ({left} {'try' if left == 1 else 'tries'} left)"}, status_code=401
    )


class CreateApiKeyRequest(BaseModel):
    name: str = ""


class CreatedApiKey(PublicApiKey):
    key: str  # shown once


def _public_key(k: Any) -> PublicApiKey:
    return PublicApiKey(
        id=k.id, name=k.name, created_at=k.created_at, last_used_at=k.last_used_at,
        hint=f"spl_{k.id}_…",
    )


# Personal API keys for the MCP server. These routes take the browser session only, so
# a key can never be used to make or list keys.
@app.get("/api/auth/api-keys", response_model=list[PublicApiKey])
def list_api_keys(user: UserRecord = Depends(get_current_user)) -> list[PublicApiKey]:
    return [_public_key(k) for k in user.api_keys]


@app.post("/api/auth/api-keys", response_model=CreatedApiKey)
def create_api_key(body: CreateApiKeyRequest, user: UserRecord = Depends(get_current_user)) -> CreatedApiKey:
    try:
        key, token = user_store.create_api_key(user.username, body.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return CreatedApiKey(**_public_key(key).model_dump(), key=token)


@app.delete("/api/auth/api-keys/{key_id}")
def revoke_api_key(key_id: str, user: UserRecord = Depends(get_current_user)) -> JSONResponse:
    if not user_store.revoke_api_key(user.username, key_id):
        raise HTTPException(status_code=404, detail="Key not found")
    return JSONResponse({"revoked": key_id})


@app.get("/api/admin/users", response_model=list[PublicUser])
def admin_list_users(_: UserRecord = Depends(require_admin)) -> list[PublicUser]:
    all_scenes = storage.list_all()
    counts: dict[str, int] = {}
    for s in all_scenes:
        counts[s.owner] = counts.get(s.owner, 0) + 1
    return [
        _public_user(u, counts.get(u.username, 0))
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


@app.get("/api/system/stats")
def system_stats(user: UserRecord = Depends(get_current_user)) -> dict[str, Any]:
    """Live GPU / CPU / RAM / disk figures for the monitor overlay, plus what each GPU
    is working on (scene names only for the requesting user's own scenes)."""
    stats = sysstats.collect(settings.CACHE_DIR, settings.DATA_DIR)
    jobs: dict[str, list[dict[str, Any]]] = {}
    for rec in storage.list_all():
        if rec.status != "running" or rec.id not in _cancel_events:
            continue
        gpu = str(rec.params.get("gpu_slot") or f"local:{int(rec.params.get('gpu_index') or 0)}")
        own = rec.owner == user.username
        jobs.setdefault(gpu, []).append({
            "name": rec.name if own else "another user's scene",
            "backend": rec.backend,
            "stage": rec.stage if own else "",
            "progress": rec.progress,
        })
    for gpu in stats["gpus"]:
        gpu["id"] = f"local:{gpu['index']}"
        gpu["node"] = None
    for name in list(gpu_settings.nodes):  # remote nodes' GPUs, live
        remote = gpu_settings.node_stats(name)
        for g in (remote or {}).get("gpus", []):
            stats["gpus"].append({**g, "id": f"node:{name}:{g['index']}", "node": name})
    for gpu in stats["gpus"]:
        gpu["jobs"] = jobs.get(gpu["id"], [])
        gpu["queued"] = max(0, _gpu_load.get(gpu["id"], 0) - len(gpu["jobs"]))
        gpu["enabled"] = gpu["id"] not in gpu_settings.disabled
    return stats


@app.get("/api/system", response_model=SystemInfo)
def system_info(_: UserRecord = Depends(get_current_user)) -> SystemInfo:
    cuda_available, _ = detect_gpus()
    gpus = [g for g in _gpu_slots() if g.enabled]  # what the upload form may pick from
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
        media_folder=media.root() is not None,
    )


class NodeRequest(BaseModel):
    name: str
    url: str
    token: str


class GpuEnableRequest(BaseModel):
    disabled: list[str]


def _gpu_admin_view() -> dict[str, Any]:
    nodes = []
    for name, cfg in gpu_settings.nodes.items():
        st = gpu_settings.state.get(name)
        nodes.append({
            "name": name, "url": cfg.url, "online": bool(st and st.online), "error": st.error if st else None,
            "backends": {k: v for k, v in (st.backends if st else {}).items() if v},
        })
    return {"slots": [g.model_dump() for g in _gpu_slots()], "nodes": nodes}


@app.get("/api/admin/gpus")
def admin_gpus(_: UserRecord = Depends(require_admin)) -> dict[str, Any]:
    """Every GPU (this server's and each node's) with its enabled flag, and the nodes."""
    return _gpu_admin_view()


@app.put("/api/admin/gpus")
def admin_set_gpus(body: GpuEnableRequest, _: UserRecord = Depends(require_admin)) -> dict[str, Any]:
    """Which GPUs generation may use (Auto picks among the enabled ones)."""
    gpu_settings.set_disabled(body.disabled)
    return _gpu_admin_view()


@app.post("/api/admin/nodes")
def admin_add_node(body: NodeRequest, _: UserRecord = Depends(require_admin)) -> dict[str, Any]:
    """Add (or update) a GPU node: it is contacted first, so a wrong URL / token fails here."""
    try:
        gpu_settings.add_node(body.name, body.url, body.token)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _gpu_admin_view()


@app.delete("/api/admin/nodes/{name}")
def admin_remove_node(name: str, _: UserRecord = Depends(require_admin)) -> dict[str, Any]:
    if not gpu_settings.remove_node(name):
        raise HTTPException(status_code=404, detail="No such node.")
    return _gpu_admin_view()


@app.get("/api/media/list")
def media_list(path: str = "", offset: int = 0, _: UserRecord = Depends(get_current_user)) -> dict:
    """Folders and photos/videos in the mounted media folder (read-only)."""
    try:
        return media.listing(path, max(0, offset))
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/media/thumb")
def media_thumb(path: str, _: UserRecord = Depends(get_current_user)) -> FileResponse:
    try:
        out = media.thumbnail(path)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@app.get("/api/media/file")
def media_file(path: str, _: UserRecord = Depends(get_current_user)) -> FileResponse:
    """The original file (used to preview a picked video)."""
    try:
        src = media.resolve(path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not src.is_file() or media.kind_of(src) is None:
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(src)


def _media_source(media_path: str, allowed: set[str]) -> Path:
    """A picked server-folder file, validated."""
    try:
        src = media.resolve(media_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not src.is_file() or src.suffix.lower() not in allowed:
        raise HTTPException(status_code=400, detail="That file isn't a supported photo or video.")
    return src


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


def _queue_scene(
    scene_id: str,
    image_path: Path,
    backend_id: str,
    name: str,
    owner: str,
    params: dict[str, Any],
    kind: str = "image",
) -> SceneRecord:
    record = SceneRecord(
        id=scene_id,
        name=name,
        owner=owner,
        backend=backend_id,
        kind=kind,  # type: ignore[arg-type]
        source_video_url=f"/api/scenes/{scene_id}/source" if kind == "video" else None,
        status="queued",
        created_at=datetime.now(timezone.utc),
        image_url=f"/api/scenes/{scene_id}/image",
        camera=BACKENDS[backend_id].default_camera,
        params=params,
    )
    gpu = _resolve_slot(params.get("gpu_requested", ""), backend_id)
    params["gpu_slot"] = gpu
    params["gpu_index"] = parse_slot(gpu)[1]
    if parse_slot(gpu)[0]:
        params["gpu_node"] = parse_slot(gpu)[0]
    record.params = params
    storage.save(record)
    _cancel_events[scene_id] = threading.Event()
    with _queue_lock:
        executor = _gpu_executors.get(gpu)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"splatter-gpu{gpu}")
            _gpu_executors[gpu] = executor
        _gpu_load[gpu] = _gpu_load.get(gpu, 0) + 1

    def _job() -> None:
        try:
            _run_generation_job(scene_id, backend_id, image_path)
        finally:
            with _queue_lock:
                _gpu_load[gpu] = max(0, _gpu_load.get(gpu, 1) - 1)

    executor.submit(_job)
    return record


def _gpu_slots() -> list[GpuInfo]:
    """Every GPU generation could use: this server's, then each node's."""
    _, local = detect_gpus()
    slots = []
    for g in local:
        sid = f"local:{g.index}"
        slots.append(g.model_copy(update={"id": sid, "enabled": sid not in gpu_settings.disabled}))
    for name in gpu_settings.nodes:
        st = gpu_settings.state.get(name)
        for g in (st.gpus if st else []):
            sid = f"node:{name}:{int(g.get('index', 0))}"
            slots.append(GpuInfo(
                index=int(g.get("index", 0)), name=str(g.get("name", "GPU")),
                total_vram_mb=int(g.get("total_vram_mb") or 0), free_vram_mb=g.get("free_vram_mb"),
                id=sid, node=name, online=bool(st and st.online), enabled=sid not in gpu_settings.disabled,
            ))
    return slots


def _requested_gpu(gpu: str, gpu_index: int) -> str:
    """The form's choice as a slot id ("" = Auto). `gpu_index` is the older numeric field."""
    gpu = (gpu or "").strip()
    if gpu and gpu.lower() != "auto":
        return gpu
    return f"local:{gpu_index}" if gpu_index >= 0 else ""


def _resolve_slot(requested: Any, backend_id: str) -> str:
    """A usable GPU slot. Auto: the least busy enabled + online GPU, preferring ones with the
    VRAM the backend recommends and, on a tie, this server's own GPUs."""
    if isinstance(requested, int):  # scenes from before GPU nodes
        requested = f"local:{requested}" if requested >= 0 else ""
    requested = str(requested or "")
    slots = _gpu_slots()
    if requested:
        match = next((g for g in slots if g.id == requested), None)
        if match is None:
            raise HTTPException(status_code=400, detail=f"GPU {requested} isn't available.")
        if not match.online:
            raise HTTPException(status_code=400, detail=f"GPU node '{match.node}' is offline.")
        if match.node and not gpu_settings.state.get(match.node, None).backends.get(backend_id, False):
            raise HTTPException(status_code=400, detail=f"Node '{match.node}' can't run {backend_id}.")
        return match.id
    usable = [g for g in slots if g.enabled and g.online and (
        not g.node or gpu_settings.state[g.node].backends.get(backend_id, False))]
    if not usable:
        if not slots:
            return "local:0"  # no GPUs anywhere (CPU-only server)
        if not any(g.enabled for g in slots):
            raise HTTPException(status_code=400, detail="Every GPU is switched off in Settings → GPUs.")
        raise HTTPException(status_code=400, detail="No enabled GPU is online right now.")
    need_mb = int(BACKENDS[backend_id].recommended_vram_gb * 1024 * 0.9)
    with _queue_lock:
        return min(usable, key=lambda g: (
            g.total_vram_mb < need_mb, _gpu_load.get(g.id, 0), g.node is not None, g.id)).id


def _settings_params(
    seed: int,
    prompt: str,
    gpu_index: str,  # requested GPU slot ("" = Auto); the slot is chosen when queued
    use_vlm: bool,
    vlm_model: str,
    float_overlays: bool,
    extended_parallax: bool = False,
    parallax_strength: str = "standard",
    overlay_mode: str = "",
    keep_intermediates: bool = False,
) -> dict[str, Any]:
    return {
        "seed": seed,
        "prompt": prompt.strip(),
        "gpu_requested": gpu_index,
        "use_vlm": use_vlm,
        "vlm_model": vlm_model.strip(),
        "float_overlays": float_overlays,
        "extended_parallax": extended_parallax,
        "parallax_strength": parallax_strength if parallax_strength in PARALLAX_STRENGTHS else "standard",
        # extended parallax: keep SHARP's and FlashWorld's outputs for replaying the merge
        "keep_intermediates": bool(keep_intermediates and extended_parallax),
        # "remove" | "float" | "keep" | "auto"; empty = legacy float_overlays checkbox
        "overlay_mode": overlay_mode if overlay_mode in ("remove", "float", "keep", "auto")
        else ("float" if float_overlays else "auto"),
    }


@app.post("/api/scenes/generate", response_model=SceneRecord)
async def generate_scene(
    file: UploadFile | None = File(default=None),
    media_path: str = Form(default=""),
    backend: str = Form(default=""),
    name: str = Form(default=""),
    prompt: str = Form(default=""),
    seed: int = Form(default=23),
    gpu_index: int = Form(default=-1),
    gpu: str = Form(default=""),  # GPU slot id ("local:0", "node:desk:0"); "" = Auto
    use_vlm: bool = Form(default=False),
    vlm_model: str = Form(default=""),
    float_overlays: bool = Form(default=True),
    extended_parallax: bool = Form(default=False),
    parallax_strength: str = Form(default="standard"),
    overlay_mode: str = Form(default=""),
    keep_intermediates: bool = Form(default=False),
    user: UserRecord = Depends(get_current_user),
) -> SceneRecord:
    chosen_backend_id = _resolve_backend(backend)

    if media_path:
        src = _media_source(media_path, IMAGE_EXTS)
        original_name = src.name
        ext = src.suffix.lower()
        scene_id = uuid.uuid4().hex[:12]
        image_path = storage.scene_dir(scene_id) / f"input{ext}"
        await asyncio.to_thread(shutil.copyfile, src, image_path)
    else:
        if file is None:
            raise HTTPException(status_code=400, detail="Send a photo or pick one from the server folder.")
        original_name = file.filename or "image.png"
        ext = Path(original_name).suffix.lower()
        if ext not in IMAGE_EXTS:
            raise HTTPException(
                status_code=400,
                detail="Unsupported image format. Please upload PNG, JPG, or WEBP.",
            )

        max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
        content = await file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum size of {settings.MAX_UPLOAD_MB} MB.",
            )

        scene_id = uuid.uuid4().hex[:12]
        scene_dir = storage.scene_dir(scene_id)
        image_path = scene_dir / f"input{ext}"
        image_path.write_bytes(content)

    params = _settings_params(
        seed, prompt, _requested_gpu(gpu, gpu_index), use_vlm, vlm_model, float_overlays,
        extended_parallax, parallax_strength, overlay_mode, keep_intermediates,
    )
    return _queue_scene(
        scene_id,
        image_path,
        chosen_backend_id,
        name.strip() or Path(original_name).stem,
        user.username,
        params,
    )


VIDEO_BACKENDS = {"3d_video": "sharp_video", "orbit": "video_orbit"}
ORBIT_MAX_S = 30.0


def _video_params(
    fps: int, start_s: float, duration_s: float, density: str, focal_35mm: float, gpu_index: str,
    video_mode: str = "3d_video", orbit_frames: int = 48, iterations: int = 5000,
    train_res: int = 960, subject_only: bool = True,
    clean_edges: bool = True, bg_fill: bool = True, stable_depth: bool = True,
    target_splats: int = 500_000, orbit_background: str = "", video_background: str = "keep",
) -> dict[str, Any]:
    orbit = video_mode == "orbit"
    # Orbit videos: "remove" (subject only), "keep" (backdrop behind the subject) or
    # "scene" (everything as real 3D). Older clients only send subject_only.
    background = orbit_background if orbit_background in ("remove", "keep", "scene") else (
        "remove" if subject_only else "scene"
    )
    return {
        "background": background,
        "clean_edges": bool(clean_edges),
        "bg_fill": bool(bg_fill),
        "stable_depth": bool(stable_depth),
        # 3D video: "keep" the background or "remove" it (subject only)
        "video_background": "remove" if video_background == "remove" and not orbit else "keep",
        "video_mode": "orbit" if orbit else "3d_video",
        "orbit_frames": max(16, min(96, int(orbit_frames))),
        "iterations": max(1500, min(10000, int(iterations))),
        "train_res": max(512, min(1280, int(train_res))),
        "subject_only": background == "remove",
        "fps": max(1, min(30, int(fps))),
        "start_s": max(0.0, float(start_s)),
        "duration_s": max(0.5, min(ORBIT_MAX_S if orbit else MAX_DURATION_S, float(duration_s))),
        "density": density if density in ("light", "standard", "dense", "custom") else "standard",
        "target_splats": max(20_000, min(1_179_648, int(target_splats))),
        "focal_35mm": max(10.0, min(200.0, float(focal_35mm))),
        "gpu_requested": gpu_index,
    }


def _extract_thumbnail(video_path: Path, start_s: float, out_path: Path) -> None:
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{start_s:.3f}", "-i", str(video_path), "-frames:v", "1",
            "-vf", "scale='min(960,iw)':-2", "-q:v", "3", str(out_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0 or not out_path.exists():
        raise HTTPException(
            status_code=400,
            detail="Could not read that video (or the start time is past its end).",
        )


def _queue_video_scene(
    scene_id: str, video_path: Path, name: str, owner: str, params: dict[str, Any]
) -> SceneRecord:
    backend_id = VIDEO_BACKENDS.get(params.get("video_mode", "3d_video"), "sharp_video")
    _resolve_backend(backend_id)
    _extract_thumbnail(video_path, params["start_s"], video_path.parent / "input.jpg")
    # kind must be set before the job is queued: the worker loads the record once and
    # its later saves would otherwise drop it.
    return _queue_scene(scene_id, video_path, backend_id, name, owner, params, kind="video")


@app.post("/api/scenes/generate-video", response_model=SceneRecord)
async def generate_video_scene(
    file: UploadFile | None = File(default=None),
    media_path: str = Form(default=""),
    name: str = Form(default=""),
    fps: int = Form(default=24),
    start_s: float = Form(default=0.0),
    duration_s: float = Form(default=MAX_DURATION_S),
    density: str = Form(default="standard"),
    focal_35mm: float = Form(default=28.0),
    gpu_index: int = Form(default=-1),
    gpu: str = Form(default=""),  # GPU slot id ("local:0", "node:desk:0"); "" = Auto
    video_mode: str = Form(default="3d_video"),
    orbit_frames: int = Form(default=48),
    iterations: int = Form(default=5000),
    train_res: int = Form(default=960),
    subject_only: bool = Form(default=True),
    orbit_background: str = Form(default=""),
    clean_edges: bool = Form(default=True),
    bg_fill: bool = Form(default=True),
    stable_depth: bool = Form(default=True),
    target_splats: int = Form(default=500_000),
    video_background: str = Form(default="keep"),
    user: UserRecord = Depends(get_current_user),
) -> SceneRecord:
    src = _media_source(media_path, VIDEO_EXTS) if media_path else None
    if src is None and file is None:
        raise HTTPException(status_code=400, detail="Send a video or pick one from the server folder.")
    original_name = src.name if src is not None else (file.filename or "clip.mp4")  # type: ignore[union-attr]
    ext = Path(original_name).suffix.lower()
    if ext not in VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported video. Use MP4, MOV, WEBM or MKV.")
    max_bytes = settings.MAX_VIDEO_MB * 1024 * 1024
    scene_id = uuid.uuid4().hex[:12]
    video_path = storage.scene_dir(scene_id) / f"source{ext}"
    try:
        if src is not None:
            # from the server's own media folder: no upload size limit applies
            await asyncio.to_thread(shutil.copyfile, src, video_path)
        else:
            # Stream to disk in chunks rather than holding up to MAX_VIDEO_MB in memory
            written = 0
            with video_path.open("wb") as fh:
                while chunk := await file.read(1024 * 1024):  # type: ignore[union-attr]
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Video exceeds maximum size of {settings.MAX_VIDEO_MB} MB.",
                        )
                    fh.write(chunk)
        params = _video_params(
            fps, start_s, duration_s, density, focal_35mm, _requested_gpu(gpu, gpu_index),
            video_mode, orbit_frames, iterations, train_res, subject_only,
            clean_edges, bg_fill, stable_depth, target_splats, orbit_background,
            video_background,
        )
        # ffmpeg thumbnail runs off the event loop
        return await asyncio.to_thread(
            _queue_video_scene,
            scene_id, video_path, name.strip() or Path(original_name).stem, user.username, params,
        )
    except HTTPException:
        storage.delete(scene_id)
        raise


@app.post("/api/scenes/{scene_id}/retry", response_model=SceneRecord)
async def retry_scene(
    scene_id: str,
    backend: str = Form(default=""),
    name: str = Form(default=""),
    prompt: str = Form(default=""),
    seed: int = Form(default=23),
    iterations: int = Form(default=5000),
    gpu_index: int = Form(default=-1),
    gpu: str = Form(default=""),  # GPU slot id ("local:0", "node:desk:0"); "" = Auto
    use_vlm: bool = Form(default=False),
    vlm_model: str = Form(default=""),
    float_overlays: bool = Form(default=True),
    subject_only: bool = Form(default=True),
    orbit_background: str = Form(default=""),
    extended_parallax: bool = Form(default=False),
    parallax_strength: str = Form(default="standard"),
    overlay_mode: str = Form(default=""),
    keep_intermediates: bool = Form(default=False),
    fps: int = Form(default=24),
    start_s: float = Form(default=0.0),
    duration_s: float = Form(default=MAX_DURATION_S),
    density: str = Form(default="standard"),
    focal_35mm: float = Form(default=28.0),
    video_mode: str = Form(default=""),
    orbit_frames: int = Form(default=48),
    train_res: int = Form(default=960),
    clean_edges: bool = Form(default=True),
    bg_fill: bool = Form(default=True),
    stable_depth: bool = Form(default=True),
    target_splats: int = Form(default=500_000),
    video_background: str = Form(default="keep"),
    user: UserRecord = Depends(get_current_user),
) -> SceneRecord:
    """Re-run a scene's input photo or video as a NEW scene with new settings, leaving
    the original untouched for comparison."""
    source = _get_owned_scene(scene_id, user)
    if source.kind == "video":
        src_video = _source_video_path(scene_id)
        if src_video is None:
            raise HTTPException(status_code=400, detail="Original video is missing.")
        mode = video_mode or ("orbit" if source.backend == "video_orbit" else "3d_video")
        _resolve_backend(VIDEO_BACKENDS.get(mode, "sharp_video"))
        new_id = uuid.uuid4().hex[:12]
        video_path = storage.scene_dir(new_id) / src_video.name
        shutil.copy2(src_video, video_path)
        params = _video_params(
            fps, start_s, duration_s, density, focal_35mm, _requested_gpu(gpu, gpu_index),
            mode, orbit_frames, iterations, train_res, subject_only,
            clean_edges, bg_fill, stable_depth, target_splats, orbit_background,
            video_background,
        )
        params["retry_of"] = scene_id
        try:
            return await asyncio.to_thread(
                _queue_video_scene, new_id, video_path, name.strip() or source.name,
                user.username, params,
            )
        except HTTPException:
            storage.delete(new_id)
            raise
    src_image = storage.get_image_path(scene_id)
    if src_image is None:
        raise HTTPException(status_code=400, detail="Original input image is missing.")
    # Scenes made with a method that no longer exists retry with the default one
    chosen_backend_id = _resolve_backend(
        backend or (source.backend if source.backend in BACKENDS else "")
    )

    new_id = uuid.uuid4().hex[:12]
    new_dir = storage.scene_dir(new_id)
    image_path = new_dir / src_image.name
    shutil.copy2(src_image, image_path)

    params = _settings_params(
        seed, prompt, _requested_gpu(gpu, gpu_index), use_vlm, vlm_model, float_overlays,
        extended_parallax, parallax_strength, overlay_mode, keep_intermediates,
    )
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

    max_bytes = settings.MAX_PLY_MB * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"PLY exceeds maximum size of {settings.MAX_PLY_MB} MB."
        )
    if not content.startswith(b"ply") or b"end_header" not in content[:65536]:
        raise HTTPException(status_code=400, detail="Not a valid .ply file.")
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


DIAG_DIRS = ("seva_frames", "masks", "parallax_views", "orbit_frames")  # seva_frames: old scenes


@app.get("/api/scenes/{scene_id}/log")
def get_scene_log(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    """The scene's generation log (pipeline steps, settings, child-process output)."""
    record = _get_owned_scene(scene_id, user)
    path = storage.scene_dir(scene_id) / JOB_LOG_NAME
    if not path.exists():
        raise HTTPException(status_code=404, detail="No log for this scene (created before logs existed)")
    return FileResponse(
        path,
        media_type="text/plain; charset=utf-8",
        filename=f"{_safe_download_name(record.name)}-{scene_id}.log",
    )


@app.get("/api/scenes/{scene_id}/diagnostics.zip")
def get_scene_diagnostics(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> Response:
    """Everything useful for diagnosing a run, minus the large outputs (.ply, videos)."""
    import io
    import zipfile

    record = _get_owned_scene(scene_id, user)
    scene_dir = storage.scene_dir(scene_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("scene.json", record.model_dump_json(indent=2))
        for name in (JOB_LOG_NAME, "debug_views.jpg", "cameras.json", "background_plate.jpg"):
            if (scene_dir / name).is_file():
                zf.write(scene_dir / name, name)
        image = storage.get_image_path(scene_id)
        if image is not None:
            zf.write(image, image.name, compress_type=zipfile.ZIP_STORED)
        for sub in DIAG_DIRS:
            d = scene_dir / sub
            if d.is_dir():
                for f in sorted(d.iterdir()):
                    if f.is_file() and not f.is_symlink():
                        stored = f.suffix.lower() in {".jpg", ".jpeg", ".png"}
                        zf.write(
                            f,
                            f"{sub}/{f.name}",
                            compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED,
                        )
    filename = f"{_safe_download_name(record.name)}-{scene_id}-diagnostics.zip"
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/scenes/{scene_id}/intermediates.zip")
def get_scene_intermediates(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    """Extended parallax inputs kept for replaying the merge offline: SHARP's splats
    (sharp.npz), FlashWorld's scene (flashworld.ply), their settings, plus the photo and
    log. Replay: python -m backend.app.backends.extended_parallax replay DIR"""
    import tempfile
    import zipfile

    from starlette.background import BackgroundTask

    record = _get_owned_scene(scene_id, user)
    scene_dir = storage.scene_dir(scene_id)
    keep_dir = scene_dir / "intermediates"
    if not keep_dir.is_dir():
        raise HTTPException(status_code=404, detail="No intermediate files were kept for this scene.")
    tmp = tempfile.NamedTemporaryFile(prefix="splatter_intermediates_", suffix=".zip", delete=False)
    tmp.close()
    with zipfile.ZipFile(tmp.name, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("scene.json", record.model_dump_json(indent=2))
        for f in sorted(keep_dir.iterdir()):
            if f.is_file() and not f.is_symlink():
                zf.write(f, f"intermediates/{f.name}")
        for name in (JOB_LOG_NAME, "debug_views.jpg"):
            if (scene_dir / name).is_file():
                zf.write(scene_dir / name, name)
        image = storage.get_image_path(scene_id)
        if image is not None:
            zf.write(image, image.name)
    filename = f"{_safe_download_name(record.name)}-{scene_id}-intermediates.zip"
    return FileResponse(
        tmp.name, media_type="application/zip", filename=filename,
        background=BackgroundTask(os.unlink, tmp.name),
    )


@app.get("/api/scenes/{scene_id}/colmap.zip")
def get_scene_colmap(scene_id: str, user: UserRecord = Depends(get_current_user)) -> Response:
    """Orbit video frames + COLMAP camera model (+ subject masks), laid out for 3DGS tools
    such as LichtFeld Studio: images/, masks/, sparse/0/{cameras,images,points3D}.bin."""
    import io
    import zipfile

    record = _get_owned_scene(scene_id, user)
    scene_dir = storage.scene_dir(scene_id)
    sparse = scene_dir / "colmap_sparse"
    frames_dir = scene_dir / "orbit_frames"
    if not (sparse / "images.bin").is_file() or not frames_dir.is_dir():
        raise HTTPException(status_code=404, detail="This scene has no COLMAP project.")
    # masks/NNN.png follow the order of the frames that were kept (cameras.json)
    kept: list[str] = []
    try:
        kept = list(json.loads((scene_dir / "cameras.json").read_text(encoding="utf-8"))["frames"])
    except Exception:  # noqa: BLE001 - masks are optional
        pass
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for f in sorted(frames_dir.glob("*.jpg")):
            zf.write(f, f"images/{f.name}")
        for name in ("cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin"):
            if (sparse / name).is_file():
                zf.write(sparse / name, f"sparse/0/{name}", compress_type=zipfile.ZIP_DEFLATED)
        masks_dir = scene_dir / "masks"
        for i, frame in enumerate(kept):
            m = masks_dir / f"{i:03d}.png"
            if m.is_file():
                zf.write(m, f"masks/{Path(frame).stem}.png")
    filename = f"{_safe_download_name(record.name)}-{scene_id}-colmap.zip"
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _safe_download_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name or "scene").strip("._")
    return cleaned[:60] or "scene"


@app.get("/api/scenes/{scene_id}/orbit.mp4")
def get_scene_orbit(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    _get_owned_scene(scene_id, user)
    path = storage.get_orbit_path(scene_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Orbit preview video not found")
    return FileResponse(path, media_type="video/mp4")


def _source_video_path(scene_id: str) -> Path | None:
    for ext in VIDEO_EXTS:
        p = storage.scene_dir(scene_id) / f"source{ext}"
        if p.exists():
            return p
    return None


@app.get("/api/scenes/{scene_id}/source")
def get_scene_source_video(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    _get_owned_scene(scene_id, user)
    path = _source_video_path(scene_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Source video not found")
    return FileResponse(path)


@app.get("/api/scenes/{scene_id}/video4d/{name}")
def get_scene_video_file(
    scene_id: str, name: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    _get_owned_scene(scene_id, user)
    if not VIDEO_FILE_RE.fullmatch(name):
        raise HTTPException(status_code=404, detail="Not found")
    path = storage.scene_dir(scene_id) / VIDEO_DIR_NAME / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Not found")
    if name.endswith(".json"):
        # the manifest changes when sound is added later: always revalidate
        return FileResponse(path, media_type="application/json", headers={"Cache-Control": "no-cache"})
    media = "audio/mp4" if name.endswith(".m4a") else "application/octet-stream"
    # Frames are immutable once written: let the browser cache them for re-plays
    return FileResponse(path, media_type=media, headers={"Cache-Control": "private, max-age=86400"})


@app.post("/api/scenes/{scene_id}/video-audio")
async def add_video_audio(scene_id: str, user: UserRecord = Depends(get_current_user)) -> JSONResponse:
    """Add the source clip's sound to a 3D video made before audio was kept."""
    record = _get_owned_scene(scene_id, user)
    out_dir = storage.scene_dir(scene_id) / VIDEO_DIR_NAME
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="This scene has no 3D video.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("audio") and (out_dir / manifest["audio"]).exists():
        return JSONResponse({"audio": manifest["audio"]})
    src = _source_video_path(scene_id)
    if src is None:
        raise HTTPException(status_code=404, detail="The original clip is no longer stored for this scene.")
    fps = float(manifest.get("fps") or 24)
    duration = float(manifest.get("frame_count") or 0) / fps
    start = float((record.params or {}).get("start_s", 0.0))
    ok = await asyncio.to_thread(extract_audio, src, start, duration, out_dir / AUDIO_NAME)
    if not ok:
        raise HTTPException(status_code=422, detail="This clip has no sound.")
    manifest["audio"] = AUDIO_NAME
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest), encoding="utf-8")
    tmp.replace(manifest_path)
    return JSONResponse({"audio": AUDIO_NAME})


@app.get("/api/scenes/{scene_id}/rev/{rev}/splat.ply")
def get_scene_ply_rev(
    scene_id: str, rev: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    """Same file; the revision in the path changes whenever the splat is edited."""
    return get_scene_ply(scene_id, user)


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


@app.get("/api/scenes/{scene_id}/rev/{rev}/splat.sv16")
def get_scene_sv16_rev(
    scene_id: str, rev: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    return get_scene_sv16(scene_id, user)


@app.get("/api/scenes/{scene_id}/splat.sv16")
def get_scene_sv16(
    scene_id: str, user: UserRecord = Depends(get_current_user)
) -> FileResponse:
    """Compact copy of the splat for the lightweight phone viewer (built on first use)."""
    _get_owned_scene(scene_id, user)
    path = storage.get_ply_path(scene_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Splat .ply file not found")
    try:
        out = sv16.cached_sv16(path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return FileResponse(out, media_type="application/octet-stream")


class CameraView(BaseModel):
    initial_position: list[float] = Field(min_length=3, max_length=3)
    initial_look_at: list[float] = Field(min_length=3, max_length=3)


class SceneUpdate(BaseModel):
    name: str | None = None
    favorite: bool | None = None
    # Starting view + orbit pivot chosen in the viewer
    camera: CameraView | None = None
    # Put the generated starting view back
    reset_camera: bool | None = None


@app.patch("/api/scenes/{scene_id}", response_model=SceneRecord)
def update_scene(
    scene_id: str, body: SceneUpdate, user: UserRecord = Depends(get_current_user)
) -> SceneRecord:
    """Rename a scene, (un)mark it as a favourite, or set its starting view and pivot."""
    current = _get_owned_scene(scene_id, user)
    fields: dict[str, object] = {}
    if body.camera is not None:
        vals = body.camera.initial_position + body.camera.initial_look_at
        if not all(math.isfinite(v) and abs(v) < 1e5 for v in vals):
            raise HTTPException(status_code=400, detail="Invalid camera.")
        if math.dist(body.camera.initial_position, body.camera.initial_look_at) < 1e-6:
            raise HTTPException(status_code=400, detail="The camera can't sit on its pivot.")
        default = current.camera_default or current.camera
        fields["camera_default"] = default
        fields["camera"] = default.model_copy(update={
            "initial_position": [float(v) for v in body.camera.initial_position],
            "initial_look_at": [float(v) for v in body.camera.initial_look_at],
        })
    elif body.reset_camera and current.camera_default is not None:
        fields["camera"] = current.camera_default
        fields["camera_default"] = None
    if body.name is not None:
        name = body.name.strip()
        if not name or len(name) > 120:
            raise HTTPException(status_code=400, detail="Name must be 1-120 characters.")
        fields["name"] = name
    if body.favorite is not None:
        fields["favorite"] = bool(body.favorite)
    if not fields:
        raise HTTPException(status_code=400, detail="Nothing to update.")
    record = storage.update_user_fields(scene_id, **fields)
    if record is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    return record


class EditLayer(BaseModel):
    scene_id: str
    removed: str | None = None  # base64 packed bitmask of erased .ply rows
    matrix: list[float] | None = None  # 16 values, row-major 4x4 placement
    gain: list[float] | None = None  # RGB multiplier


class EditRequest(BaseModel):
    layers: list[EditLayer]
    mode: str = "new"  # "overwrite" (single scene, original kept) | "new"
    name: str | None = None


def _bump_ply_url(record: SceneRecord) -> None:
    """New URL after the .ply changed, so browsers don't show a cached copy."""
    rev = int(time.time() * 1000)
    record.ply_url = f"/api/scenes/{record.id}/rev/{rev}/splat.ply"


@app.post("/api/scenes/edit", response_model=SceneRecord)
def save_splat_edit(body: EditRequest, user: UserRecord = Depends(get_current_user)) -> SceneRecord:
    """Save the splat editor's result: erased splats and/or several placed splats."""
    from . import splat_edit

    if not body.layers or len(body.layers) > 8:
        raise HTTPException(status_code=400, detail="Send 1-8 layers.")
    if body.mode not in ("overwrite", "new"):
        raise HTTPException(status_code=400, detail="mode must be 'overwrite' or 'new'.")
    records: list[SceneRecord] = []
    edits: list[splat_edit.LayerEdit] = []
    for layer in body.layers:
        rec = _get_owned_scene(layer.scene_id, user)
        ply = storage.get_ply_path(rec.id)
        if rec.status != "completed" or ply is None:
            raise HTTPException(status_code=400, detail=f"Scene {rec.id} has no finished splat.")
        m = np.eye(4) if layer.matrix is None else np.asarray(layer.matrix, dtype=np.float64)
        g = np.ones(3) if layer.gain is None else np.asarray(layer.gain, dtype=np.float64)
        if m.size != 16 or g.size != 3 or not (np.all(np.isfinite(m)) and np.all(np.isfinite(g))):
            raise HTTPException(status_code=400, detail="Bad layer placement or colour.")
        records.append(rec)
        edits.append(splat_edit.LayerEdit(ply, layer.removed, m.reshape(4, 4), np.clip(g, 0.05, 5.0)))

    base = records[0]
    if body.mode == "overwrite":
        if len(edits) != 1:
            raise HTTPException(status_code=400, detail="Combined splats are saved as a new scene.")
        scene_dir = storage.scene_dir(base.id)
        original = scene_dir / "scene.original.ply"
        if not original.exists():
            shutil.copy2(edits[0].ply_path, original)  # first edit: keep the generated splat
        try:
            count = splat_edit.compose(edits, scene_dir / "scene.ply")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        base.params = {**base.params, "edited": True, "splat_count": count}
        base.ply_size_bytes = (scene_dir / "scene.ply").stat().st_size
        _bump_ply_url(base)
        storage.save(base)
        return storage.get(base.id) or base

    scene_id = uuid.uuid4().hex[:12]
    scene_dir = storage.scene_dir(scene_id)
    try:
        count = splat_edit.compose(edits, scene_dir / "scene.ply")
    except ValueError as exc:
        shutil.rmtree(scene_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    image = storage.get_image_path(base.id)
    if image is not None:
        shutil.copy2(image, scene_dir / image.name)  # thumbnail
    combined = len(records) > 1
    now = datetime.now(timezone.utc)
    default_name = (
        f"{base.name} + {records[1].name}" + (f" +{len(records) - 2}" if len(records) > 2 else "")
        if combined
        else f"{base.name} (edited)"
    )
    record = SceneRecord(
        id=scene_id,
        name=(body.name or "").strip()[:120] or default_name[:120],
        owner=user.username,
        backend="composite" if combined else base.backend,
        status="completed",
        created_at=now,
        completed_at=now,
        duration_seconds=0.0,
        image_url=f"/api/scenes/{scene_id}/image" if image is not None else None,
        ply_url=f"/api/scenes/{scene_id}/splat.ply",
        ply_size_bytes=(scene_dir / "scene.ply").stat().st_size,
        camera=base.camera,
        params={
            **({} if combined else base.params),
            "edited": True,
            "edited_from": [r.id for r in records],
            "splat_count": count,
        },
    )
    storage.save(record)
    return record


@app.post("/api/scenes/{scene_id}/revert-edits", response_model=SceneRecord)
def revert_splat_edits(scene_id: str, user: UserRecord = Depends(get_current_user)) -> SceneRecord:
    """Put back the splat as generated, before any in-place edits."""
    record = _get_owned_scene(scene_id, user)
    scene_dir = storage.scene_dir(scene_id)
    original = scene_dir / "scene.original.ply"
    if not original.exists():
        raise HTTPException(status_code=400, detail="This scene has no saved original to go back to.")
    original.replace(scene_dir / "scene.ply")
    record.params = {k: v for k, v in record.params.items() if k not in ("edited", "splat_count")}
    record.ply_size_bytes = (scene_dir / "scene.ply").stat().st_size
    _bump_ply_url(record)
    storage.save(record)
    return storage.get(scene_id) or record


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


def _queue_photo_for(
    user: UserRecord, data: bytes, ext: str, name: str, opts: dict[str, Any]
) -> SceneRecord:
    """Queue a photo as `user` (MCP): SHARP, optionally with extended parallax."""
    backend_id = _resolve_backend("sharp")
    scene_id = uuid.uuid4().hex[:12]
    image_path = storage.scene_dir(scene_id) / f"input{ext}"
    image_path.write_bytes(data)
    params = _settings_params(
        23, opts.get("prompt", ""), "", False, "", False,
        bool(opts.get("extended_parallax", True)), opts.get("parallax_strength", "standard"), "remove",
    )
    params["source"] = "mcp"
    try:
        return _queue_scene(scene_id, image_path, backend_id, name, user.username, params)
    except Exception:
        storage.delete(scene_id)
        raise


app.include_router(create_mcp_router(McpHooks(
    authenticate=user_store.verify_api_key,
    get_user=user_store.get_user,
    queue_photo=_queue_photo_for,
    list_scenes=lambda owner: storage.list_all(owner=owner),
    get_scene=storage.get,
    ply_path=storage.get_ply_path,
    sign=user_store.sign,
)))


# Serve compiled frontend static files when present (Docker / production)
if settings.FRONTEND_DIST_DIR.exists():
    assets_dir = settings.FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        # Resolve and confine to the dist dir: an unchecked join let `../` (or %2e%2e)
        # read any file, e.g. /data/.session_secret -> forged admin sessions.
        dist_root = settings.FRONTEND_DIST_DIR.resolve()
        candidate = (dist_root / full_path).resolve()
        if full_path and candidate.is_relative_to(dist_root) and candidate.is_file():
            # hashed assets can be cached; index.html must be re-checked so app web views
            # (Android / Quest) pick up a new version right after the container updates
            if candidate.name == "index.html":
                return FileResponse(candidate, headers={"Cache-Control": "no-cache"})
            return FileResponse(candidate)
        return FileResponse(dist_root / "index.html", headers={"Cache-Control": "no-cache"})
