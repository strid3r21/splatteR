"""splatteR GPU node: runs generation jobs on this machine's GPUs for a splatteR server.

Started from the same image with SPLATTER_ROLE=node (see docker/node-entry.sh). The
server sends a job (backend id + settings + the input photo / video), polls its progress,
downloads every output file as a tar and deletes the job. Each GPU runs one job at a time.

Every request needs `Authorization: Bearer $SPLATTER_NODE_TOKEN`.
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import shutil
import socket
import tarfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import sysstats
from .backends import BACKENDS
from .backends.base import JobCancelled
from .config import settings

logger = logging.getLogger("splatter.node")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

NODE_VERSION = 1
TOKEN = os.getenv("SPLATTER_NODE_TOKEN", "").strip()
NODE_NAME = (os.getenv("SPLATTER_NODE_NAME") or socket.gethostname()).strip()
JOBS_DIR = settings.DATA_DIR / "node_jobs"
JOB_TTL_S = 24 * 3600  # results nobody collected are removed after a day

app = FastAPI(title="splatteR node", version=str(NODE_VERSION))


class Job:
    def __init__(self, job_id: str, backend: str, params: dict[str, Any], input_name: str, gpu: int) -> None:
        self.id = job_id
        self.backend = backend
        self.params = params
        self.input_name = input_name
        self.gpu = gpu
        self.dir = JOBS_DIR / job_id
        self.status = "created"  # created -> queued -> running -> completed | failed | cancelled
        self.progress = 0
        self.stage = ""
        self.error: str | None = None
        self.camera_override: dict[str, Any] = {}
        self.vlm_meta: dict[str, Any] = {}
        self.cancel = threading.Event()
        self.created = time.time()

    @property
    def input_path(self) -> Path:
        return self.dir / "in" / self.input_name

    @property
    def out_dir(self) -> Path:
        return self.dir / "out"

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "progress": self.progress,
            "stage": self.stage,
            "error": self.error,
            "camera_override": self.camera_override,
            "vlm_meta": self.vlm_meta,
        }


_jobs: dict[str, Job] = {}
_lock = threading.Lock()
_executors: dict[int, ThreadPoolExecutor] = {}


def require_token(request: Request) -> None:
    if not TOKEN:
        raise HTTPException(status_code=503, detail="SPLATTER_NODE_TOKEN is not set on this node.")
    got = request.headers.get("authorization", "")
    if not hmac.compare_digest(got.encode(), f"Bearer {TOKEN}".encode()):
        raise HTTPException(status_code=401, detail="Wrong node token.")


def _gpus() -> list[dict[str, Any]]:
    try:
        import torch

        if torch.cuda.is_available():
            out = []
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                try:
                    free = int(torch.cuda.mem_get_info(i)[0] // 2**20)
                except Exception:  # noqa: BLE001
                    free = None
                out.append({"index": i, "name": props.name, "total_vram_mb": int(props.total_memory // 2**20),
                            "free_vram_mb": free})
            return out
    except Exception:  # noqa: BLE001
        pass
    return [{"index": g["index"], "name": g["name"], "total_vram_mb": int(g.get("mem_total_mb") or 0),
             "free_vram_mb": None} for g in sysstats.collect(settings.CACHE_DIR, settings.DATA_DIR)["gpus"]]


def _job(job_id: str) -> Job:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No such job on this node.")
    return job


def _cleanup_old() -> None:
    now = time.time()
    with _lock:
        for job_id, job in list(_jobs.items()):
            if job.status in ("completed", "failed", "cancelled", "created") and now - job.created > JOB_TTL_S:
                shutil.rmtree(job.dir, ignore_errors=True)
                _jobs.pop(job_id, None)
    if JOBS_DIR.is_dir():  # leftovers from before a restart
        for d in JOBS_DIR.iterdir():
            if d.name not in _jobs and now - d.stat().st_mtime > 3600:
                shutil.rmtree(d, ignore_errors=True)


def _free_gpu_memory() -> None:
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _run(job: Job) -> None:
    if job.cancel.is_set():
        job.status = "cancelled"
        return
    job.status = "running"
    job.stage = "Starting..."
    logger.info("Job %s: %s on GPU %d", job.id, job.backend, job.gpu)

    def progress(pct: int, stage: str) -> None:
        if job.cancel.is_set():
            raise JobCancelled()
        job.progress = max(0, min(100, int(pct)))
        job.stage = stage

    try:
        backend = BACKENDS.get(job.backend)
        if backend is None:
            raise RuntimeError(f"This node doesn't have the '{job.backend}' backend.")
        ok, reason = backend.check_availability()
        if not ok:
            raise RuntimeError(reason or f"'{job.backend}' is unavailable on this node.")
        params = dict(job.params)
        params["gpu_index"] = job.gpu
        params["_progress_cb"] = progress
        params["_cancel_event"] = job.cancel
        params["_camera_override"] = job.camera_override
        params["_vlm_meta"] = job.vlm_meta
        job.out_dir.mkdir(parents=True, exist_ok=True)
        backend.generate(job.input_path, job.out_dir / "scene.ply", params=params)
        job.status = "completed"
        job.progress = 100
        job.stage = "Completed"
        logger.info("Job %s completed", job.id)
    except JobCancelled:
        job.status = "cancelled"
        job.stage = "Cancelled"
        logger.info("Job %s cancelled", job.id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Job %s failed", job.id)
        job.status = "failed"
        job.error = str(exc)
    finally:
        _free_gpu_memory()


# ---------------------------------------------------------------- API


@app.get("/node/info", dependencies=[Depends(require_token)])
def info() -> dict[str, Any]:
    busy: dict[int, int] = {}
    with _lock:
        for job in _jobs.values():
            if job.status in ("queued", "running"):
                busy[job.gpu] = busy.get(job.gpu, 0) + 1
    gpus = _gpus()
    for g in gpus:
        g["jobs"] = busy.get(g["index"], 0)
    backends = {}
    for bid, backend in BACKENDS.items():
        ok, _ = backend.check_availability()
        backends[bid] = ok
    return {"name": NODE_NAME, "version": NODE_VERSION, "gpus": gpus, "backends": backends}


@app.get("/node/stats", dependencies=[Depends(require_token)])
def stats() -> dict[str, Any]:
    s = sysstats.collect(settings.CACHE_DIR, settings.DATA_DIR)
    return {"gpus": s["gpus"], "cpu": s["cpu"], "ram": s["ram"]}


class CreateJob(BaseModel):
    backend: str
    params: dict[str, Any]
    input_name: str
    gpu: int = 0


@app.post("/node/jobs", dependencies=[Depends(require_token)])
def create_job(body: CreateJob) -> dict[str, Any]:
    _cleanup_old()
    name = Path(body.input_name).name
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", name):
        raise HTTPException(status_code=400, detail="Bad input file name.")
    if body.backend not in BACKENDS:
        raise HTTPException(status_code=400, detail=f"This node doesn't have the '{body.backend}' backend.")
    ngpu = max(1, len(_gpus()))
    if not 0 <= body.gpu < ngpu:
        raise HTTPException(status_code=400, detail=f"This node has no GPU {body.gpu}.")
    params = {k: v for k, v in body.params.items() if not str(k).startswith("_")}
    job = Job(uuid.uuid4().hex[:16], body.backend, params, name, body.gpu)
    (job.dir / "in").mkdir(parents=True)
    with _lock:
        _jobs[job.id] = job
    return {"id": job.id}


@app.put("/node/jobs/{job_id}/input", dependencies=[Depends(require_token)])
async def upload_input(job_id: str, request: Request) -> dict[str, Any]:
    job = _job(job_id)
    if job.status != "created":
        raise HTTPException(status_code=409, detail="The job has already started.")
    size = 0
    with job.input_path.open("wb") as fh:
        async for chunk in request.stream():
            fh.write(chunk)
            size += len(chunk)
    return {"bytes": size}


@app.post("/node/jobs/{job_id}/start", dependencies=[Depends(require_token)])
def start_job(job_id: str) -> dict[str, Any]:
    job = _job(job_id)
    if job.status != "created":
        raise HTTPException(status_code=409, detail="The job has already started.")
    if not job.input_path.is_file():
        raise HTTPException(status_code=400, detail="Upload the input first.")
    job.status = "queued"
    job.stage = "Waiting for the GPU..."
    with _lock:
        ex = _executors.get(job.gpu)
        if ex is None:
            ex = _executors[job.gpu] = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"node-gpu{job.gpu}")
    ex.submit(_run, job)
    return job.public()


@app.get("/node/jobs/{job_id}", dependencies=[Depends(require_token)])
def job_status(job_id: str) -> dict[str, Any]:
    return _job(job_id).public()


@app.post("/node/jobs/{job_id}/cancel", dependencies=[Depends(require_token)])
def cancel_job(job_id: str) -> dict[str, Any]:
    job = _job(job_id)
    job.cancel.set()
    if job.status in ("created", "queued"):
        job.status = "cancelled"
    return job.public()


@app.get("/node/jobs/{job_id}/result", dependencies=[Depends(require_token)])
def job_result(job_id: str) -> StreamingResponse:
    """Every output file of a completed job as an uncompressed tar (paths relative to the
    scene folder)."""
    job = _job(job_id)
    if job.status != "completed":
        raise HTTPException(status_code=409, detail=f"The job is {job.status}.")

    def stream():
        # a thread writes the tar into a pipe; the response reads it a megabyte at a time
        r, w = os.pipe()

        def produce() -> None:
            try:
                with os.fdopen(w, "wb") as fw, tarfile.open(fileobj=fw, mode="w|") as tar:
                    for path in sorted(job.out_dir.rglob("*")):
                        if path.is_file() and not path.is_symlink():
                            tar.add(path, arcname=str(path.relative_to(job.out_dir)), recursive=False)
            except (BrokenPipeError, OSError):
                pass  # the server stopped reading

        threading.Thread(target=produce, daemon=True).start()
        with os.fdopen(r, "rb") as fr:
            while chunk := fr.read(1 << 20):
                yield chunk

    return StreamingResponse(stream(), media_type="application/x-tar")


@app.delete("/node/jobs/{job_id}", dependencies=[Depends(require_token)])
def delete_job(job_id: str) -> dict[str, Any]:
    job = _job(job_id)
    job.cancel.set()
    with _lock:
        _jobs.pop(job_id, None)
    if job.status not in ("running", "queued"):
        shutil.rmtree(job.dir, ignore_errors=True)
    return {"deleted": job_id}


@app.on_event("startup")
def _startup() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    _cleanup_old()
    if not TOKEN:
        logger.error("SPLATTER_NODE_TOKEN is not set: this node refuses every request until it is.")
    logger.info("splatteR node '%s' ready: GPUs %s", NODE_NAME, [g["name"] for g in _gpus()])
