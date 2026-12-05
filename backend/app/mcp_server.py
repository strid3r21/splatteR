"""MCP server: lets an AI agent turn photos into splats as one splatteR user.

Each user makes their own API key (header button "MCP"). A request authenticated with
that key acts as that user only: the scenes it creates are owned by them and appear in
their gallery alone, and the tools can only see that user's scenes. Keys can't do
anything else (no admin, no other API routes).

Transport: MCP "Streamable HTTP", stateless, JSON responses only (no SSE stream), at
POST /mcp with "Authorization: Bearer spl_...".
"""

from __future__ import annotations

import base64
import binascii
import io
import ipaddress
import json
import logging
import secrets
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urljoin, urlparse

import requests
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, UnidentifiedImageError

from .auth import UserRecord
from .config import settings
from .models import SceneRecord

logger = logging.getLogger(__name__)

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "splatteR", "title": "splatteR", "version": "1.0.0"}
LOOK_AROUND = ["subtle", "standard", "wide", "xwide", "max", "orbit"]
UPLOAD_TTL_S = 15 * 60
DOWNLOAD_TTL_S = 24 * 60 * 60
MAX_WAIT_S = 55
URL_TIMEOUT_S = 30
MAX_REDIRECTS = 3

INSTRUCTIONS = (
    "splatteR turns a photo into a 3D Gaussian splat (Apple SHARP, with FlashWorld filling "
    "what the photo can't see). Everything you create here belongs to the user whose API "
    "key you use and is visible only to them.\n"
    "- Image on the web (or a data: URL): call create_splat with image_url.\n"
    "- Image file on your machine: call get_upload_link, then upload the file with the curl "
    "command it returns (one file per link).\n"
    "- Generation takes from a few seconds (plain) to several minutes (extended parallax). "
    "Call get_splat with wait_seconds to wait for it, then give the user viewer_url. "
    "download_url fetches the .ply without signing in (valid 24 h)."
)


def _gen_props() -> dict[str, Any]:
    return {
        "name": {"type": "string", "description": "Scene name shown in the gallery (default: from the file name)."},
        "extended_parallax": {
            "type": "boolean",
            "default": True,
            "description": "Fill what the photo can't see (behind people, past the edges) with FlashWorld. "
            "Takes ~4 min on a 24 GB GPU; false gives a plain SHARP splat in seconds.",
        },
        "look_around": {
            "type": "string",
            "enum": LOOK_AROUND,
            "default": "standard",
            "description": "How far the viewer can turn with extended parallax: subtle ±15°, standard ±25°, "
            "wide ±35°, xwide ±45°, max ±60° (wider is softer at the extremes), orbit: a full 360° around "
            "the subject, its back side generated (experimental).",
        },
        "prompt": {"type": "string", "description": "Optional text describing the scene, to guide the fill."},
    }


SCENE_OUTPUT = {
    "type": "object",
    "properties": {
        "scene_id": {"type": "string"},
        "name": {"type": "string"},
        "status": {"type": "string", "enum": ["queued", "running", "completed", "failed", "cancelled"]},
        "progress": {"type": "integer"},
        "stage": {"type": ["string", "null"]},
        "error": {"type": ["string", "null"]},
        "viewer_url": {"type": "string"},
        "download_url": {"type": ["string", "null"]},
        "ply_size_bytes": {"type": ["integer", "null"]},
        "created_at": {"type": "string"},
    },
    "required": ["scene_id", "status", "viewer_url"],
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "create_splat",
        "title": "Create a splat from an image",
        "description": "Queue a photo for conversion to a 3D Gaussian splat. Give image_url (http(s) or a "
        "data: URL) or image_base64. Returns at once with the scene's id and status; follow it with get_splat. "
        "For a file on your machine use get_upload_link instead.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_url": {"type": "string", "description": "http(s) URL of a PNG/JPEG/WebP image, or a data: URL."},
                "image_base64": {"type": "string", "description": "The image file's bytes, base64-encoded."},
                "filename": {"type": "string", "description": "Original file name, used for the default scene name."},
                **_gen_props(),
            },
        },
        "outputSchema": SCENE_OUTPUT,
    },
    {
        "name": "get_upload_link",
        "title": "Get a one-time upload link",
        "description": "For an image file on your machine: returns a one-time URL (valid 15 min) and a curl "
        "command. Uploading a file to it queues the splat with the settings given here and returns the scene "
        "as JSON (scene_id, viewer_url); follow it with get_splat.",
        "inputSchema": {"type": "object", "properties": _gen_props()},
        "annotations": {"readOnlyHint": False, "idempotentHint": False},
    },
    {
        "name": "get_splat",
        "title": "Get a splat's status",
        "description": "Status, progress and links for one of your scenes. Set wait_seconds (up to 55) to wait "
        "until it finishes or fails; call again if it's still running.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene_id": {"type": "string"},
                "wait_seconds": {"type": "integer", "minimum": 0, "maximum": MAX_WAIT_S, "default": 0},
            },
            "required": ["scene_id"],
        },
        "outputSchema": SCENE_OUTPUT,
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "list_splats",
        "title": "List your splats",
        "description": "Your most recent scenes, newest first.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                "status": {"type": "string", "enum": ["queued", "running", "completed", "failed", "cancelled"]},
            },
        },
        "outputSchema": {
            "type": "object",
            "properties": {"scenes": {"type": "array", "items": SCENE_OUTPUT}},
            "required": ["scenes"],
        },
        "annotations": {"readOnlyHint": True},
    },
]


class ToolError(Exception):
    """A tool failure the agent should see (returned as isError, not a protocol error)."""


@dataclass
class _Upload:
    username: str
    options: dict[str, Any]
    expires: float


@dataclass
class McpHooks:
    """What the MCP server needs from the app (kept here to avoid an import cycle)."""

    authenticate: Callable[[str | None], UserRecord | None]
    get_user: Callable[[str], UserRecord | None]
    queue_photo: Callable[[UserRecord, bytes, str, str, dict[str, Any]], SceneRecord]
    list_scenes: Callable[[str], list[SceneRecord]]
    get_scene: Callable[[str], SceneRecord | None]
    ply_path: Callable[[str], Any]
    sign: Callable[[str], str]
    uploads: dict[str, _Upload] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


# --- helpers ---------------------------------------------------------------------------


def _base_url(request: Request) -> str:
    if settings.PUBLIC_URL:
        return settings.PUBLIC_URL.rstrip("/")
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip() or request.url.scheme
    host = request.headers.get("x-forwarded-host", "").split(",")[0].strip() or request.headers.get("host")
    return f"{proto}://{host}" if host else str(request.base_url).rstrip("/")


def _options(args: dict[str, Any]) -> dict[str, Any]:
    look = str(args.get("look_around") or "standard")
    if look not in LOOK_AROUND:
        raise ToolError(f"look_around must be one of {', '.join(LOOK_AROUND)}.")
    ext = args.get("extended_parallax", True)
    return {
        "name": str(args.get("name") or "").strip()[:120],
        "extended_parallax": ext if isinstance(ext, bool) else str(ext).lower() not in ("false", "0", "no"),
        "parallax_strength": look,
        "prompt": str(args.get("prompt") or "").strip()[:2000],
    }


def _check_host(host: str) -> None:
    """Refuse this machine and link-local / cloud-metadata addresses (LAN hosts are fine:
    splatteR is self-hosted and images often live on a NAS)."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ToolError(f"Can't resolve {host}.") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast or ip.is_reserved:
            raise ToolError(f"{host} points at an address splatteR won't fetch from ({ip}).")


def _fetch_url(url: str, max_bytes: int) -> tuple[bytes, str]:
    for _ in range(MAX_REDIRECTS + 1):
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ToolError("image_url must be an http(s) or data: URL.")
        _check_host(parsed.hostname)
        try:
            resp = requests.get(
                url, stream=True, timeout=URL_TIMEOUT_S, allow_redirects=False,
                headers={"User-Agent": "splatteR-mcp/1.0", "Accept": "image/*"},
            )
        except requests.RequestException as exc:
            raise ToolError(f"Couldn't download the image: {type(exc).__name__}.") from exc
        with resp:
            if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
                url = urljoin(url, resp.headers.get("location", ""))
                continue
            if resp.status_code != 200:
                raise ToolError(f"Downloading the image failed: HTTP {resp.status_code}.")
            data = bytearray()
            for chunk in resp.iter_content(64 * 1024):
                data += chunk
                if len(data) > max_bytes:
                    raise ToolError(f"The image is larger than {settings.MAX_UPLOAD_MB} MB.")
            name = parsed.path.rsplit("/", 1)[-1] or "image"
            return bytes(data), name
    raise ToolError("Too many redirects while downloading the image.")


def _decode_data_url(url: str) -> bytes:
    head, _, payload = url.partition(",")
    if ";base64" not in head:
        raise ToolError("data: URLs must be base64-encoded.")
    return _b64(payload)


def _b64(text: str) -> bytes:
    try:
        return base64.b64decode("".join(text.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ToolError("image_base64 is not valid base64.") from exc


def normalize_image(data: bytes) -> tuple[bytes, str]:
    """Check it's an image; keep PNG/JPEG/WebP as they are, convert anything else to PNG."""
    if not data:
        raise ToolError("The image is empty.")
    if len(data) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise ToolError(f"The image is larger than {settings.MAX_UPLOAD_MB} MB.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            if fmt in ("PNG", "JPEG", "WEBP", "MPO"):
                img.verify()
                return data, {"PNG": ".png", "WEBP": ".webp"}.get(fmt, ".jpg")
            out = io.BytesIO()
            img.convert("RGB").save(out, "PNG")
            return out.getvalue(), ".png"
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ToolError("That isn't an image splatteR can read (use PNG, JPEG or WebP).") from exc


# --- the router ------------------------------------------------------------------------


def create_mcp_router(hooks: McpHooks) -> APIRouter:
    router = APIRouter()

    def scene_out(rec: SceneRecord, base: str) -> dict[str, Any]:
        download = None
        if rec.status == "completed" and rec.ply_url:
            exp = int(time.time()) + DOWNLOAD_TTL_S
            sig = hooks.sign(f"dl|{rec.id}|{rec.owner}|{exp}")
            download = f"{base}/api/mcp/download/{rec.id}.ply?exp={exp}&sig={sig}"
        return {
            "scene_id": rec.id,
            "name": rec.name,
            "status": rec.status,
            "progress": rec.progress,
            "stage": rec.stage,
            "error": rec.error,
            "viewer_url": f"{base}/?scene={rec.id}",
            "download_url": download,
            "ply_size_bytes": rec.ply_size_bytes,
            "created_at": rec.created_at.isoformat(),
        }

    def own_scene(user: UserRecord, scene_id: str) -> SceneRecord:
        rec = hooks.get_scene(scene_id) if scene_id.isalnum() and len(scene_id) <= 32 else None
        if rec is None or rec.owner != user.username:
            raise ToolError(f"No scene '{scene_id}' in your splatteR.")
        return rec

    def queue(user: UserRecord, data: bytes, filename: str, opts: dict[str, Any]) -> SceneRecord:
        img, ext = normalize_image(data)
        name = opts.get("name") or (filename.rsplit(".", 1)[0][:120] if filename else "") or "Agent photo"
        try:
            return hooks.queue_photo(user, img, ext, name, opts)
        except HTTPException as exc:
            raise ToolError(str(exc.detail)) from exc

    # --- tools ---

    def tool_create_splat(user: UserRecord, args: dict[str, Any], base: str) -> dict[str, Any]:
        opts = _options(args)
        url = str(args.get("image_url") or "").strip()
        b64 = args.get("image_base64")
        if bool(url) == bool(b64):
            raise ToolError("Give exactly one of image_url or image_base64.")
        max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
        if url.startswith("data:"):
            data, filename = _decode_data_url(url), ""
        elif url:
            data, filename = _fetch_url(url, max_bytes)
        else:
            data, filename = _b64(str(b64)), ""
        filename = str(args.get("filename") or "") or filename
        return scene_out(queue(user, data, filename, opts), base)

    def tool_get_upload_link(user: UserRecord, args: dict[str, Any], base: str) -> dict[str, Any]:
        opts = _options(args)
        token = secrets.token_urlsafe(24)
        now = time.time()
        with hooks.lock:
            for k in [k for k, u in hooks.uploads.items() if u.expires < now]:
                hooks.uploads.pop(k, None)
            hooks.uploads[token] = _Upload(user.username, opts, now + UPLOAD_TTL_S)
        url = f"{base}/api/mcp/upload/{token}"
        return {
            "upload_url": url,
            "expires_in_seconds": UPLOAD_TTL_S,
            "curl": f'curl -sS -F "file=@/path/to/photo.jpg" {url}',
            "note": "One file per link. The response is the scene as JSON (scene_id, viewer_url); "
            "then call get_splat with wait_seconds.",
        }

    def tool_get_splat(user: UserRecord, args: dict[str, Any], base: str) -> dict[str, Any]:
        scene_id = str(args.get("scene_id") or "").strip()
        try:
            wait = max(0, min(MAX_WAIT_S, int(args.get("wait_seconds") or 0)))
        except (TypeError, ValueError):
            wait = 0
        rec = own_scene(user, scene_id)
        deadline = time.time() + wait
        while rec.status in ("queued", "running") and time.time() < deadline:
            time.sleep(min(2.0, max(0.1, deadline - time.time())))
            rec = own_scene(user, scene_id)
        return scene_out(rec, base)

    def tool_list_splats(user: UserRecord, args: dict[str, Any], base: str) -> dict[str, Any]:
        try:
            limit = max(1, min(100, int(args.get("limit") or 20)))
        except (TypeError, ValueError):
            limit = 20
        status = args.get("status")
        scenes = [s for s in hooks.list_scenes(user.username) if not status or s.status == status]
        scenes.sort(key=lambda s: s.created_at, reverse=True)
        return {"scenes": [scene_out(s, base) for s in scenes[:limit]]}

    handlers = {
        "create_splat": tool_create_splat,
        "get_upload_link": tool_get_upload_link,
        "get_splat": tool_get_splat,
        "list_splats": tool_list_splats,
    }

    # --- JSON-RPC ---

    def rpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    def handle(msg: Any, user: UserRecord, base: str) -> dict[str, Any] | None:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return rpc_error(None, -32600, "Invalid request")
        if "method" not in msg:
            return None  # a response from the client: nothing to answer
        msg_id = msg.get("id")
        method = msg["method"]
        params = msg.get("params") or {}
        if msg_id is None:
            return None  # notification (e.g. notifications/initialized)
        if method == "initialize":
            asked = str(params.get("protocolVersion") or "")
            return {"jsonrpc": "2.0", "id": msg_id, "result": {
                "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
                "instructions": INSTRUCTIONS,
            }}
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
        if method == "tools/call":
            name = params.get("name")
            fn = handlers.get(name)
            if fn is None:
                return rpc_error(msg_id, -32602, f"Unknown tool: {name}")
            args = params.get("arguments") or {}
            if not isinstance(args, dict):
                return rpc_error(msg_id, -32602, "arguments must be an object")
            try:
                out = fn(user, args, base)
                result = {
                    "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                    "structuredContent": out,
                    "isError": False,
                }
            except ToolError as exc:
                result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
            except Exception as exc:  # keep the agent informed, keep the server up
                logger.exception("MCP tool %s failed", name)
                result = {"content": [{"type": "text", "text": f"splatteR error: {exc}"}], "isError": True}
            logger.info("MCP %s: %s by %s%s", method, name, user.username, " (error)" if result["isError"] else "")
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        return rpc_error(msg_id, -32601, f"Method not found: {method}")

    def key_from(request: Request) -> str | None:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return request.headers.get("x-api-key")

    def unauthorized() -> JSONResponse:
        return JSONResponse(
            {"error": "A splatteR API key is required (Authorization: Bearer spl_...). "
                      "Make one in splatteR with the MCP button."},
            status_code=401,
            headers={"WWW-Authenticate": 'Bearer realm="splatteR"'},
        )

    def dispatch(raw: Any, user: UserRecord, base: str) -> Any:
        if isinstance(raw, list):  # JSON-RPC batch (older protocol versions)
            out = [r for r in (handle(m, user, base) for m in raw) if r is not None]
            return out or None
        return handle(raw, user, base)

    @router.post("/mcp", include_in_schema=False)
    async def mcp_post(request: Request) -> Response:
        user = await run_in_threadpool(hooks.authenticate, key_from(request))
        if user is None:
            return unauthorized()
        try:
            raw = json.loads(await request.body())
        except (ValueError, UnicodeDecodeError):
            return JSONResponse(rpc_error(None, -32700, "Parse error"), status_code=400)
        # tools download images and wait on jobs: keep that off the event loop
        reply = await run_in_threadpool(dispatch, raw, user, _base_url(request))
        return JSONResponse(reply) if reply is not None else Response(status_code=202)

    @router.get("/mcp", include_in_schema=False)
    @router.delete("/mcp", include_in_schema=False)
    def mcp_other() -> Response:
        # stateless JSON-only server: no server-initiated stream, no sessions to end
        return Response(status_code=405, headers={"Allow": "POST"})

    @router.post("/api/mcp/upload/{token}", include_in_schema=False)
    async def mcp_upload(request: Request, token: str, file: UploadFile = File(...)) -> JSONResponse:
        with hooks.lock:
            up = hooks.uploads.pop(token, None)
        if up is None or up.expires < time.time():
            raise HTTPException(status_code=404, detail="This upload link is used up or expired; ask for a new one.")
        user = hooks.get_user(up.username)
        if user is None:
            raise HTTPException(status_code=404, detail="This upload link's user no longer exists.")
        data = await file.read(settings.MAX_UPLOAD_MB * 1024 * 1024 + 1)
        try:
            rec = await run_in_threadpool(queue, user, data, file.filename or "", up.options)
        except ToolError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        logger.info("MCP upload by %s -> scene %s", up.username, rec.id)
        return JSONResponse(scene_out(rec, _base_url(request)))

    @router.get("/api/mcp/download/{scene_id}.ply", include_in_schema=False)
    def mcp_download(scene_id: str, exp: int = 0, sig: str = "") -> FileResponse:
        rec = hooks.get_scene(scene_id) if scene_id.isalnum() and len(scene_id) <= 32 else None
        if (
            rec is None
            or exp < time.time()
            or not secrets.compare_digest(sig, hooks.sign(f"dl|{rec.id}|{rec.owner}|{exp}"))
        ):
            raise HTTPException(status_code=404, detail="Link expired or invalid.")
        path = hooks.ply_path(scene_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Splat .ply file not found")
        return FileResponse(path, media_type="application/octet-stream", filename=f"{scene_id}.ply")

    return router
