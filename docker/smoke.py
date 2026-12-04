"""Build-time check: one real request through the app must not be a server error.

Catches dependency breakage (e.g. a FastAPI release whose middleware fails on every
request) before the image is published.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the app root
os.environ.setdefault("SPLATTER_DATA_DIR", "/tmp/splatter-smoke/data")
os.environ.setdefault("SPLATTER_CACHE_DIR", "/tmp/splatter-smoke/cache")
os.environ.setdefault("SPLATTER_MEDIA_DIR", "/tmp/splatter-smoke/media")

from backend.app.main import app  # noqa: E402


async def get(path: str) -> int:
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "path": path,
             "raw_path": path.encode(), "query_string": b"", "headers": [], "client": ("127.0.0.1", 1),
             "server": ("127.0.0.1", 8080), "scheme": "http", "root_path": ""}
    await app(scope, receive, send)
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


status = asyncio.run(get("/api/auth/me"))
print("smoke test: GET /api/auth/me ->", status)
sys.exit(0 if status < 500 else 1)
