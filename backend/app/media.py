"""Read-only browsing of a mounted media folder (e.g. an Unraid share at /media), so
photos and videos can be turned into splats without uploading them from a phone."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

from .config import settings

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
PAGE = 300


def root() -> Path | None:
    r = settings.MEDIA_DIR
    return r if r.is_dir() else None


def resolve(rel: str) -> Path:
    """Path inside the media root; raises ValueError for anything outside it."""
    base = root()
    if base is None:
        raise ValueError("No media folder is mounted.")
    rel = (rel or "").strip().lstrip("/")
    if "\x00" in rel:
        raise ValueError("Bad path.")
    target = (base / rel).resolve()
    base_real = base.resolve()
    if target != base_real and base_real not in target.parents:
        raise ValueError("That path is outside the media folder.")
    return target


def kind_of(p: Path) -> str | None:
    ext = p.suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    return None


def listing(rel: str, offset: int = 0) -> dict:
    folder = resolve(rel)
    if not folder.is_dir():
        raise ValueError("Not a folder.")
    base = root().resolve()  # type: ignore[union-attr]
    dirs: list[str] = []
    files: list[dict] = []
    with os.scandir(folder) as it:
        for e in it:
            if e.name.startswith("."):
                continue
            try:
                if e.is_dir():
                    dirs.append(e.name)
                elif e.is_file():
                    k = kind_of(Path(e.name))
                    if k:
                        st = e.stat()
                        files.append({"name": e.name, "kind": k, "size": st.st_size, "mtime": st.st_mtime})
            except OSError:
                continue
    dirs.sort(key=str.lower)
    files.sort(key=lambda f: f["mtime"], reverse=True)  # newest first, like a camera roll
    rel_norm = str(folder.relative_to(base)) if folder != base else ""
    return {
        "path": "" if rel_norm == "." else rel_norm,
        "dirs": dirs,
        "files": files[offset: offset + PAGE],
        "total_files": len(files),
        "offset": offset,
    }


def thumbnail(rel: str) -> Path:
    """Small JPEG preview, cached under the cache volume."""
    src = resolve(rel)
    k = kind_of(src)
    if not src.is_file() or k is None:
        raise ValueError("Not a photo or video.")
    st = src.stat()
    key = hashlib.sha1(f"{src}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()
    out_dir = settings.CACHE_DIR / "media_thumbs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{key}.jpg"
    if out.exists():
        return out
    tmp = out.with_suffix(".tmp.jpg")
    if k == "image":
        from PIL import Image, ImageOps

        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im)
            im.thumbnail((360, 360))
            im.convert("RGB").save(tmp, "JPEG", quality=80)
    else:
        for seek in ("1", "0"):
            proc = subprocess.run(
                ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-ss", seek, "-i", str(src),
                 "-frames:v", "1", "-vf", "scale='min(360,iw)':-2", "-q:v", "5", str(tmp)],
                capture_output=True, timeout=60, check=False,
            )
            if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
                break
        else:
            raise ValueError("Could not read that video.")
    tmp.replace(out)
    return out
