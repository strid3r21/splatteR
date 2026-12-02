"""Persistent local file-based storage for generated scenes."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

from .config import settings
from .models import SceneRecord


class SceneStorage:
    """Stores scene metadata, input images, and generated .ply splats on disk."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self._data_dir = data_dir or settings.DATA_DIR
        self._scenes_dir = self._data_dir / "scenes"
        self._lock = threading.Lock()
        self._scenes_dir.mkdir(parents=True, exist_ok=True)
        # User edits (rename, favourite) win over a running job's copy of the record,
        # which it keeps re-saving with progress updates.
        self._user_fields: dict[str, dict[str, object]] = {}

    def scene_dir(self, scene_id: str) -> Path:
        path = self._scenes_dir / scene_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _meta_path(self, scene_id: str) -> Path:
        return self._scenes_dir / scene_id / "meta.json"

    def save(self, record: SceneRecord) -> None:
        with self._lock:
            for key, value in self._user_fields.get(record.id, {}).items():
                setattr(record, key, value)
            self.scene_dir(record.id)
            meta_path = self._meta_path(record.id)
            tmp_path = meta_path.with_suffix(".json.tmp")
            tmp_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
            tmp_path.replace(meta_path)

    def get(self, scene_id: str) -> SceneRecord | None:
        meta_path = self._meta_path(scene_id)
        if not meta_path.exists():
            return None
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            return SceneRecord.model_validate(data)
        except Exception:
            return None

    def list_all(self, owner: str | None = None) -> list[SceneRecord]:
        records: list[SceneRecord] = []
        if not self._scenes_dir.exists():
            return records
        for child in self._scenes_dir.iterdir():
            if not child.is_dir():
                continue
            meta_path = child / "meta.json"
            if not meta_path.exists():
                continue
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                rec = SceneRecord.model_validate(data)
                if owner is None or rec.owner == owner:
                    records.append(rec)
            except Exception:
                continue
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    def update_user_fields(self, scene_id: str, **fields: object) -> SceneRecord | None:
        """Apply user edits (name/favorite) now and to every later save of this scene."""
        record = self.get(scene_id)
        if record is None:
            return None
        with self._lock:
            self._user_fields.setdefault(scene_id, {}).update(fields)
        self.save(record)
        return self.get(scene_id)

    def delete(self, scene_id: str) -> bool:
        with self._lock:
            self._user_fields.pop(scene_id, None)
            target = self._scenes_dir / scene_id
            if not target.exists():
                return False
            shutil.rmtree(target, ignore_errors=True)
            return True

    def get_image_path(self, scene_id: str) -> Path | None:
        scene_path = self._scenes_dir / scene_id
        if not scene_path.exists():
            return None
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            candidate = scene_path / f"input{ext}"
            if candidate.exists():
                return candidate
        return None

    def get_ply_path(self, scene_id: str) -> Path | None:
        candidate = self._scenes_dir / scene_id / "scene.ply"
        return candidate if candidate.exists() else None

    def get_orbit_path(self, scene_id: str) -> Path | None:
        candidate = self._scenes_dir / scene_id / "orbit.mp4"
        return candidate if candidate.exists() else None
