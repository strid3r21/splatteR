"""Remote GPU nodes for the splatteR server: settings, health and running jobs on them.

GPUs are addressed as slots: "local:N" for this server's GPUs, "node:<name>:N" for GPU N
of a node (a machine running the same image with SPLATTER_ROLE=node). The admin picks
which slots generation may use; Auto chooses the least busy enabled slot with enough VRAM.
"""

from __future__ import annotations

import json
import logging
import re
import tarfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests

from .backends.base import JobCancelled

logger = logging.getLogger("splatter.remote")

NODE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,30}$")
HEALTH_EVERY_S = 10.0


@dataclass
class NodeConfig:
    name: str
    url: str
    token: str


@dataclass
class NodeState:
    online: bool = False
    error: str | None = None
    gpus: list[dict[str, Any]] = field(default_factory=list)
    backends: dict[str, bool] = field(default_factory=dict)
    checked: float = 0.0


class GpuSettings:
    """Nodes + disabled slots, stored in DATA_DIR/gpu_settings.json (admin only)."""

    def __init__(self, data_dir: Path) -> None:
        self.path = data_dir / "gpu_settings.json"
        self._lock = threading.Lock()
        self.nodes: dict[str, NodeConfig] = {}
        self.disabled: set[str] = set()
        self.state: dict[str, NodeState] = {}
        self._load()
        self._thread: threading.Thread | None = None

    # ---- persistence
    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for n in data.get("nodes", []):
            try:
                cfg = NodeConfig(name=str(n["name"]), url=str(n["url"]).rstrip("/"), token=str(n["token"]))
            except KeyError:
                continue
            self.nodes[cfg.name] = cfg
        self.disabled = {str(s) for s in data.get("disabled", [])}

    def _save(self) -> None:
        data = {
            "nodes": [{"name": n.name, "url": n.url, "token": n.token} for n in self.nodes.values()],
            "disabled": sorted(self.disabled),
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.chmod(0o600)  # node tokens
        tmp.replace(self.path)

    # ---- admin edits
    def add_node(self, name: str, url: str, token: str) -> NodeState:
        name = name.strip().lower()
        url = url.strip().rstrip("/")
        if not NODE_NAME_RE.match(name):
            raise ValueError("Name: lower-case letters, digits and dashes (e.g. 'desktop').")
        if not re.match(r"^https?://[^\s/]+", url):
            raise ValueError("URL like http://192.168.1.20:8790")
        if not token.strip():
            raise ValueError("The node's token is required (SPLATTER_NODE_TOKEN on the node).")
        cfg = NodeConfig(name=name, url=url, token=token.strip())
        state = self._check(cfg)
        if not state.online:
            raise ValueError(f"Couldn't reach the node: {state.error}")
        with self._lock:
            self.nodes[name] = cfg
            self.state[name] = state
            self._save()
        return state

    def remove_node(self, name: str) -> bool:
        with self._lock:
            if self.nodes.pop(name, None) is None:
                return False
            self.state.pop(name, None)
            self.disabled = {s for s in self.disabled if not s.startswith(f"node:{name}:")}
            self._save()
        return True

    def set_disabled(self, slots: list[str]) -> None:
        with self._lock:
            self.disabled = {str(s) for s in slots}
            self._save()

    # ---- health
    def _check(self, cfg: NodeConfig) -> NodeState:
        st = NodeState(checked=time.time())
        try:
            r = requests.get(f"{cfg.url}/node/info", headers=_auth(cfg), timeout=4)
            if r.status_code == 401:
                st.error = "the node rejected the token"
            elif r.status_code != 200:
                st.error = f"HTTP {r.status_code}: {r.text[:200]}"
            else:
                info = r.json()
                st.online = True
                st.gpus = list(info.get("gpus", []))
                st.backends = dict(info.get("backends", {}))
        except requests.RequestException as exc:
            st.error = str(exc.__class__.__name__) + (f": {exc}" if str(exc) else "")
        return st

    def refresh(self) -> None:
        for cfg in list(self.nodes.values()):
            st = self._check(cfg)
            prev = self.state.get(cfg.name)
            if prev and prev.online != st.online:
                logger.info("Node %s is now %s%s", cfg.name, "online" if st.online else "offline",
                            f" ({st.error})" if st.error else "")
            self.state[cfg.name] = st

    def start(self) -> None:
        if self._thread is not None:
            return

        def loop() -> None:
            while True:
                try:
                    self.refresh()
                except Exception:  # noqa: BLE001
                    logger.exception("node health check failed")
                time.sleep(HEALTH_EVERY_S)

        self._thread = threading.Thread(target=loop, name="splatter-nodes", daemon=True)
        self._thread.start()

    def node_stats(self, name: str) -> dict[str, Any] | None:
        cfg = self.nodes.get(name)
        st = self.state.get(name)
        if cfg is None or st is None or not st.online:
            return None
        try:
            r = requests.get(f"{cfg.url}/node/stats", headers=_auth(cfg), timeout=2)
            return r.json() if r.status_code == 200 else None
        except requests.RequestException:
            return None


def _auth(cfg: NodeConfig) -> dict[str, str]:
    return {"Authorization": f"Bearer {cfg.token}"}


def parse_slot(slot: str) -> tuple[str | None, int]:
    """("local" -> (None, i)) or (node name, i)."""
    if slot.startswith("local:"):
        return None, int(slot.split(":", 1)[1])
    if slot.startswith("node:"):
        _, name, idx = slot.split(":", 2)
        return name, int(idx)
    raise ValueError(f"bad GPU slot {slot!r}")


def _safe_extract(tar: tarfile.TarFile, dest: Path) -> int:
    dest = dest.resolve()
    n = 0
    for member in tar:
        if not member.isfile():
            continue
        target = (dest / member.name).resolve()
        if dest not in target.parents:
            raise RuntimeError(f"The node sent a file outside the scene folder: {member.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        src = tar.extractfile(member)
        if src is None:
            continue
        with target.open("wb") as fh:
            while chunk := src.read(1 << 20):
                fh.write(chunk)
        n += 1
    return n


def run_remote(
    cfg: NodeConfig,
    gpu: int,
    backend_id: str,
    input_path: Path,
    output_ply: Path,
    params: dict[str, Any],
    progress: Callable[[int, str], None],
) -> None:
    """Run one generation on a node and bring every output file into the scene folder.

    `progress` is the server's progress callback (raises JobCancelled when the user
    cancels; the node job is cancelled too). `params["_camera_override"]` and
    `params["_vlm_meta"]` are filled in from the node's result, as a local run would.
    """
    s = requests.Session()
    s.headers.update(_auth(cfg))
    base = f"{cfg.url}/node/jobs"
    clean = {k: v for k, v in params.items() if not str(k).startswith("_")}
    last_pct = 0
    tag = f"[{cfg.name}] "

    def say(pct: int, msg: str) -> None:
        nonlocal last_pct
        last_pct = pct
        progress(pct, tag + msg)

    r = s.post(base, json={"backend": backend_id, "params": clean, "input_name": input_path.name, "gpu": gpu},
               timeout=15)
    if r.status_code != 200:
        raise RuntimeError(f"Node {cfg.name} refused the job: {r.text[:300]}")
    job_id = r.json()["id"]
    try:
        say(1, f"Sending {input_path.name} to {cfg.name}...")
        with input_path.open("rb") as fh:
            r = s.put(f"{base}/{job_id}/input", data=fh, timeout=(15, 900))
        if r.status_code != 200:
            raise RuntimeError(f"Upload to node {cfg.name} failed: {r.text[:300]}")
        r = s.post(f"{base}/{job_id}/start", timeout=15)
        if r.status_code != 200:
            raise RuntimeError(f"Node {cfg.name} couldn't start the job: {r.text[:300]}")

        failures = 0
        while True:
            time.sleep(1.0)
            try:
                st = s.get(f"{base}/{job_id}", timeout=10).json()
                failures = 0
            except (requests.RequestException, ValueError):
                failures += 1
                if failures > 60:  # a minute without the node
                    raise RuntimeError(f"Lost contact with node {cfg.name}.")
                say(last_pct, "Node not answering, retrying...")
                continue
            status = st.get("status")
            if status in ("queued", "running"):
                say(int(st.get("progress") or 0), st.get("stage") or "Working...")
            elif status == "completed":
                break
            elif status == "cancelled":
                raise JobCancelled()
            else:
                raise RuntimeError(st.get("error") or f"The job failed on node {cfg.name}.")

        say(97, f"Fetching the result from {cfg.name}...")
        with s.get(f"{base}/{job_id}/result", stream=True, timeout=(15, 900)) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"Couldn't fetch the result from {cfg.name}: {resp.text[:300]}")
            resp.raw.decode_content = True
            with tarfile.open(fileobj=resp.raw, mode="r|") as tar:
                n = _safe_extract(tar, output_ply.parent)
        logger.info("Node %s job %s: %d files fetched", cfg.name, job_id, n)
        cam = params.get("_camera_override")
        if isinstance(cam, dict):
            cam.update(st.get("camera_override") or {})
        meta = params.get("_vlm_meta")
        if isinstance(meta, dict):
            meta.update(st.get("vlm_meta") or {})
            meta["gpu_node"] = cfg.name
    except JobCancelled:
        try:
            s.post(f"{base}/{job_id}/cancel", timeout=5)
        except requests.RequestException:
            pass
        raise
    finally:
        try:
            s.delete(f"{base}/{job_id}", timeout=10)
        except requests.RequestException:
            pass
