"""Microsoft TRELLIS single-image to 360° 3D Gaussian Splat backend."""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from ..config import settings
from ..models import CameraPreset
from .base import SplatBackend

logger = logging.getLogger(__name__)

_SPARSE_ATTN_MISSING = (
    "TRELLIS sparse attention needs `xformers` or `flash_attn`, but neither is installed. "
    "Rebuild the `splatter:trellis` image (it installs xformers)."
)


def configure_trellis_sparse_attention() -> str | None:
    """Pick TRELLIS's sparse attention backend before `trellis.modules.sparse` is imported.

    TRELLIS sparse attention only supports xformers / flash_attn (it ignores
    ATTN_BACKEND=sdpa and silently defaults to flash_attn).
    """
    current = os.environ.get("SPARSE_ATTN_BACKEND")
    if current in ("xformers", "flash_attn") and importlib.util.find_spec(current):
        return current
    for candidate in ("xformers", "flash_attn"):
        if importlib.util.find_spec(candidate) is not None:
            os.environ["SPARSE_ATTN_BACKEND"] = candidate
            return candidate
    return None


def install_trellis_optional_stubs() -> None:
    """Install a meta_path finder that stubs unused mesh-only TRELLIS deps if absent.

    We only decode 3D Gaussians (`formats=['gaussian']`), never mesh extraction,
    so optional CUDA mesh packages (kaolin, nvdiffrast, diffoctreerast) are not needed.
    """
    import importlib.abc
    import importlib.machinery
    import sys
    import types

    stub_roots = {"kaolin", "nvdiffrast", "diffoctreerast"}
    missing_roots = {r for r in stub_roots if importlib.util.find_spec(r) is None}
    if not missing_roots:
        return

    class _StubModule(types.ModuleType):
        def __init__(self, fullname: str) -> None:
            super().__init__(fullname)
            self.__path__ = []  # Mark as package so arbitrary submodules import cleanly

        def __getattr__(self, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _StubModule(f"{self.__name__}.{name}")

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return None

    class _StubLoader(importlib.abc.Loader):
        def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
            return _StubModule(spec.name)

        def exec_module(self, module: types.ModuleType) -> None:
            pass

    class _StubFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Any = None,
            target: Any = None,
        ) -> importlib.machinery.ModuleSpec | None:
            root = fullname.split(".", 1)[0]
            if root in missing_roots:
                return importlib.machinery.ModuleSpec(
                    fullname, _StubLoader(), is_package=True
                )
            return None

    if not any(type(f).__name__ == "_StubFinder" for f in sys.meta_path):
        sys.meta_path.append(_StubFinder())


class TrellisBackend(SplatBackend):
    """Runs Microsoft TRELLIS to generate full 360° object 3D Gaussian Splats."""

    id = "trellis"
    name = "Microsoft TRELLIS"
    description = "Full 360° isolated object splat."
    recommended_vram_gb = 24
    scene_type = "object"
    default_camera = CameraPreset(
        camera_up=[0.0, 0.0, 1.0],
        initial_position=[0.0, -2.2, 0.6],
        initial_look_at=[0.0, 0.0, 0.0],
    )

    def __init__(self) -> None:
        self._pipeline: Any = None
        self._lock = threading.Lock()

    def check_availability(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("trellis") is None:
            return (
                False,
                "Requires the `trellis` Docker profile (3090s).",
            )
        if configure_trellis_sparse_attention() is None:
            return False, _SPARSE_ATTN_MISSING
        try:
            import torch

            if not torch.cuda.is_available():
                return False, "TRELLIS requires a CUDA GPU."
        except Exception as exc:
            return False, f"PyTorch CUDA check failed: {exc}"
        return True, None

    def _get_pipeline(self, gpu_index: int = 0) -> Any:
        import torch

        dev_idx = max(0, min(gpu_index, torch.cuda.device_count() - 1))
        if self._pipeline is not None:
            torch.cuda.set_device(dev_idx)
            self._pipeline.to(f"cuda:{dev_idx}")
            return self._pipeline

        os.environ.setdefault("HF_HOME", str(settings.CACHE_DIR / "huggingface"))
        os.environ.setdefault("TORCH_HOME", str(settings.CACHE_DIR / "torch"))
        os.environ.setdefault("SPCONV_ALGO", "native")
        os.environ.setdefault("ATTN_BACKEND", "sdpa")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        sparse_attn = configure_trellis_sparse_attention()
        if sparse_attn is None:
            raise RuntimeError(_SPARSE_ATTN_MISSING)

        install_trellis_optional_stubs()
        from huggingface_hub import snapshot_download
        from trellis.pipelines import TrellisImageTo3DPipeline  # type: ignore

        # TRELLIS's Pipeline.from_pretrained wraps each local sub-model load in a bare
        # `except:` and then retries `ckpts/...` as a Hugging Face repo id, turning ANY
        # real error (e.g. a missing attention backend) into a misleading 404. Import the
        # model modules up front so genuine failures raise with their real message.
        import importlib

        for mod in (
            "trellis.models.sparse_structure_vae",
            "trellis.models.sparse_structure_flow",
            "trellis.models.structured_latent_vae",
            "trellis.models.structured_latent_flow",
        ):
            importlib.import_module(mod)

        logger.info("Loading TRELLIS pipeline on cuda:%d: %s", dev_idx, settings.TRELLIS_MODEL_ID)
        torch.cuda.set_device(dev_idx)
        # Download repo snapshot locally so TRELLIS loads sub-ckpts from disk
        # (avoids huggingface_hub>=1.0 404 bug on relative 'ckpts/...' paths).
        local_model_dir = snapshot_download(repo_id=settings.TRELLIS_MODEL_ID)
        pipeline = TrellisImageTo3DPipeline.from_pretrained(local_model_dir)
        pipeline.to(f"cuda:{dev_idx}")
        self._pipeline = pipeline
        return self._pipeline

    def generate(
        self,
        image_path: Path,
        output_ply_path: Path,
        params: dict[str, Any] | None = None,
    ) -> None:
        available, reason = self.check_availability()
        if not available:
            raise RuntimeError(reason or "TRELLIS backend is not available.")

        params = params or {}
        progress_cb = params.get("_progress_cb")
        seed = int(params.get("seed", 1))
        sparse_steps = int(params.get("sparse_steps", 12))
        slat_steps = int(params.get("slat_steps", 12))
        gpu_index = int(params.get("gpu_index", 0))

        with self._lock:
            import torch

            if callable(progress_cb):
                progress_cb(20, "Loading Microsoft TRELLIS pipeline...")
            pipeline = self._get_pipeline(gpu_index=gpu_index)
            if callable(progress_cb):
                progress_cb(45, "Generating 360° 3D Gaussians...")
            image = Image.open(image_path).convert("RGBA")
            outputs = pipeline.run(
                image,
                seed=seed,
                formats=["gaussian"],
                sparse_structure_sampler_params={"steps": sparse_steps},
                slat_sampler_params={"steps": slat_steps},
            )
            gaussians = outputs.get("gaussian")
            if not gaussians:
                raise RuntimeError("TRELLIS did not return Gaussian splat outputs.")

            output_ply_path.parent.mkdir(parents=True, exist_ok=True)
            gaussians[0].save_ply(str(output_ply_path))

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
