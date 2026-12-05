"""Standalone FlashWorld worker (runs in /opt/flashworld-venv: torch 2.6 + pinned diffusers).

    /opt/flashworld-venv/bin/python flashworld_worker.py --image IMG --out-ply OUT.ply \
        --meta OUT.json --progress PROGRESS.txt [--deg 25 | --orbit] [--prompt TEXT] [--offload-vae]

FlashWorld (ICLR 2026) generates a whole 3D Gaussian scene from one image in a single
pass, given a camera path: all views come out of one model, so the fill behind people
and past the frame edges is consistent across viewpoints. We give it a 24-camera path
that sweeps left/right and up/down around the photo's viewpoint (photo = middle frame)
and export the Gaussians in the photo camera's frame with OpenCV axes (+x right, +y down,
+z forward), the same convention as Apple SHARP scenes.

--orbit instead turns the camera a full 360° around the subject. The photo is given as
both the first and the last frame (the same pose): FlashWorld is a video model at heart,
so the end of the path, far from frame 0 in time, would otherwise drift from the photo
and leave a seam where the loop closes. The scene stays frozen in time (FlashWorld
always generates static scenes).

Exit code 3 = CUDA out of memory (the caller retries with --offload-vae).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

FW_DIR = Path(os.getenv("SPLATTER_FLASHWORLD_DIR", "/opt/flashworld"))
CKPT_REPO = "imlixinyang/FlashWorld"
CKPT_REV = "6a8e88c6f88678ac098e4c82675f0aee555d6e5d"
N_FRAMES = 24
SH_C0 = 0.28209479177387814


def _rot_x(t):
    import numpy as np

    c, s = math.cos(t), math.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_y(t):
    import numpy as np

    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def plan_orbit(n: int = N_FRAMES, pivot: float = 1.0):
    """OpenGL c2w matrices for a full turn around a pivot `pivot` units in front of the
    photo camera. Frames 0 and n-1 are both the photo's pose (0° and 360°)."""
    import numpy as np

    out = []
    for i in range(n):
        rot = _rot_y(2 * math.pi * i / (n - 1))
        c2w = np.eye(4)
        c2w[:3, :3] = rot
        c2w[:3, 3] = np.array([0.0, 0.0, -pivot]) + rot @ np.array([0.0, 0.0, pivot])
        out.append(c2w)
    return out


def _quat_wxyz(m):
    import numpy as np

    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = 0.5 / math.sqrt(tr + 1.0)
        q = [0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def plan_path(deg: float, n: int = N_FRAMES, pivot: float = 1.0):
    """OpenGL c2w matrices (camera looks down -z): an S-shaped sweep around a pivot
    `pivot` units in front of the photo camera. Frame n//2 is the photo itself."""
    import numpy as np

    mid = n // 2
    theta = math.radians(deg)
    out = []
    for i in range(n):
        s = (i - mid) / mid
        rot = _rot_y(theta * s) @ _rot_x(0.5 * theta * math.sin(math.pi * s))
        c2w = np.eye(4)
        c2w[:3, :3] = rot
        c2w[:3, 3] = np.array([0.0, 0.0, -pivot]) + rot @ np.array([0.0, 0.0, pivot])
        out.append(c2w)
    return out, mid


def focal_px(img, w: int, h: int) -> float:
    """35 mm-equivalent focal length from EXIF (30 mm fallback, as Apple SHARP does)."""
    f35 = None
    try:
        exif = img.getexif()
        sub = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
        f35 = sub.get(0xA405) or exif.get(0xA405)  # FocalLengthIn35mmFilm
        if not f35:
            f = sub.get(0x920A) or exif.get(0x920A)  # FocalLength (assume 35 mm-ish if large)
            f35 = float(f) * (8.4 if f and float(f) < 10 else 1.0) if f else None
    except Exception:
        f35 = None
    f35 = float(f35) if f35 and float(f35) >= 1 else 30.0
    return f35 * math.hypot(w, h) / math.hypot(36.0, 24.0)


# FlashWorld's own loader peaks around 60 GB of system RAM (fp32 text encoder and
# transformer plus a fully read 21 GB checkpoint), which can freeze an Unraid host
# (no container memory limit, OS in RAM). With the patches below it is ~25 GB.
MIN_FREE_RAM_GB = 30.0
FIRST_RUN_DISK_GB = 50.0  # ~33 GB of downloads plus headroom


def available_ram_gb() -> float | None:
    """Free RAM visible to this container: host MemAvailable, capped by a cgroup limit."""
    avail = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 2**20
    except OSError:
        pass
    # ZFS's ARC (Unraid ZFS pools) is reported as used but is freed on demand; after
    # reading ~40 GB of model files it can hide most of the free RAM.
    try:
        arc = {}
        for line in Path("/proc/spl/kstat/zfs/arcstats").read_text().splitlines()[2:]:
            parts = line.split()
            if len(parts) == 3:
                arc[parts[0]] = int(parts[2])
        if avail is not None:
            avail += max(0, arc.get("size", 0) - arc.get("c_min", 0)) / 2**30
    except (OSError, ValueError):
        pass
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        used = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
        if limit != "max":
            room = (int(limit) - used) / 2**30
            avail = room if avail is None else min(avail, room)
    except (OSError, ValueError):
        pass
    return avail


WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def wan_transformer_without_weights(klass, torch, model_id=WAN_REPO, subfolder="transformer"):
    """Build Wan2.2's transformer from its config.json alone, with uninitialized weights.

    FlashWorld then loads its own checkpoint into it with a strict load_state_dict, which
    overwrites every weight, so Wan's 18.6 GB of transformer weights are never used and
    needn't be downloaded. Dtypes match from_pretrained(torch_dtype=bf16): bf16, except
    the modules diffusers keeps in fp32. Buffers (rope tables) are built normally.
    """
    from accelerate import init_empty_weights

    config = klass.load_config(model_id, subfolder=subfolder)
    with init_empty_weights():  # parameters on the meta device, buffers real
        model = klass.from_config(config)
    keep_fp32 = tuple(getattr(klass, "_keep_in_fp32_modules", None) or ())
    for mod_name, module in model.named_modules():
        for name, param in list(module._parameters.items()):
            if param is None:
                continue
            full = f"{mod_name}.{name}" if mod_name else name
            dtype = torch.float32 if any(k in full for k in keep_fp32) else torch.bfloat16
            module._parameters[name] = torch.nn.Parameter(
                torch.empty(param.shape, dtype=dtype), requires_grad=False
            )
    return model.eval()


def _lower_ram_loading(fw_app, torch) -> None:
    """Load FlashWorld with ~25 GB peak RAM instead of ~60 GB, without editing its code.

    - UMT5 text encoder loads in bf16 (its stored precision) instead of being expanded to
      fp32. Wan's transformer is built from its config only (FlashWorld's checkpoint
      replaces all its weights) in bf16; it is converted to fp8 right after anyway.
    - The 21 GB FlashWorld checkpoint is memory-mapped instead of read into RAM.
    """
    def force_bf16(cls):
        original = cls.from_pretrained.__func__

        def from_pretrained(klass, *args, **kwargs):
            kwargs["torch_dtype"] = torch.bfloat16
            kwargs.setdefault("low_cpu_mem_usage", True)
            return original(klass, *args, **kwargs)

        cls.from_pretrained = classmethod(from_pretrained)

    force_bf16(fw_app.UMT5EncoderModel)

    def transformer_from_config(klass, model_id, subfolder=None, **kwargs):
        return wan_transformer_without_weights(klass, torch, model_id, subfolder)

    fw_app.WanTransformer3DModel.from_pretrained = classmethod(transformer_from_config)

    original_load = torch.load

    def load(f, *args, **kwargs):
        if isinstance(f, (str, os.PathLike)) and str(f).endswith(".ckpt"):
            try:
                return original_load(f, *args, **{**kwargs, "mmap": True})
            except RuntimeError as exc:  # legacy (non-zip) checkpoints can't be mmapped
                print(f"WARN checkpoint not mmappable ({exc}); loading into RAM", flush=True)
        return original_load(f, *args, **kwargs)

    torch.load = load


VAE_DEVICE_EXPR = 'self.device if not self.offload_vae else "cpu"'
VAE_DEVICE_INIT = "        self.offload_transformer_during_vae = offload_transformer_during_vae\n"


# generate() conditions one frame on the photo; let it take a list of frame indices
# (orbit: first and last). `masks[:, idx] = 1` already works with a list.
COND_LINE = "                condition_latents[:, :, image_index] = latent\n"
COND_PATCH = (
    "                condition_latents[:, :, image_index] = "
    "latent.unsqueeze(2) if isinstance(image_index, list) else latent\n"
)


def load_patched_app():
    """Import FlashWorld's app.py with two changes, each applied only if its code is still
    there: the VAE + 3D reconstruction decoder can live on their own device
    (FLASHWORLD_VAE_DEVICE, e.g. a second GPU; upstream only offers "same GPU", ~24 GB
    peak, just over a 3090, or "CPU", very slow), and the photo can condition several
    frames. module.SPLATTER_MULTI_COND says whether the second one applied."""
    import types

    src = (FW_DIR / "app.py").read_text(encoding="utf-8")
    if src.count(VAE_DEVICE_EXPR) == 10 and src.count(VAE_DEVICE_INIT) == 1:
        src = src.replace(VAE_DEVICE_EXPR, "self.vae_device").replace(
            VAE_DEVICE_INIT,
            VAE_DEVICE_INIT
            + '        self.vae_device = os.environ.get("FLASHWORLD_VAE_DEVICE") or '
            + '(device if not offload_vae else "cpu")\n',
        )
    else:
        print("WARN FlashWorld app.py changed; split-GPU patch not applied", flush=True)
    multi = src.count(COND_LINE) == 1
    if multi:
        src = src.replace(COND_LINE, COND_PATCH)
    else:
        print("WARN FlashWorld app.py changed; the orbit can only condition its first frame", flush=True)
    module = types.ModuleType("app")
    module.__file__ = str(FW_DIR / "app.py")
    sys.modules["app"] = module
    exec(compile(src, str(FW_DIR / "app.py"), "exec"), module.__dict__)
    module.SPLATTER_MULTI_COND = multi
    return module


def free_vram_gib(torch, i: int) -> float | None:
    """Free memory on visible GPU i, or None if it can't even be opened (a GPU that is
    completely full fails here: creating the CUDA context itself runs out of memory)."""
    try:
        free, _total = torch.cuda.mem_get_info(i)
        return free / 2**30
    except RuntimeError:
        return None


def vram_report(torch) -> str:
    parts = []
    for i in range(torch.cuda.device_count()):
        free = free_vram_gib(torch, i)
        parts.append(f"cuda:{i} " + (f"{free:.1f} GiB free" if free is not None else "full (can't be opened)"))
    return ", ".join(parts) or "no CUDA device"


# The VAE + 3D decoder on the second GPU need several GB; below this, use one GPU.
SPLIT_MIN_FREE_GIB = 8.0
# Below this on the main GPU before anything loads, something else is using it.
MAIN_MIN_FREE_GIB = 4.0


def main() -> int:
    """Run the worker; any CUDA out-of-memory exits 3 so the caller tries its next mode."""
    try:
        return _main()
    except RuntimeError as exc:  # torch.OutOfMemoryError is a RuntimeError too
        if "out of memory" not in str(exc).lower():
            raise
        print(f"ERROR CUDA out of memory: {str(exc).splitlines()[0]}", flush=True)
        return 3


def _main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--out-ply", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--progress", type=Path, required=True)
    ap.add_argument("--deg", type=float, default=25.0)
    ap.add_argument("--orbit", action="store_true", help="full 360° turn around the subject")
    ap.add_argument("--prompt", type=str, default="")
    ap.add_argument("--offload-vae", action="store_true")
    ap.add_argument("--split-gpus", action="store_true", help="VAE + 3D decoder on cuda:1")
    ap.add_argument("--focal-px", type=float, default=0.0,
                    help="focal length in source-photo pixels (e.g. SHARP's), overrides EXIF")
    args = ap.parse_args()

    def progress(msg: str) -> None:
        args.progress.write_text(msg, encoding="utf-8")
        print(msg, flush=True)

    sys.path.insert(0, str(FW_DIR))
    os.chdir(FW_DIR)
    import numpy as np
    import torch
    import shutil

    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from PIL import Image, ImageOps
    from plyfile import PlyData, PlyElement

    # Refuse to start a big first download onto a nearly full disk: on Unraid the
    # appdata pool usually also holds docker.img, and filling it hangs Docker.
    # (repo, file that marks the part as downloaded, revision, approx GB)
    # (repo, file that marks the part as downloaded, revision, approx GB). Wan's
    # transformer weights aren't needed: see wan_transformer_without_weights.
    wan = WAN_REPO
    parts = (
        (CKPT_REPO, "model.ckpt", CKPT_REV, 19.5),
        (wan, "text_encoder/model-00003-of-00003.safetensors", None, 10.6),
        (wan, "vae/diffusion_pytorch_model.safetensors", None, 2.6),
    )
    missing_gb = sum(
        gb for repo, fname, rev, gb in parts
        if not isinstance(try_to_load_from_cache(repo, fname, revision=rev), str)
    )
    if missing_gb:
        cache_dir = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(cache_dir).free / 2**30
        need = missing_gb + (FIRST_RUN_DISK_GB - 32.7)
        if free < need:
            print(
                f"ERROR FlashWorld must download ~{missing_gb:.0f} GB of models but only {free:.0f} GB is free "
                f"on the model cache disk ({cache_dir}); it needs {need:.0f} GB. "
                "Free space on the pool holding appdata (it usually also holds docker.img).",
                flush=True,
            )
            return 4
        print(f"Downloading ~{missing_gb:.0f} GB of models ({free:.0f} GB free on the cache disk)", flush=True)

    avail = available_ram_gb()
    if avail is not None and avail < MIN_FREE_RAM_GB:
        print(
            f"ERROR FlashWorld needs about {MIN_FREE_RAM_GB:.0f} GB of free system RAM to load; "
            f"only {avail:.1f} GB is available. Stop other containers/VMs or add RAM.",
            flush=True,
        )
        return 4
    progress(
        "Loading FlashWorld (Wan2.2-5B"
        + (f"; downloading ~{missing_gb:.0f} GB of models first" if missing_gb else "")
        + ")"
        + (f", {avail:.0f} GB RAM free" if avail is not None else "")
        + "..."
    )
    t0 = time.time()
    print(f"VRAM at start: {vram_report(torch)}", flush=True)
    main_free = free_vram_gib(torch, 0)
    if main_free is None or main_free < MAIN_MIN_FREE_GIB:
        print(
            "ERROR CUDA out of memory before loading: the chosen GPU is busy "
            + (f"(only {main_free:.1f} GiB free)" if main_free is not None else "(completely full)")
            + "; another job or program (e.g. a VLM server) is using it",
            flush=True,
        )
        return 3
    if args.split_gpus:
        if torch.cuda.device_count() < 2:
            print("ERROR CUDA out of memory: --split-gpus needs two visible GPUs", flush=True)
            return 3
        other_free = free_vram_gib(torch, 1)
        if other_free is None or other_free < SPLIT_MIN_FREE_GIB:
            print(
                "ERROR CUDA out of memory: the second GPU is busy "
                + (f"(only {other_free:.1f} GiB free)" if other_free is not None else "(completely full)")
                + "; using one GPU instead",
                flush=True,
            )
            return 3
        os.environ["FLASHWORLD_VAE_DEVICE"] = "cuda:1"
    fw_app = load_patched_app()  # pinned FlashWorld code (+ VAE device patch)
    GenerationSystem = fw_app.GenerationSystem

    _lower_ram_loading(fw_app, torch)

    ckpt = hf_hub_download(CKPT_REPO, "model.ckpt", revision=CKPT_REV)
    try:
        system = GenerationSystem(
            ckpt_path=ckpt,
            device=torch.device("cuda"),
            offload_t5=True,
            offload_vae=args.offload_vae,
            offload_transformer_during_vae=True,
        )
    except torch.OutOfMemoryError as exc:
        print(f"ERROR CUDA out of memory while loading ({vram_report(torch)}): {str(exc).splitlines()[0]}", flush=True)
        return 3
    print(f"LOADED {time.time() - t0:.1f}s", flush=True)

    raw = Image.open(args.image)
    focal = args.focal_px if args.focal_px > 0 else focal_px(raw, *ImageOps.exif_transpose(raw).size)
    img = ImageOps.exif_transpose(raw).convert("RGB")
    w0, h0 = img.size
    # FlashWorld is trained at 480x704; portrait photos use the transposed canvas
    out_h, out_w = (480, 704) if w0 >= h0 else (704, 480)
    scale = out_h / h0 if out_h / h0 > out_w / w0 else out_w / w0
    crop_w, crop_h = int(out_w / scale), int(out_h / scale)
    left, top = (w0 - crop_w) // 2, (h0 - crop_h) // 2
    img = img.crop((left, top, left + crop_w, top + crop_h)).resize((out_w, out_h), Image.Resampling.LANCZOS)
    fx = fy = focal * scale
    cx, cy = (w0 / 2 - left) * scale, (h0 / 2 - top) * scale

    if args.orbit:
        c2ws, mid = plan_orbit(), 0
        cond = [0, N_FRAMES - 1] if getattr(fw_app, "SPLATTER_MULTI_COND", False) else 0
    else:
        c2ws, mid = plan_path(args.deg)
        cond = mid
    cams = torch.stack([
        torch.tensor([*_quat_wxyz(c[:3, :3]), *c[:3, 3], fx / out_w, fy / out_h, cx / out_w, cy / out_h],
                     dtype=torch.float32)
        for c in c2ws
    ])
    image = torch.from_numpy(np.array(img)).float().permute(2, 0, 1) / 255.0 * 2 - 1

    span = "360° orbit" if args.orbit else f"±{args.deg:.0f}°"
    progress(f"FlashWorld generating the 3D scene ({out_w}x{out_h}, {span})...")
    t1 = time.time()
    try:
        scene_params, _ref_w2c, t_norm = system.generate(cams, N_FRAMES, image, args.prompt, cond, out_h, out_w)
    except torch.OutOfMemoryError as exc:
        print(f"ERROR CUDA out of memory while generating ({vram_report(torch)}): {str(exc).splitlines()[0]}", flush=True)
        return 3
    print(f"GENERATED {time.time() - t1:.1f}s", flush=True)

    progress("Exporting Gaussians...")
    from utils import export_gaussians  # noqa: E402

    raw_ply = args.out_ply.with_suffix(".raw.ply")
    export_gaussians(scene_params.detach().cpu(), opacity_threshold=0.001, T_norm=t_norm, ply_path=str(raw_ply))
    v = PlyData.read(str(raw_ply))["vertex"].data
    raw_ply.unlink(missing_ok=True)

    # Model world = first path camera's frame (OpenGL). Map into the photo camera's frame,
    # then flip to OpenCV axes (180° about x): p' = F * inv(c2w_mid) * c2w_0 * p.
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    m = flip @ np.linalg.inv(c2ws[mid]) @ c2ws[0]
    rot = m[:3, :3]
    xyz = np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float64) @ rot.T + m[:3, 3]
    qw = np.stack([v[f"rot_{i}"] for i in range(4)], -1).astype(np.float64)
    qw /= np.maximum(np.linalg.norm(qw, axis=-1, keepdims=True), 1e-12)
    a = _quat_wxyz(rot)
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = qw[:, 0], qw[:, 1], qw[:, 2], qw[:, 3]
    quats = np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], -1)

    n = len(xyz)
    fields = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    out = np.zeros(n, dtype=[(f, "<f4") for f in fields])
    out["x"], out["y"], out["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    for i in range(3):  # keep the base colour; higher SH would need rotating too
        out[f"f_dc_{i}"] = v[f"f_dc_{i}"]
        out[f"scale_{i}"] = v[f"scale_{i}"]
    out["opacity"] = v["opacity"]
    for i in range(4):
        out[f"rot_{i}"] = quats[:, i]
    args.out_ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(out, "vertex")], text=False, byte_order="<").write(str(args.out_ply))

    # Depth of the central subject, for the viewer's orbit target
    z = xyz[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = xyz[:, 0] / z
        vv = xyz[:, 1] / z
    centre = (z > 0) & (np.abs(u) < 0.15) & (np.abs(vv) < 0.15)
    depth = float(np.median(z[centre])) if int(centre.sum()) > 50 else float(np.median(z[z > 0]))
    args.meta.write_text(json.dumps({
        "splats": int(n), "subject_depth": depth, "width": out_w, "height": out_h,
        "focal_px": fx, "deg": 360.0 if args.orbit else args.deg, "orbit": bool(args.orbit),
        "conditioned_frames": cond if isinstance(cond, list) else [cond], "offload_vae": bool(args.offload_vae),
    }), encoding="utf-8")
    print(f"DONE {n} splats, subject depth {depth:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
