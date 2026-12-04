# syntax=docker/dockerfile:1.7

# ---- Stage 1: Build React + Three.js WebGL frontend ----
FROM node:22-slim AS frontend-builder
WORKDIR /frontend
COPY frontend/package.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# ---- Stage 2: CUDA devel + Apple ml-sharp + VGGT + gsplat + FastAPI (+ isolated model venvs) ----
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SPLATTER_DATA_DIR=/data \
    SPLATTER_CACHE_DIR=/cache \
    SPLATTER_DEFAULT_BACKEND=sharp \
    SPLATTER_FRONTEND_DIST=/app/frontend_dist \
    TORCH_HOME=/cache/torch \
    HF_HOME=/cache/huggingface \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="8.6;8.9" \
    TORCH_EXTENSIONS_DIR=/cache/torch_extensions
# TORCH_EXTENSIONS_DIR: gsplat JIT-compiles its CUDA kernels on first use (~110 s).
# Keeping the build in the persistent /cache volume means that happens once per
# torch/gsplat version instead of on every container update.

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    build-essential \
    ninja-build \
    git \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# One torch for the app env: ml-sharp pins torch==2.8.0.
# PIP_CONSTRAINT pins it for ALL later pip installs so nothing can silently swap it.
RUN printf "torch==2.8.0\ntorchvision==0.23.0\n" > /opt/pip-constraints.txt
ENV PIP_CONSTRAINT=/opt/pip-constraints.txt
RUN pip install --upgrade pip setuptools wheel && \
    pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.8.0 torchvision==0.23.0

# Install Apple ml-sharp (SHARP: single-image to 3DGS scene, ~6-8GB VRAM)
RUN git clone --depth 1 https://github.com/apple-aiml-research/ml-sharp.git /opt/ml-sharp && \
    cd /opt/ml-sharp && \
    pip install -r requirements.txt

# Shared deps: BiRefNet (transformers remote code, timm/kornia/einops), VGGT, VDA
RUN pip install einops kornia omegaconf opencv-python-headless transformers safetensors accelerate huggingface_hub

# VGGT (feed-forward camera poses + dense points) for orbit videos and moving-camera
# 3D video. --no-deps: it pins numpy<2, and its real deps
# (Pillow, huggingface_hub, einops, safetensors, opencv) are already installed.
RUN pip install --no-deps git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce && \
    python -c "from vggt.models.vggt import VGGT; from vggt.utils.pose_enc import pose_encoding_to_extri_intri; print('VGGT import verified')"

# COLMAP (pycolmap 4.x includes GLOMAP's global mapper): accurate camera poses for orbit
# videos (SIFT + sequential matching + global SfM, on the CPU). BSD-licensed.
RUN pip install "pycolmap==4.2.1" && \
    python -c "import pycolmap; assert hasattr(pycolmap, 'global_mapping'); print('pycolmap', pycolmap.__version__)"

# Video Depth Anything (temporally consistent depth for 3D video). Code Apache-2.0; the
# Large weights (CC-BY-NC-4.0, personal use) download on first use, pinned in the worker.
ARG VDA_REV=4f5ae23172ba60fd7bc11ef671cca678842c7072
RUN git clone https://github.com/DepthAnything/Video-Depth-Anything.git /opt/video-depth-anything && \
    cd /opt/video-depth-anything && git checkout ${VDA_REV} && rm -rf .git assets && \
    pip install easydict && \
    cd /opt/video-depth-anything && python -c "import sys; sys.path.insert(0, '.'); from video_depth_anything.video_depth import VideoDepthAnything; print('Video Depth Anything import OK')"

# MOSS-Image + community AnyPaint adapter (inpainting for SHARP "extended parallax").
# It needs transformers 5.x and a pinned DiffSynth-Studio, which would break the app env,
# and its DiffSynth deps need torch >= 2.10, so it gets a fully separate venv with its own
# torch (cu128 wheels, same driver requirement as the app) and no PIP_CONSTRAINT.
# Runtime code and adapter are pinned to one revision and checked against its SHA256SUMS;
# the runtime pins the base model and DMD2 weights (downloaded on first use) by revision.
ARG ANYPAINT_REV=7edba8f26d216f5260a940c6de9e43bfa52df60f
RUN python3.11 -m venv /opt/moss-venv && \
    env -u PIP_CONSTRAINT /opt/moss-venv/bin/pip install --upgrade pip && \
    env -u PIP_CONSTRAINT /opt/moss-venv/bin/pip install --index-url https://download.pytorch.org/whl/cu128 \
        "torch>=2.10" torchvision && \
    env -u PIP_CONSTRAINT /opt/moss-venv/bin/pip install "transformers==5.5.3" "peft==0.18.1" "optimum-quanto==0.2.4" \
        "accelerate>=1.12" "safetensors>=0.6" numpy "Pillow>=10.1" opencv-python-headless huggingface_hub \
        "diffsynth @ git+https://github.com/modelscope/DiffSynth-Studio.git@55fdfb23987672528d2cf71f4a9d44aba44c1863" && \
    python -c "from huggingface_hub import hf_hub_download as d; [d('yijunwang2/moss-anypaint', f, revision='${ANYPAINT_REV}', local_dir='/opt/moss-anypaint') for f in ('__init__.py','_adapters.py','anypaint.py','moss_model.py','pipeline.py','runtime_lock.json','moss_anypaint_rank32.safetensors','LICENSE','NOTICE')]" && \
    cd /opt/moss-anypaint && rm -rf .cache && printf '%s\n' \
      "4fc8bba2f0bf8b1e04fbc526b0224c917465e6bcd2642c556f8ed170d0195f83  __init__.py" \
      "0e52fcfe698cf208d79d920b7e12028c492e574291d6ba14c389be9b9bd8c419  _adapters.py" \
      "470f62b5618dce00e6276229745bfaca6345fb0d07c51f9fc0e569fea402c280  anypaint.py" \
      "26369b9224abc884af9fa6544d23ca24a9d07bcf7a39acd1b34d392070ccccbb  moss_model.py" \
      "cc93490a8392a1406cefc8d15254eae8afaf1695b8ccab829f40a29623178ca1  pipeline.py" \
      "c2df322ef7158af7b847c62290ca2862fc30e50e43d422ed7b33fd00f6586a4c  runtime_lock.json" \
      "151701bc1a4f572bb62af22e4bc2c6db5b3a755b95c1ae93ad1a388d1ec17078  moss_anypaint_rank32.safetensors" \
      | sha256sum -c - && \
    cd /opt/moss-anypaint && /opt/moss-venv/bin/python -c "import torch, transformers; print('moss torch', torch.__version__, torch.version.cuda); from diffsynth.pipelines.moss_image import MOSSImagePipeline, MOSSImageUnit_PromptEmbedder; import pipeline, moss_model, _adapters, anypaint; from optimum.quanto import qfloat8; print('AnyPaint runtime OK, transformers', transformers.__version__)" && \
    python -c "import transformers; print('system transformers', transformers.__version__)"

# FlashWorld (ICLR 2026): one photo -> consistent look-around 3DGS scene in one pass.
# Code Apache-2.0; its checkpoint (downloaded on first use, pinned in the worker) is
# CC-BY-NC-SA-4.0 (personal use). Needs torch 2.6 + a pinned diffusers commit, so it gets
# its own venv. gsplat is installed for JIT compile (cached under /cache on first run).
ARG FLASHWORLD_REV=424db4487de308a39e5137afbe85e7568a96193f
RUN git clone https://github.com/imlixinyang/FlashWorld.git /opt/flashworld && \
    cd /opt/flashworld && git checkout ${FLASHWORLD_REV} && rm -rf .git examples && \
    python3.11 -m venv /opt/flashworld-venv && \
    env -u PIP_CONSTRAINT /opt/flashworld-venv/bin/pip install --upgrade pip setuptools wheel && \
    env -u PIP_CONSTRAINT /opt/flashworld-venv/bin/pip install --index-url https://download.pytorch.org/whl/cu124 \
        torch==2.6.0 torchvision==0.21.0 && \
    env -u PIP_CONSTRAINT /opt/flashworld-venv/bin/pip install triton==3.2.0 transformers==4.57.0 \
        omegaconf==2.3.0 ninja numpy==2.2.6 einops==0.8.1 opencv-python-headless plyfile==1.1.2 \
        ftfy==6.3.1 accelerate==1.10.1 imageio av sentencepiece protobuf jaxtyping rich pandas \
        gradio==5.49.1 fastapi uvicorn huggingface_hub \
        "diffusers @ git+https://github.com/huggingface/diffusers.git@447e8322f76efea55d4769cd67c372edbf0715b8" && \
    BUILD_NO_CUDA=1 env -u PIP_CONSTRAINT /opt/flashworld-venv/bin/pip install --no-build-isolation \
        "gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@32f2a54d21c7ecb135320bb02b136b7407ae5712" && \
    cd /opt/flashworld && /opt/flashworld-venv/bin/python -c "import torch, transformers, diffusers; assert torch.__version__.startswith('2.6.0'), torch.__version__; import app, utils, quant; from app import GenerationSystem; print('FlashWorld imports OK: torch', torch.__version__, 'diffusers', diffusers.__version__)"

WORKDIR /app
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY backend/ ./backend/
COPY --from=frontend-builder /frontend/dist ./frontend_dist/
COPY docker/entry.sh ./entry.sh
COPY docker/smoke.py ./docker/smoke.py

# Build-time sanity check of the app's Python deps
RUN python -c "import torch, gsplat, vggt, timm, cv2, plyfile; assert torch.__version__.startswith('2.8.0'), torch.__version__; from backend.app.backends import BACKENDS; import backend.app.node; print('torch', torch.__version__, 'backends', sorted(BACKENDS))"

# ...and one real request through the app (fails the build if every request would 500)
RUN python docker/smoke.py && rm -rf /tmp/splatter-smoke

RUN mkdir -p /data /cache

# 8080: the app. 8790: GPU node mode (SPLATTER_ROLE=node), for lending this machine's GPUs
# to another splatteR server.
EXPOSE 8080 8790

CMD ["/app/entry.sh"]
