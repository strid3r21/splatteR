# syntax=docker/dockerfile:1.7

# ---- Stage 1: Build React + Three.js WebGL frontend ----
FROM node:22-slim AS frontend-builder
WORKDIR /frontend
COPY frontend/package.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# ---- Stage 2: CUDA devel + Apple ml-sharp + SEVA + VGGT + gsplat + FastAPI ----
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SPLATTER_DATA_DIR=/data \
    SPLATTER_CACHE_DIR=/cache \
    SPLATTER_DEFAULT_BACKEND=seva_orbit \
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

# One torch for the whole image: ml-sharp pins torch==2.8.0 and SEVA needs >=2.6.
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

# Install Stable Virtual Camera (SEVA) for 360° outside-in orbit + gsplat 3DGS
RUN git clone --depth 1 https://github.com/Stability-AI/stable-virtual-camera.git /opt/stable-virtual-camera && \
    sed -i 's|stabilityai/stable-diffusion-2-1-base|sd2-community/stable-diffusion-2-1-base|g' /opt/stable-virtual-camera/seva/modules/autoencoder.py && \
    pip install --no-deps -e /opt/stable-virtual-camera && \
    pip install einops kornia omegaconf fire opencv-python-headless open-clip-torch transformers safetensors accelerate roma viser tyro colorama splines diffusers gradio

# VGGT (feed-forward camera pose estimation) registers extra subject photos to the main
# photo so they can condition SEVA. --no-deps: it pins numpy<2, and its real deps
# (Pillow, huggingface_hub, einops, safetensors, opencv) are already installed.
RUN pip install --no-deps git+https://github.com/facebookresearch/vggt.git@a288dd0f14786c93483e45524328726ab7b1b4ce && \
    python -c "from vggt.models.vggt import VGGT; from vggt.utils.pose_enc import pose_encoding_to_extri_intri; print('VGGT import verified')"

WORKDIR /app
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY backend/ ./backend/
COPY --from=frontend-builder /frontend/dist ./frontend_dist/

# Build-time sanity check of the SEVA pipeline's Python deps
RUN python -c "import torch, gsplat, seva, vggt, timm, cv2, plyfile; assert torch.__version__.startswith('2.8.0'), torch.__version__; from backend.app.backends import BACKENDS; print('torch', torch.__version__, 'backends', sorted(BACKENDS))"

RUN mkdir -p /data /cache

EXPOSE 8080

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8080"]
