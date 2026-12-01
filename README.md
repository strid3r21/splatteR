# splatteR

A Dockerized Web GUI for turning images into interactive **3D Gaussian Splats** (`.ply`) that you can orbit, pan, zoom, and export directly in your browser.

## Features

- **Model Switcher**:
  - **Apple SHARP** *(default)* — Fast single-photo 3D scene (~1s, ~6–8 GB VRAM; great on RTX 4070S 12 GB & RTX 3090).
  - **SEVA 360° Orbit** — Outside-in 360° orbit around subjects using Stability AI's **Stable Virtual Camera (SEVA)** + unified **`gsplat`** 3DGS training (fits on a single **24 GB RTX 3090**; supports optional labeled Left / Right / Back reference views; requires `HF_TOKEN`).
  - **Microsoft TRELLIS** *(optional `trellis` image)* — Full 360° isolated object Gaussian Splat (fits on a single **24 GB RTX 3090**).
  - **Quick Preview** — Instant CPU-only relief splat for viewer testing.
- **Multi-GPU Selector:** Automatically shows a **Target GPU** selector (`GPU 0` / `GPU 1`) when multiple GPUs are exposed to the container (e.g. dual RTX 3090 Unraid server).
- **Interactive WebGL 3D Viewer** (`@mkkellogg/gaussian-splats-3d` + Three.js): Orbit, pan, zoom, Auto-Orbit, Reset View, Up-Axis switcher, Fullscreen, `.ply` import/export, and source/orbit video preview.

---

## Quick Start (Local GPU — SHARP + SEVA)

```bash
docker build -f docker/Dockerfile.sharp -t splatter:sharp .
docker run -d --name splatter --restart unless-stopped --gpus all \
  -p 7077:8080 \
  -e HF_TOKEN="hf_your_token_here" \
  -v splatter_data:/data \
  -v splatter_cache:/cache \
  splatter:sharp
```

Open **http://localhost:7077**.

---

## Unraid Deployment (Dual RTX 3090 — Auto-Updates via GHCR)

Every push to `main` automatically builds and publishes updated Docker images to GitHub Container Registry:
- `ghcr.io/strid3r21/splatter:latest` / `:trellis` — Full image (SHARP + SEVA 360° Orbit + TRELLIS)
- `ghcr.io/strid3r21/splatter:sharp` — Lighter image (SHARP + SEVA 360° Orbit)

1. Ensure the **Nvidia Driver** plugin is installed on Unraid.
2. In the Unraid terminal, download the template directly to your flash drive:
   ```bash
   curl -L https://raw.githubusercontent.com/strid3r21/splatteR/main/unraid/splatter-unraid.xml \
     -o /boot/config/plugins/dockerMan/templates-user/my-splatteR.xml
   ```
3. In the Unraid Web UI, go to **Docker → Add Container → Template → `splatteR`**:
   - Paste your **Hugging Face Token** into `HF_TOKEN` (after accepting terms at `huggingface.co/stabilityai/stable-virtual-camera`).
   - Confirm **Web UI Port** is **`7077`**.
   - Leave `NVIDIA_VISIBLE_DEVICES` as `all` to pick `GPU 0` or `GPU 1` right inside the splatteR Web UI (or paste a single 3090 UUID to pin one card).
   - Click **Apply** and open **http://\<unraid-ip\>:7077**.
4. **Updating:** Whenever new commits are pushed to `main` and the GitHub Action finishes, click **Check for Updates → apply update** right from Unraid's Docker tab!
