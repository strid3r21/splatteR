# splatteR

A Dockerized Web GUI for turning images into interactive **3D Gaussian Splats** (`.ply`) that you can orbit, pan, zoom, and export directly in your browser.

## Features

- **Model Switcher**:
  - **SEVA Orbit** *(default)* — Outside-in multi-ring orbit (1–3 camera heights) around the subject using Stability AI's **Stable Virtual Camera (SEVA)** + **`gsplat`** 3DGS training. Optional extra photos of the subject (any angle) are registered with **VGGT** and condition SEVA to keep the subject's likeness. Needs ~9 GB free VRAM and `HF_TOKEN`.
    - **Subject only** *(on by default)* — the subject is cut out with **BiRefNet** (~1 GB download on first use), centred, and orbited on a plain background; the cut-outs also train the splat's transparency. A single photo's background can't be rebuilt from other angles, so this removes the floaters and dark halos it caused. Tick **Keep the photo's background as a flat backdrop** to put the original background (subject painted out) on a plane behind the subject.
  - **Apple SHARP** — Fast single-photo 3D scene (~1s, ~6–8 GB VRAM).
    - **Extended parallax** *(option)* — keeps SHARP's sharp splat for everything the photo shows and adds generated content only where SHARP has gaps (behind people and objects, past the frame edges), checked from 8 nearby viewpoints. **Fill with FlashWorld** *(default)*: the whole scene generated consistently in one pass, scale-matched to SHARP, and never placed in front of SHARP's surfaces (~4 min on a 3090; uses both GPUs when free). **Fill with MOSS AnyPaint**: 4 separately inpainted views re-run through SHARP (faster, less consistent between angles). Stretched "rubber sheet" splats at depth edges are removed once filled.
  - **FlashWorld 3D Scene** — FlashWorld (ICLR 2026, Wan2.2-5B based) generates the whole scene as 3D Gaussians from one photo in a single pass along a look-around camera path (±15/25/35°), so what's hidden behind people and past the frame edges is filled consistently across viewpoints. Exported in the photo camera's frame like SHARP, so it compares directly with SHARP in the compare view. Uses a full 24 GB GPU (auto-retries in a slow low-VRAM mode if it runs out), ~45 GB system RAM while loading, ~35 GB download on first use. Checkpoint licence is CC-BY-NC-SA-4.0: personal/non-commercial use only.
    - **Moving camera:** with *Build one 3D scene from all frames* on, VGGT recovers the camera path (48 keyframes, interpolated between), everything static is fused into one gsplat scene trained from every filmed angle (retrained without the moving parts if anything moves), and each frame adds only its moving subject, placed at that frame's camera. Pausing and looking 30–70° to the side then shows real filmed content. The player draws the static scene under every frame and can follow the original camera path (camera button) or let you look around freely.
    - **3D video options** *(all on by default)*: **fill behind people from other frames** — with a (nearly) fixed camera, the moving subject is cut out of every frame (BiRefNet), a clean background plate is built from what each frame shows behind them and splatted once, and each frame keeps only its subject on top (skipped automatically for moving cameras); **clean depth edges** — SHARP's stretched "rubber sheet" splats are removed per frame; **steady depth** — Video Depth Anything (Large, CC-BY-NC weights, ~1.5 GB first download) gives temporally consistent depth for the clip and each frame is pulled towards it to cut shimmer.
  - **Orbit Video → 3D Scene** — upload a video that circles a still person, object or scene (e.g. made with an image-to-video model such as MiniMax H3 FL2VA using the photo as both first and last frame and a "camera slowly orbits 360° around them, everything frozen" prompt). splatteR samples 32–96 frames, recovers every frame's camera and a dense point cloud with VGGT, optionally cuts out the subject, and trains a gsplat splat at up to 1280 px (vs SEVA's 576 px). Choose it under *What is this video?* after dropping in a clip (up to 30 s).
  - **3D Video** — Drop in a clip (up to 10 s): every frame becomes an Apple SHARP splat, packed into a compact streaming format (~16 bytes/splat) and played back in a built-in WebGL2 player. You can look around within ~30° of the original camera while it plays. About 1 s per frame on an RTX 4070 SUPER (~4–5 min for 10 s at 24 fps).
  - **Quick Preview** — Instant CPU-only relief splat for viewer testing.
- **Multi-GPU Selector:** Automatically shows a **Target GPU** selector (`GPU 0` / `GPU 1`) when multiple GPUs are exposed to the container (e.g. dual RTX 3090 Unraid server).
- **Date stamps & text overlays** (needs the Vision-LLM): detected camera date stamps can be removed (painted out, the default), floated in front of the scene, left as they are, or decided per overlay by the VLM.
- **Logs & diagnostics:** every scene has a **Logs** button (gallery card, viewer toolbar, and failed/cancelled cards) that downloads a zip with the generation log (settings, GPU, every pipeline step and the SEVA/SHARP output), the scene record, the debug renders, SEVA's frames and the subject cut-outs. The scene ID is shown in the viewer and in the gallery tooltip.
- **Interactive WebGL 3D Viewer** (`@mkkellogg/gaussian-splats-3d` + Three.js): Orbit, pan, zoom, Auto-Orbit, Reset View, Up-Axis switcher, Fullscreen, `.ply` import/export, and source/orbit video preview.

---

## Viewing in VR (Meta Quest)

Open splatteR in the **Meta Quest Browser** and press **VR** in the viewer toolbar (scenes) or the glasses button in the 3D video player. You start at the original camera position, at real-world scale for SHARP scenes and videos. In the video player the controller trigger plays/pauses.

WebXR only works on a **secure (HTTPS) origin**, so plain `http://<unraid-ip>:7077` won't offer VR. Easy options:
- **Tailscale:** with the Tailscale plugin on Unraid, run `tailscale serve --bg --https=443 http://localhost:7077` and open `https://<server>.<tailnet>.ts.net` on the Quest (with Tailscale on the headset).
- **Reverse proxy:** Nginx Proxy Manager / SWAG with a domain and a Let's Encrypt certificate in front of port 7077.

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
- `ghcr.io/strid3r21/splatter:latest` — SEVA Orbit + gsplat + VGGT + Apple SHARP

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
