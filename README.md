# splatteR

A Dockerized Web GUI for turning images into interactive **3D Gaussian Splats** (`.ply`) that you can orbit, pan, zoom, and export directly in your browser.

## Features

- **Model Switcher**:
  - **Apple SHARP** *(default)* — Fast single-photo 3D scene (~1s, ~6–8 GB VRAM).
    - **Extended parallax** *(on by default)* — keeps SHARP's sharp splat for everything the photo shows and adds what it can't see (the sides and backs of people and objects, what's behind them, past the frame edges) from FlashWorld (ICLR 2026, built on Wan2.2-TI2V-5B), which generates the whole scene consistently in one pass along a look-around camera path. Merging the two: FlashWorld's depth is mapped onto SHARP's by depth (plus a smooth regional correction when it helps), since one scale factor would leave people and background at different relative depths. Anything FlashWorld shows from the photo's own viewpoint where SHARP has content is dropped (it would be a ghost copy beside SHARP's). What's left is FlashWorld's hidden content: kept where SHARP has gaps when seen from 8 viewpoints around FlashWorld's own orbit centre, never in front of SHARP's surfaces, except content just behind a SHARP surface, which is the subject's own thickness. SHARP's smears at depth edges are slid along their camera rays onto the foreground or background, so the photo view is unchanged and the streaks are gone. Look-around range: ±15° / 25° / 35° / 45° / 60° (past ±35° more of the scene is invented, so it softens the further you turn). **Full orbit · 360°** *(experimental)*: FlashWorld circles all the way around the subject, frozen in time, with the photo as both its first and last frame (the same pose, so the loop closes on the photo instead of drifting into a seam), and everything SHARP can't see from the photo comes from FlashWorld. ~4 min on a 3090 (uses both GPUs when free; falls back to one GPU, then a slow low-VRAM mode), ~25 GB free system RAM while loading, ~33 GB download on first use (FlashWorld checkpoint + Wan2.2 text encoder and VAE; Wan's own transformer weights are skipped since FlashWorld replaces them all). FlashWorld's checkpoint licence is CC-BY-NC-SA-4.0: personal/non-commercial use only. The Logs download has `debug_views.jpg` (per view: SHARP alone · its gaps in red · FlashWorld aligned · merged). **Keep intermediate files** saves SHARP's and FlashWorld's outputs (~250 MB, **Intermediates** in the viewer toolbar) so the merge can be re-run on its own: `python -m backend.app.backends.extended_parallax replay DIR` (DIR = the zip's `intermediates/` folder, in the container or any machine with gsplat and a CUDA GPU).
  - **Orbit Video → 3D Scene** — upload a video that circles a still person, object or scene (e.g. made with an image-to-video model such as MiniMax H3 FL2VA using the photo as both first and last frame and a "camera slowly orbits 360° around them, everything frozen" prompt). splatteR samples 32–96 frames, recovers every frame's camera with COLMAP's global mapper (GLOMAP: SIFT features, sequential matching with loop closure, global SfM; VGGT is the fallback), and trains a gsplat splat at up to 1280 px with every frame weighted equally. Choose it under *What is this video?* after dropping in a clip (up to 30 s). **Background:** *Keep, as a backdrop* (default: the background stays but is held behind the camera path, so orbiting never puts it between you and the subject), *Remove* (subject only), or *Keep, as real 3D* (for filmed footage of a real place). The viewer's **COLMAP** button downloads the frames, camera model and subject masks (`images/`, `sparse/0/`, `masks/`) to train in another 3DGS tool such as LichtFeld Studio.
  - **3D Video** — Drop in a clip (up to 10 s): every frame becomes an Apple SHARP splat, packed into a compact streaming format (~16 bytes/splat) and played back in a built-in WebGL2 player. You can look around within ~30° of the original camera while it plays. The clip's sound is kept and plays in sync once you unmute it (videos start muted); for 3D videos made before this, the speaker button adds the sound from the stored original clip. About 1 s per frame on an RTX 4070 SUPER (~4–5 min for 10 s at 24 fps).
    - **Moving camera:** with *Build one 3D scene from all frames* on, VGGT recovers the camera path (48 keyframes, interpolated between), everything static is fused into one gsplat scene trained from every filmed angle (retrained without the moving parts if anything moves), and each frame adds only its moving subject, placed at that frame's camera. Pausing and looking 30–70° to the side then shows real filmed content. The player draws the static scene under every frame and can follow the original camera path (camera button) or let you look around freely.
    - **3D video options** *(all on by default)*: **fill behind people from other frames** — with a (nearly) fixed camera, the moving subject is cut out of every frame (BiRefNet), a clean background plate is built from what each frame shows behind them and splatted once, and each frame keeps only its subject on top (skipped automatically for moving cameras); **clean depth edges** — SHARP's stretched "rubber sheet" splats are removed per frame; **steady depth** — Video Depth Anything (Large, CC-BY-NC weights, ~1.5 GB first download) gives temporally consistent depth for the clip and each frame is pulled towards it to cut shimmer.
- **Scan with your phone camera:** **Scan with camera** (under the image drop zone) opens the rear camera in the page. Choose *Object / person* (background cut away) or *Room / place*, walk slowly around it for 15–30 s, and the recording goes straight into the Orbit Video → 3D Scene pipeline. Live camera access needs HTTPS (same options as VR below); over plain HTTP the button opens the phone's own camera app instead.
- **Splat editor** (**Edit** in the viewer toolbar):
  - **Erase brush**: *Surface* removes only the front-most layer under the brush; *Through* removes everything under it.
  - **Box**: drag to erase inside the box; Shift+drag to keep only what's inside.
  - **Clean strays**: removes floating specks and near-invisible splats.
  - **Undo/redo** for all of the above.
  - **Add splat** puts other photo splats into the scene, for example a character into an environment. Move them by dragging (Shift+drag turns, scroll resizes), use **Place** to stand one on a clicked floor point, and adjust size, turn, tilt, brightness and warmth.
  - **Save** replaces the scene's splat. The generated original is kept, and **Revert to original** restores it. **Save as copy** and combined scenes become new gallery entries; combined ones show as *Combined splat*.
  - Edits show live while you work. Right-drag orbits while a tool is active.
- **Multi-GPU Selector:** Automatically shows a **Target GPU** selector (`GPU 0` / `GPU 1`) when multiple GPUs are exposed to the container (e.g. dual RTX 3090 Unraid server).
- **Date stamps & text overlays** (needs the Vision-LLM): detected camera date stamps can be removed (painted out, the default), floated in front of the scene, left as they are, or decided per overlay by the VLM.
- **Gallery:** the sidebar lists the 5 most recent runs; **All** opens a searchable gallery (name, ID, method, prompt) with photo/video, method, status and favourites filters, sorting, inline rename, compare, retry, logs, download and (bulk) delete. Scenes from retired methods (SEVA, Quick Preview) stay viewable; retrying them uses Apple SHARP.
- **Logs & diagnostics:** every scene has a **Logs** button (gallery card, viewer toolbar, and failed/cancelled cards) that downloads a zip with the generation log (settings, GPU, every pipeline step and the model output), the scene record, the debug renders, the frames used and the subject cut-outs. The scene ID is shown in the viewer and in the gallery tooltip.
- **Interactive WebGL 3D Viewer** (`@mkkellogg/gaussian-splats-3d` + Three.js): Orbit, pan, zoom, Auto-Orbit, Reset View, **Pivot** (click / tap the splat to orbit around that point, double-tap any time in the fast viewer; *Save as start view* makes it the scene's default view and pivot, also in the Android app and VR), Up-Axis switcher, Fullscreen, `.ply` import/export, and source/orbit video preview.

---

## Viewing in VR (Meta Quest)

Open splatteR in the **Meta Quest Browser** and press **VR** in the viewer toolbar (scenes) or the glasses button in the 3D video player. You start at the original camera position, at real-world scale for SHARP scenes and videos. Both use splatteR's own WebXR renderer with level of detail tuned for the headset (the splat budget adapts to hold the frame rate).

A panel in front of you lists the controls. It hides itself while a video plays; press any control to bring it back.
- **3D video:** trigger or A/X plays/pauses, stick left/right scrubs (up to 2× speed), stick forward/back moves you, clicking the stick turns the sound on/off.
- **Splat scenes:** stick forward/back moves you, stick left/right snap-turns, A/X goes back to the start position.
- **Everywhere:** grip keeps the panel up, B/Y exits VR.

**Quest app:** `quest/build-quest-apk.sh https://<your-splatter-host>` packages splatteR as a Meta Quest app with Meta's Bubblewrap. It runs in the Quest Browser engine, so VR works, unlike the phone APK. It opens as a window in the Quest's app library. It needs Node 18+ and an Android SDK; the script fetches JDK 17 into `~/.bubblewrap` itself.
1. Deploy first: the build downloads `/manifest.json` and the icons from your site.
2. Run the script. It writes `~/Desktop/splatteR-quest.apk` and `frontend/public/.well-known/assetlinks.json` (the site vouching for the app).
3. If the asset-links file changed, commit and deploy it. Otherwise the app shows a browser URL bar.
4. With the headset in developer mode, run `adb install -r ~/Desktop/splatteR-quest.apk`, then open it under App Library → Unknown Sources.

WebXR (and live camera scanning) only works on a **secure (HTTPS) origin**, so plain `http://<unraid-ip>:7077` won't offer VR. Easy options:
- **Tailscale:** with the Tailscale plugin on Unraid, run `tailscale serve --bg --https=443 http://localhost:7077` and open `https://<server>.<tailnet>.ts.net` on the Quest (with Tailscale on the headset).
- **Reverse proxy:** Nginx Proxy Manager / SWAG with a domain and a Let's Encrypt certificate in front of port 7077.

## Quick Start (Local GPU)

```bash
docker build -f docker/Dockerfile -t splatter:local .
docker run -d --name splatter --restart unless-stopped --gpus all \
  -p 7077:8080 \
  -v splatter_data:/data \
  -v splatter_cache:/cache \
  splatter:local
```

Open **http://localhost:7077**.

---

## Android App

`android/` is a small native app that shows your splatteR server's web app: viewer, gallery, editor, uploads, and the 3D video player. It adds the things a phone browser can't do against a plain-HTTP home server:

- **Scan with camera** and photo picking open the phone's camera app. Recordings are capped at 30 s and also saved to *Movies/splatteR*; photos go to *Pictures/splatteR*. With an HTTPS server address, such as Tailscale, the in-page guided recorder works too.
- **Downloads** of `.ply` files and logs go to *Downloads/splatteR*.
- **Remembers your server and login.** Use **Server** in the top bar, or the link on the login screen, to switch servers.
- **Viewer quality (toolbar ⚡ button):** **Fast** thins out far-away splats and brings them back as you zoom in (the remaining ones are drawn bigger so surfaces stay covered). It also skips splats outside the view, caps the pixel ratio and adjusts the splat budget to hold the frame rate. **High** draws every splat in view with splatteR's own renderer. **Full** is the GaussianSplats3D viewer, offered on desktop only because it overloads standalone headsets. Defaults: Fast on phones, High on Quest, Full on desktop; your choice is remembered. VR and 3D video follow Fast or High. Both load a compact copy of the splat, about ¼ of the .ply.
- **App lock PIN (top bar → PIN):** each user can set a 4–8 digit PIN, confirmed with their password. On phones, the Android app and Quest, splatteR then hides everything and asks for the PIN when it starts and every time you leave it (another app, the home screen, the Quest menu, screen off). Its own file pickers and VR sessions don't count as leaving. Five wrong PINs sign you out, and signing back in with your password gets you in. An admin password reset also clears the user's PIN. In the Android app the recent-apps preview is blanked too (Android 13+).
- **Server folder:** mount a photo/video share at `/media` (the *Media Folder* path in the Unraid template, read-only). **Pick from server folder** then lets you browse it with thumbnails and turn a photo or video into a splat without uploading it from the phone. This also works in a desktop browser.
- **Network shares on the phone:** the normal file picker also shows SMB shares once a share-provider app is installed, such as *CIFS Documents Provider*.

Get the APK from the [`android` release](https://github.com/strid3r21/splatteR/releases/tag/android). It is rebuilt by the *Android app* workflow when `android/` changes. Allow "install unknown apps" for your browser or file manager, install it, and enter your server address, for example `http://192.168.1.20:7077`.

To build it locally, you need the Android SDK and JDK 17+:

```bash
cd android && ./gradlew assembleClassicRelease     # splatteR: app/build/outputs/apk/classic/release/
cd android && ./gradlew assembleSplatter2Release   # Splatter2: app/build/outputs/apk/splatter2/release/
```

**Splatter2** is a second Android app built from the same project (`com.splatter.app2`, installs next to splatteR). It adds a native splat viewer. The phone's GPU sorts the splats every frame with OpenGL ES 3.2 compute shaders, so moving around stays smooth and nothing is thinned out. Open a splat and tap **Smooth** in the toolbar. On a Quest, Splatter2 runs as a normal 2D window and the button reads **VR**. It downloads the splat and opens it in an immersive OpenXR view drawn by the same renderer. Controls: left stick moves you where you look, right stick ↑/↓ moves up and down, A goes back to the start view, and B or Y leaves VR. **Mixed reality:** X switches passthrough on or off (your room around the splat; remembered). Hold a grip to grab the splat with that hand (move it, turn it with your wrist); hold both grips to also resize it. While holding, either stick ↑/↓ raises or lowers it, and with photos clicking the right stick puts it on the floor (its lowest solid point rests on the floor). Where you put a splat is pinned in your room (relative to the guardian boundary) and it reappears there next time; A forgets the spot. Clicking the left stick switches between **Detail** (every splat at full resolution, ~36 fps; quality only steps down after a few seconds of sustained slowness) and **Smooth** (72 fps, fine detail thinned out). The log of the last VR session is saved to `Download/splatter2-log.txt` on each start, for copying off over USB. With photos, right stick ←/→ snap-turns 30° and the right and left triggers step to the next or previous splat. 3D videos play in VR too, with their sound: right trigger plays and pauses, right stick ←/→ scrubs, and clicking the right stick turns the sound on or off. A small progress bar shows while you use them. The eye buffers use foveated rendering. **Smooth** opens the same native viewer in a normal window. Sideload with `adb install -r Splatter2.apk` (developer mode). The renderer lives in `android/app/src/main/cpp/`. `android/native-test/run.sh` checks it on a desktop with Mesa's software OpenGL ES.

Release signing reads `android/keystore.properties` (`storeFile`, `storePassword`, `keyAlias`, `keyPassword`, which is git-ignored) or the `SPLATTER_KEYSTORE_*` environment variables. The CI build uses the repo secrets `SPLATTER_KEYSTORE_B64` and `SPLATTER_KEYSTORE_PASSWORD`. Without them the APK is debug-signed, so it won't update over an installed release build.

## AI agents (MCP server)

splatteR has a built-in [MCP](https://modelcontextprotocol.io) server at `/mcp`, so an AI agent (Claude Code, Claude Desktop, Cursor or any MCP client) can turn images into splats for you.

Each user connects with their own API key. Click **MCP** in the header, create a key, and copy the ready-made `claude mcp add …` command or JSON config. An agent using your key acts as you only: its splats are owned by you and appear in your gallery alone, and it can only see your own scenes. Other users never see them. Keys only work for the MCP server (not admin pages or the rest of the API), are stored as hashes, and can be revoked from the same window.

Tools:
- **create_splat**: from an image URL (http(s) or `data:`) or base64 bytes. Options: `extended_parallax` (on by default), `look_around` (`subtle` … `max`, ±15° to ±60°, or `orbit` for a full 360°), `name`, `prompt`.
- **get_upload_link**: for an image file on the agent's machine. Returns a one-time upload URL (valid 15 min) plus a `curl` command, and uploading to it queues the splat.
- **get_splat**: status and links. Pass `wait_seconds` (up to 55) to wait for it to finish. It returns `viewer_url` (opens the scene in splatteR) and, once done, `download_url` (the `.ply`, no sign-in needed, valid 24 h).
- **list_splats**: your recent scenes.

Links use the address the agent connected to. Behind a reverse proxy, set `SPLATTER_PUBLIC_URL` (e.g. `https://splatter.example.com`) if they come out wrong. For safety, URL downloads refuse this machine and link-local addresses. Hosts on your LAN (e.g. a NAS) are allowed.

## Extra GPUs on other machines (GPU nodes)

Another Linux machine with an NVIDIA GPU can run generations for the server. It runs the same image in **node mode**: the server sends it the photo / video and settings, shows its progress like any other job, and brings the splat (and every other output file) back into the scene. Cancelling works too.

On the GPU machine (needs the NVIDIA driver and the NVIDIA Container Toolkit):

```bash
export SPLATTER_NODE_TOKEN=$(openssl rand -hex 24)   # note it down
export SPLATTER_NODE_NAME=desktop
docker compose -f docker/node-compose.yml up -d      # or: docker run -d --gpus all -p 8790:8790 \
                                                    #   -e SPLATTER_ROLE=node -e SPLATTER_NODE_TOKEN=... \
                                                    #   -v splatter-node-cache:/cache ghcr.io/strid3r21/splatter:latest
```

Then in splatteR (admin): **GPUs** → *Add a GPU node* → `http://<machine IP>:8790` and the token. Its GPUs appear next to the server's. Tick the GPUs generation may use; the upload form's **Target GPU** lists them all, and **Auto** picks the least busy ticked GPU that has the VRAM the method recommends (the server's first on a tie). The node checks the token on every request; keep port 8790 to your LAN. The node downloads model weights into its own cache on first use.

## Unraid Deployment (Dual RTX 3090 — Auto-Updates via GHCR)

Every push to `main` automatically builds and publishes updated Docker images to GitHub Container Registry:
- `ghcr.io/strid3r21/splatter:latest` — Apple SHARP (+ FlashWorld extended parallax), orbit video, 3D video

1. Ensure the **Nvidia Driver** plugin is installed on Unraid.
2. In the Unraid terminal, download the template directly to your flash drive:
   ```bash
   curl -L https://raw.githubusercontent.com/strid3r21/splatteR/main/unraid/splatter-unraid.xml \
     -o /boot/config/plugins/dockerMan/templates-user/my-splatteR.xml
   ```
3. In the Unraid Web UI, go to **Docker → Add Container → Template → `splatteR`**:
   - Optional: paste a **Hugging Face Token** into `HF_TOKEN` (no current method requires one).
   - Point **Model Weights Cache** at the pool path (e.g. `/mnt/cache/appdata/splatter/cache`) and add `--memory=80g` under *Extra Parameters* (Advanced View).
   - Confirm **Web UI Port** is **`7077`**.
   - Leave `NVIDIA_VISIBLE_DEVICES` as `all` to pick `GPU 0` or `GPU 1` right inside the splatteR Web UI (or paste a single 3090 UUID to pin one card).
   - Click **Apply** and open **http://\<unraid-ip\>:7077**.
4. **Updating:** Whenever new commits are pushed to `main` and the GitHub Action finishes, click **Check for Updates → apply update** right from Unraid's Docker tab!
