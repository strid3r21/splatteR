"""OpenAI-compatible Vision-LLM Director (works with llama-swap, Ollama, vLLM).

Provides 4 VLM-guided 3D Gaussian Splatting enhancements:
1. Semantic scene analysis, 2D overlay detection (e.g. camera timestamps), and
   object depth-rank layering.
2. Overlay extraction + inpainting behind overlays + floating 3D Gaussian splat
   layer generation so text/timestamps float cleanly in 3D space.
3. Multi-view contact-sheet frame critic that scores SEVA orbit frames before
   gsplat training so drifted/corrupted frames are down-weighted or dropped.
4. Compositional 3DGS helpers (hero subject cropping & 3D depth-matched merging).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from .config import settings

logger = logging.getLogger(__name__)

SH_C0 = 0.28209479177387814


class DetectedOverlay(BaseModel):
    label: str = "overlay"
    # Normalized [x1, y1, x2, y2] in 0..1000 coordinates
    bbox: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    action: str = "float"  # "float" | "remove" | "keep"
    color_hint: str = "bright"


class DetectedLayer(BaseModel):
    label: str = "object"
    bbox: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1000.0, 1000.0])
    depth_rank: int = 1
    is_hero: bool = False


class VlmSceneAnalysis(BaseModel):
    scene_type: str = "outdoor_scene"
    recommended_backend: str = "sharp"
    elevation_deg: float = 5.0
    fov_deg: float = 54.0
    surroundings_description: str = ""
    overlays: list[DetectedOverlay] = Field(default_factory=list)
    layers: list[DetectedLayer] = Field(default_factory=list)
    notes: str = ""


def _encode_image_b64(img: Image.Image, max_side: int = 1024) -> str:
    im = img.convert("RGB").copy()
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_block(text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM response (handles <think> & fences)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class VlmClient:
    """Minimal OpenAI-compatible Vision-LLM client for llama-swap."""

    def __init__(
        self,
        api_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        base = (api_url or settings.VLM_API_URL or "").strip().rstrip("/")
        if base and not base.endswith("/v1"):
            base = f"{base}/v1"
        self.api_url = base
        self.model = (model or settings.VLM_MODEL or "").strip()
        self.api_key = (api_key or settings.VLM_API_KEY or "not-needed").strip()

    @property
    def configured(self) -> bool:
        return bool(self.api_url)

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def list_models(self) -> list[str]:
        if not self.api_url:
            return []
        req = urllib.request.Request(
            f"{self.api_url}/models", headers=self._headers(), method="GET"
        )
        try:
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [
                    str(m["id"])
                    for m in data.get("data", [])
                    if isinstance(m, dict) and m.get("id")
                ]
        except Exception as exc:
            logger.debug("VLM list_models failed: %s", exc)
            return []

    def chat_vision_json(
        self,
        system_prompt: str,
        user_text: str,
        images: list[Image.Image],
        model_override: str | None = None,
        timeout: int = 120,
    ) -> dict[str, Any]:
        if not self.api_url:
            raise RuntimeError("VLM_API_URL is not configured.")

        chosen_model = (model_override or self.model).strip()
        if not chosen_model:
            models = self.list_models()
            if models:
                chosen_model = models[0]
            else:
                raise RuntimeError("No VLM model specified and /v1/models returned empty.")

        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for im in images:
            b64 = _encode_image_b64(im, max_side=1024)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )

        payload = {
            "model": chosen_model,
            "temperature": 0.1,
            "max_tokens": 4096,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }

        def _post(body: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                f"{self.api_url}/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers=self._headers(),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            raw = _post(payload)
        except urllib.error.HTTPError as exc:
            # Some OpenAI-compatible servers reject response_format; retry without it
            if exc.code == 400 and "response_format" in payload:
                payload.pop("response_format", None)
                raw = _post(payload)
            else:
                body = exc.read().decode("utf-8", errors="ignore")[:500]
                raise RuntimeError(f"VLM HTTP {exc.code}: {body}") from exc

        text = raw["choices"][0]["message"]["content"]
        return _extract_json_block(text)

    def analyze_scene(
        self,
        image: Image.Image,
        user_prompt: str = "",
        model_override: str | None = None,
    ) -> VlmSceneAnalysis:
        """Ask the VLM to identify 2D overlays, depth layers, hero objects, and framing."""
        system = (
            "You are a 3D computer vision director preparing a photo for 3D Gaussian "
            "Splatting. Return ONLY valid JSON matching the requested schema, with no "
            "extra commentary. All bounding boxes MUST use normalized [x1, y1, x2, y2] "
            "integers from 0 to 1000 (origin top-left)."
        )
        user_msg = (
            "Analyze this image for 3D Gaussian Splatting.\n"
            f"User context / instructions: {user_prompt or '(none)'}\n\n"
            "Return JSON with:\n"
            '- "scene_type": one of "outdoor_group", "outdoor_scene", "indoor_room", "single_object"\n'
            '- "recommended_backend": one of "sharp", "seva_orbit", "trellis"\n'
            '- "elevation_deg": ideal camera elevation angle in degrees (float, e.g. 0 to 15)\n'
            '- "fov_deg": estimated horizontal FOV in degrees (float, e.g. 45 to 75)\n'
            '- "surroundings_description": 1-sentence description of environment & lighting\n'
            '- "overlays": list of any 2D camera overlays/date stamps/watermarks/HUD text '
            '(e.g. "08 / 03" timestamp). Each item: '
            '{"label": str, "bbox": [x1,y1,x2,y2], "action": "float"|"remove", "color_hint": "yellow"|"orange"|"white"|"red"|"bright"}. '
            'Use "float" if user wants it floating in 3D air or for camera timestamps; "remove" if user asks to erase it. Empty list if none.\n'
            '- "layers": up to 5 major semantic objects/groups ordered front-to-back '
            '(depth_rank 1 = closest to camera). Each item: '
            '{"label": str, "bbox": [x1,y1,x2,y2], "depth_rank": int, "is_hero": bool}.\n'
            '- "notes": brief 1-sentence 3D reconstruction tip.'
        )

        data = self.chat_vision_json(
            system_prompt=system,
            user_text=user_msg,
            images=[image],
            model_override=model_override,
        )
        return VlmSceneAnalysis.model_validate(data)

    def critique_orbit_frames(
        self,
        original_image: Image.Image,
        frame_paths: list[Path],
        model_override: str | None = None,
    ) -> dict[int, float]:
        """Score SEVA orbit frames via a numbered contact sheet (0.0..1.0 per frame)."""
        if not frame_paths:
            return {}

        # Build a crisp numbered contact sheet so llama-swap sees all orbit angles in 1 call
        n = len(frame_paths)
        cols = min(6, max(1, math.ceil(math.sqrt(n))))
        rows = math.ceil(n / cols)
        tile = 224
        sheet = Image.new("RGB", (cols * tile, rows * tile), (15, 18, 26))
        draw = ImageDraw.Draw(sheet)

        for idx, p in enumerate(frame_paths):
            try:
                im = Image.open(p).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                r, c = divmod(idx, cols)
                x0, y0 = c * tile, r * tile
                sheet.paste(im, (x0, y0))
                draw.rectangle([x0 + 4, y0 + 4, x0 + 38, y0 + 24], fill=(0, 0, 0))
                draw.text((x0 + 9, y0 + 8), f"#{idx}", fill=(56, 189, 248))
            except Exception:
                continue

        system = (
            "You are a 3D multi-view consistency critic for 3D Gaussian Splatting. "
            "Return ONLY valid JSON."
        )
        user_msg = (
            "Image 1 is the original photo. Image 2 is a numbered contact sheet of "
            f"{n} synthesized 360° orbit views (#0 to #{n - 1}) around the same scene.\n"
            "Score each frame from 0.1 (severely melted, distorted, duplicated limbs, "
            "or broken geometry) to 1.0 (sharp, consistent with Image 1).\n"
            "Always score frame #0 (original angle) as 1.0.\n"
            'Return JSON: {"scores": {"0": 1.0, "1": 0.9, ...}, "dropped_reason": "..."}'
        )

        data = self.chat_vision_json(
            system_prompt=system,
            user_text=user_msg,
            images=[original_image, sheet],
            model_override=model_override,
        )
        raw_scores = data.get("scores", {})
        weights: dict[int, float] = {}
        for i in range(n):
            val = raw_scores.get(str(i), raw_scores.get(i, 0.85))
            try:
                weights[i] = float(np.clip(float(val), 0.1, 1.0))
            except Exception:
                weights[i] = 0.85
        weights[0] = 1.0
        return weights


def _segment_overlay_mask(
    roi_rgb: np.ndarray, color_hint: str = "bright"
) -> np.ndarray:
    """Segment crisp text/timestamp strokes inside a VLM-detected bounding box."""
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hint = color_hint.lower()

    if "yellow" in hint or "gold" in hint:
        mask = (h >= 16) & (h <= 42) & (s >= 110) & (v >= 140)
    elif "orange" in hint or "red" in hint:
        mask = ((h <= 24) | (h >= 165)) & (s >= 110) & (v >= 130)
    elif "white" in hint:
        mask = (s <= 50) & (v >= 215)
    else:
        # High-saturation or high-value foreground text strokes
        mask = ((s >= 125) & (v >= 150)) | ((s <= 40) & (v >= 225))

    mask_u8 = (mask.astype(np.uint8)) * 255
    # Fallback to adaptive bright-stroke threshold if color filter caught too little
    if mask_u8.sum() < 255 * 12:
        gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
        _, mask_u8 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Dilate slightly for clean inpainting coverage
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.dilate(mask_u8, kernel, iterations=1)


def extract_and_clean_overlays(
    image: Image.Image,
    overlays: list[DetectedOverlay],
    force_float: bool = False,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Remove detected 2D overlays from image via inpainting and return floating pixel specs.

    Returns:
        cleaned_image: Photo with overlays cleanly inpainted out.
        floating_layers: List of dicts containing pixel coords & RGB colors to
            project into floating 3D Gaussian Splats in front of the scene.
    """
    if not overlays:
        return image, []

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    h, w, _ = rgb.shape
    full_inpaint_mask = np.zeros((h, w), dtype=np.uint8)
    floating_layers: list[dict[str, Any]] = []

    for ov in overlays:
        if len(ov.bbox) != 4:
            continue
        x1 = int(np.clip(round(ov.bbox[0] / 1000.0 * w), 0, w - 1))
        y1 = int(np.clip(round(ov.bbox[1] / 1000.0 * h), 0, h - 1))
        x2 = int(np.clip(round(ov.bbox[2] / 1000.0 * w), x1 + 1, w))
        y2 = int(np.clip(round(ov.bbox[3] / 1000.0 * h), y1 + 1, h))
        if (x2 - x1) < 4 or (y2 - y1) < 4:
            continue

        roi = rgb[y1:y2, x1:x2]
        roi_mask = _segment_overlay_mask(roi, ov.color_hint)
        full_inpaint_mask[y1:y2, x1:x2] = np.maximum(
            full_inpaint_mask[y1:y2, x1:x2], roi_mask
        )

        action = "float" if force_float else ov.action.lower()
        if action == "float":
            ys, xs = np.nonzero(roi_mask > 0)
            if len(xs) > 0:
                # Subsample dense overlays so splat count stays crisp & compact
                stride = max(1, len(xs) // 8000)
                xs_s = xs[::stride] + x1
                ys_s = ys[::stride] + y1
                colors_s = rgb[ys_s, xs_s].astype(np.float32) / 255.0
                floating_layers.append(
                    {
                        "label": ov.label,
                        "xs": xs_s,
                        "ys": ys_s,
                        "colors": colors_s,
                        "img_w": w,
                        "img_h": h,
                    }
                )

    if full_inpaint_mask.max() == 0:
        return image, []

    # Inpaint behind the overlay so SHARP/SEVA sees clean clothing/background
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cleaned_bgr = cv2.inpaint(bgr, full_inpaint_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cleaned_rgb, mode="RGB"), floating_layers


def append_floating_overlays_to_ply(
    ply_path: Path,
    floating_layers: list[dict[str, Any]],
    fov_deg: float = 55.0,
    float_depth_ratio: float = 0.45,
) -> int:
    """Append floating 3D foreground Gaussian Splats for extracted overlays into a .ply.

    Projects overlay pixels along camera-0 rays (OpenCV: X right, Y down, Z forward)
    at a floating depth plane in front of the foreground subjects so the text sits in
    its exact original screen position from camera 0 and floats in 3D when orbiting.
    """
    if not floating_layers or not ply_path.exists():
        return 0

    from plyfile import PlyData, PlyElement

    ply = PlyData.read(str(ply_path))
    base_verts = np.array(ply["vertex"].data, copy=True)

    # Estimate foreground subject depth from front-facing splats
    z_vals = base_verts["z"].astype(np.float32)
    front_z = z_vals[z_vals > 0.1]
    if len(front_z) > 100:
        near_z = float(np.percentile(front_z, 12))
    else:
        near_z = 1.5
    z_float = max(0.35, near_z * float_depth_ratio)

    extra_chunks: list[np.ndarray] = []
    for layer in floating_layers:
        xs = layer["xs"].astype(np.float32)
        ys = layer["ys"].astype(np.float32)
        colors = layer["colors"].astype(np.float32)
        img_w = float(layer["img_w"])
        img_h = float(layer["img_h"])
        n = len(xs)
        if n == 0:
            continue

        focal = (0.5 * img_w) / math.tan(math.radians(fov_deg) * 0.5)
        px = ((xs - img_w * 0.5) / focal) * z_float
        py = ((ys - img_h * 0.5) / focal) * z_float
        pz = np.full(n, z_float, dtype=np.float32)

        pixel_world = (z_float / focal) * 1.15
        log_s = math.log(max(pixel_world, 1e-4))
        log_sz = math.log(max(pixel_world * 0.35, 1e-4))

        f_dc = (np.clip(colors, 0.0, 1.0) - 0.5) / SH_C0
        chunk = np.zeros(n, dtype=base_verts.dtype)
        chunk["x"] = px
        chunk["y"] = py
        chunk["z"] = pz
        if "f_dc_0" in chunk.dtype.names:
            chunk["f_dc_0"] = f_dc[:, 0]
            chunk["f_dc_1"] = f_dc[:, 1]
            chunk["f_dc_2"] = f_dc[:, 2]
        if "opacity" in chunk.dtype.names:
            chunk["opacity"] = 4.2  # crisp opaque floating text
        if "scale_0" in chunk.dtype.names:
            chunk["scale_0"] = log_s
            chunk["scale_1"] = log_s
            chunk["scale_2"] = log_sz
        if "rot_0" in chunk.dtype.names:
            chunk["rot_0"] = 1.0
        extra_chunks.append(chunk)

    if not extra_chunks:
        return 0

    added = sum(len(c) for c in extra_chunks)
    merged = np.concatenate([base_verts] + extra_chunks, axis=0)
    el = PlyElement.describe(merged, "vertex")
    # Preserve any extra non-vertex elements (e.g. SHARP's extrinsic/intrinsic metadata)
    other_els = [e for e in ply.elements if e.name != "vertex"]
    PlyData([el] + other_els, text=False).write(str(ply_path))
    logger.info("Appended %d floating overlay 3D Gaussians at z=%.2f", added, z_float)
    return added


def merge_compositional_hero_into_scene(
    scene_ply_path: Path,
    hero_ply_path: Path,
    hero_bbox_norm: list[float],
    img_w: int,
    img_h: int,
    fov_deg: float = 55.0,
) -> None:
    """Place a TRELLIS 360° hero splat at the VLM-detected 3D depth & scale in a SHARP scene."""
    from plyfile import PlyData, PlyElement

    scene_ply = PlyData.read(str(scene_ply_path))
    hero_ply = PlyData.read(str(hero_ply_path))
    s_verts = np.array(scene_ply["vertex"].data, copy=True)
    h_verts = np.array(hero_ply["vertex"].data, copy=True)

    if len(h_verts) == 0 or len(s_verts) == 0:
        return

    # Project scene splats into image space to estimate the hero bbox's median 3D depth
    focal = (0.5 * img_w) / math.tan(math.radians(fov_deg) * 0.5)
    sz = s_verts["z"].astype(np.float32)
    valid = sz > 0.1
    u = (s_verts["x"][valid] / sz[valid]) * focal + img_w * 0.5
    v = (s_verts["y"][valid] / sz[valid]) * focal + img_h * 0.5

    x1 = hero_bbox_norm[0] / 1000.0 * img_w
    y1 = hero_bbox_norm[1] / 1000.0 * img_h
    x2 = hero_bbox_norm[2] / 1000.0 * img_w
    y2 = hero_bbox_norm[3] / 1000.0 * img_h

    in_box = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
    if in_box.sum() > 50:
        target_z = float(np.median(sz[valid][in_box]))
    else:
        target_z = float(np.median(sz[valid])) if valid.any() else 2.2

    cx_px = 0.5 * (x1 + x2)
    cy_px = 0.5 * (y1 + y2)
    target_x = ((cx_px - img_w * 0.5) / focal) * target_z
    target_y = ((cy_px - img_h * 0.5) / focal) * target_z
    target_world_h = ((y2 - y1) / focal) * target_z

    # Normalize hero splat size and convert TRELLIS Z-up -> OpenCV Y-down
    hx = h_verts["x"].astype(np.float32)
    hy = h_verts["y"].astype(np.float32)
    hz = h_verts["z"].astype(np.float32)
    # TRELLIS (x, y, z) where z is up -> OpenCV (x, -z, y)
    ox, oy, oz = hx, -hz, hy

    h_span = max(float(np.percentile(oy, 95) - np.percentile(oy, 5)), 1e-3)
    scale_f = float(np.clip(target_world_h / h_span, 0.05, 10.0))
    log_sf = math.log(scale_f)

    placed = np.zeros(len(h_verts), dtype=s_verts.dtype)
    placed["x"] = (ox - np.median(ox)) * scale_f + target_x
    placed["y"] = (oy - np.median(oy)) * scale_f + target_y
    placed["z"] = (oz - np.median(oz)) * scale_f + target_z

    for field in ("f_dc_0", "f_dc_1", "f_dc_2", "opacity"):
        if field in placed.dtype.names and field in h_verts.dtype.names:
            placed[field] = h_verts[field]
    for field in ("scale_0", "scale_1", "scale_2"):
        if field in placed.dtype.names and field in h_verts.dtype.names:
            placed[field] = h_verts[field] + log_sf
    if "rot_0" in placed.dtype.names:
        placed["rot_0"] = 1.0

    merged = np.concatenate([s_verts, placed], axis=0)
    el = PlyElement.describe(merged, "vertex")
    other_els = [e for e in scene_ply.elements if e.name != "vertex"]
    PlyData([el] + other_els, text=False).write(str(scene_ply_path))
    logger.info(
        "Compositional merge: placed %d TRELLIS hero Gaussians at (%.2f, %.2f, %.2f)",
        len(placed),
        target_x,
        target_y,
        target_z,
    )
