"""Subject cut-out (BiRefNet) for subject-only orbits.

The photo's background can never be rebuilt in 360° from one view: SEVA invents a
different one in every generated view and the splat trainer turns the disagreement
into floaters and halos. Cutting the subject out first lets SEVA orbit just the
subject on a flat background, and the same mattes then supervise the splat's alpha.
"""

from __future__ import annotations

import gc
import logging
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MATTING_MODEL_ID = os.getenv("SPLATTER_MATTING_MODEL", "ZhengPeng7/BiRefNet")
# BiRefNet ships its model code on the Hub (trust_remote_code): pin the revision tested with
# so a later push to the repo can't change what runs here.
MATTING_REVISION = os.getenv("SPLATTER_MATTING_REVISION", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4")
MATTING_RES = 1024
# Flat backdrop the subject is composited onto for SEVA and splat training
SUBJECT_BG = (0.5, 0.5, 0.5)
SUBJECT_BG_U8 = tuple(int(round(c * 255)) for c in SUBJECT_BG)
# Subject occupies this fraction of the square crop's side
SUBJECT_FILL = 0.8


class SubjectMatter:
    """Loads BiRefNet once; call it on PIL images to get float32 mattes in [0, 1]."""

    def __init__(self, gpu_index: int = 0) -> None:
        import torch
        from transformers import AutoModelForImageSegmentation

        self._torch = torch
        self.device = (
            torch.device(f"cuda:{max(0, min(gpu_index, torch.cuda.device_count() - 1))}")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        model = AutoModelForImageSegmentation.from_pretrained(
            MATTING_MODEL_ID, trust_remote_code=True, revision=MATTING_REVISION
        )
        self.model = model.to(self.device, dtype=self.dtype).eval()
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def __call__(self, im: Image.Image) -> np.ndarray:
        torch = self._torch
        rgb = im.convert("RGB")
        x = np.array(rgb.resize((MATTING_RES, MATTING_RES), Image.Resampling.BILINEAR))
        t = torch.from_numpy(x).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        t = ((t - self._mean) / self._std).to(self.dtype)
        with torch.inference_mode():
            pred = self.model(t)[-1].sigmoid().float()
            pred = torch.nn.functional.interpolate(
                pred, size=(rgb.height, rgb.width), mode="bilinear", align_corners=False
            )
        return pred[0, 0].clamp(0, 1).cpu().numpy().astype(np.float32)

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            self._torch.cuda.empty_cache()


def clean_matte(alpha: np.ndarray, min_rel_area: float = 0.05) -> np.ndarray:
    """Drop small disconnected blobs (other people far away, specks) from a matte."""
    import cv2

    binary = (alpha > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 2:
        return alpha
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_ids = 1 + np.nonzero(areas >= areas.max() * min_rel_area)[0]
    keep = np.isin(labels, keep_ids)
    # Keep soft edges near kept components, zero everything else
    near = cv2.dilate(keep.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return np.where(near, alpha, 0.0).astype(np.float32)


@dataclass
class SubjectCrop:
    """Square crop (in source pixels, may extend past the image) centred on the subject."""

    x0: float
    y0: float
    side: float


def subject_crop_box(alpha: np.ndarray, fill: float = SUBJECT_FILL) -> SubjectCrop | None:
    """Square box centred on the matte's bounding box, subject filling `fill` of it."""
    ys, xs = np.nonzero(alpha > 0.5)
    if len(xs) == 0:
        return None
    x_lo, x_hi, y_lo, y_hi = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x_hi - x_lo, y_hi - y_lo) / fill
    cx, cy = (x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0
    return SubjectCrop(cx - side / 2.0, cy - side / 2.0, side)


def matte_coverage(alpha: np.ndarray) -> float:
    return float((alpha > 0.5).mean())


def composite_on_bg(im: Image.Image, alpha: np.ndarray) -> Image.Image:
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    a = alpha[..., None]
    out = rgb * a + np.asarray(SUBJECT_BG_U8, dtype=np.float32) * (1.0 - a)
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


def crop_square(im: Image.Image, box: SubjectCrop, size: int, fill_rgb=SUBJECT_BG_U8) -> Image.Image:
    """Crop `box` (padding with `fill_rgb` outside the image) and resize to size x size."""
    x0, y0 = int(round(box.x0)), int(round(box.y0))
    side = max(1, int(round(box.side)))
    mode = im.mode
    canvas = Image.new(mode, (side, side), fill_rgb if mode == "RGB" else 0)
    canvas.paste(im, (-x0, -y0))
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def save_matte(alpha: np.ndarray, path) -> None:
    Image.fromarray((np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)
