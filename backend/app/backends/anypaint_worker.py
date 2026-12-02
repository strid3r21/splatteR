"""Standalone MOSS AnyPaint inpainting worker (runs in /opt/moss-venv, not the app's env).

    /opt/moss-venv/bin/python anypaint_worker.py --jobs jobs.json

jobs.json: {"prompt": str, "seed": int, "steps": int,
            "jobs": [{"source": png, "mask": png (255 = generate), "out": png}, ...]}

MOSS-Image + AnyPaint need transformers 5.x and a pinned DiffSynth-Studio, which would
clash with SEVA/VGGT/BiRefNet, so they live in their own virtualenv (sharing torch with
the system site-packages) and are only ever driven through this script.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RUNTIME_DIR = Path(os.getenv("SPLATTER_ANYPAINT_DIR", "/opt/moss-anypaint"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, required=True)
    args = ap.parse_args()
    spec = json.loads(args.jobs.read_text(encoding="utf-8"))

    sys.path.insert(0, str(RUNTIME_DIR))
    from PIL import Image
    from pipeline import MOSSAnyPaintPipeline  # noqa: E402  (pinned runtime files)

    t0 = time.time()
    runtime = MOSSAnyPaintPipeline()
    runtime.load()
    print(f"LOADED {time.time() - t0:.1f}s", flush=True)

    jobs = spec["jobs"]
    for i, job in enumerate(jobs):
        t = time.time()
        source = Image.open(job["source"]).convert("RGB")
        mask = Image.open(job["mask"]).convert("L").point(lambda v: 255 if v >= 128 else 0)
        image = runtime(
            source,
            mask,
            spec["prompt"],
            canvas_size=source.size,
            bbox=None,
            seed=int(spec.get("seed", 2026)),
            steps=int(spec.get("steps", 8)),
        )
        image.convert("RGB").save(job["out"])
        print(f"PAINTED {i + 1}/{len(jobs)} {time.time() - t:.1f}s", flush=True)
    runtime.close()
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
