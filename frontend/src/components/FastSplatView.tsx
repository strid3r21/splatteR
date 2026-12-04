/**
 * Lightweight splat viewer for phones: the compact SV16 copy of the splat, drawn by the
 * small WebGL2 renderer with level of detail (far-away splats are thinned out and come
 * back as you zoom in), a capped pixel ratio, an automatic splat budget that holds the
 * frame rate, and drawing only when something changed.
 */
import React, { useEffect, useRef } from "react";
import { SplatRenderer } from "../video/splatRenderer";
import { BudgetGovernor, lodParams, lodProfile, type ViewerQuality } from "../perf";
import { plyToSv16, SV16_LOG_SCALE_MAX, SV16_LOG_SCALE_MIN } from "../splatData";

type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V3): V3 => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

const FOV_Y = (50 * Math.PI) / 180; // same as the full viewer's camera
const LS_RANGE = SV16_LOG_SCALE_MAX - SV16_LOG_SCALE_MIN;
const AUTO_ROTATE_RAD_PER_S = 0.25;

/** Orbit camera around `target` for any world up vector. */
interface Orbit {
  target: V3;
  dist: number;
  yaw: number;
  pitch: number;
  /** horizontal reference direction (yaw 0) and world up */
  f0: V3;
  up: V3;
}

function makeOrbit(pos: V3, lookAt: V3, upIn: V3): Orbit {
  const up = norm(upIn);
  const d = sub(lookAt, pos);
  const dist = Math.max(Math.hypot(...d), 1e-3);
  const dir = mul(d, 1 / dist);
  const pitch = Math.asin(Math.max(-1, Math.min(1, dot(dir, up))));
  let f0 = sub(dir, mul(up, dot(dir, up)));
  if (Math.hypot(...f0) < 1e-4) f0 = Math.abs(up[2]) < 0.9 ? cross(up, [0, 0, 1]) : cross(up, [1, 0, 0]);
  return { target: [...lookAt] as V3, dist, yaw: 0, pitch, f0: norm(f0), up };
}

/** Camera axes (OpenCV: right, down, forward) and position. */
function basis(o: Orbit) {
  const r0 = norm(cross(mul(o.up, -1), o.f0));
  const cp = Math.cos(o.pitch);
  const fwd = norm(add(add(mul(o.f0, cp * Math.cos(o.yaw)), mul(r0, cp * Math.sin(o.yaw))), mul(o.up, Math.sin(o.pitch))));
  const right = norm(cross(mul(o.up, -1), fwd));
  const down = cross(fwd, right);
  const pos = sub(o.target, mul(fwd, o.dist));
  return { pos, fwd, right, down };
}

function viewMatrix(o: Orbit): Float32Array {
  const { pos, fwd, right, down } = basis(o);
  return new Float32Array([
    right[0], down[0], fwd[0], 0,
    right[1], down[1], fwd[1], 0,
    right[2], down[2], fwd[2], 0,
    -dot(right, pos), -dot(down, pos), -dot(fwd, pos), 1,
  ]);
}

/**
 * The point a viewing ray hits on the splat: splats near the ray, front to back, until
 * their combined coverage passes one half (so a faint floater doesn't win).
 */
function pickSplat(sv16: ArrayBuffer, origin: V3, dir: V3, pixelAngle: number): V3 | null {
  const dv = new DataView(sv16);
  const n = dv.getUint32(4, true);
  const bmin = [0, 1, 2].map((k) => dv.getFloat32(8 + 4 * k, true));
  const ext = [0, 1, 2].map((k) => (dv.getFloat32(20 + 4 * k, true) - bmin[k]) / 65535);
  const u8 = new Uint8Array(sv16);
  const hits: { t: number; a: number }[] = [];
  for (let i = 0, b = 32; i < n; i++, b += 16) {
    const alpha = u8[b + 15] / 255;
    if (alpha < 0.1) continue;
    const px = bmin[0] + dv.getUint16(b, true) * ext[0] - origin[0];
    const py = bmin[1] + dv.getUint16(b + 2, true) * ext[1] - origin[1];
    const pz = bmin[2] + dv.getUint16(b + 4, true) * ext[2] - origin[2];
    const t = px * dir[0] + py * dir[1] + pz * dir[2];
    if (t <= 1e-3) continue;
    const d2 = px * px + py * py + pz * pz - t * t;
    const ls = Math.max(u8[b + 6], u8[b + 7], u8[b + 8]) / 255 * LS_RANGE + SV16_LOG_SCALE_MIN;
    const r = Math.max(2 * Math.exp(ls), 4 * pixelAngle * t); // 2 sigma, at least a few pixels
    if (d2 > r * r) continue;
    hits.push({ t, a: alpha * Math.exp(-2 * d2 / (r * r)) });
  }
  if (!hits.length) return null;
  hits.sort((p, q) => p.t - q.t);
  let trans = 1;
  for (const h of hits) {
    trans *= 1 - h.a;
    if (trans < 0.5) return add(origin, mul(dir, h.t));
  }
  return add(origin, mul(dir, hits[hits.length - 1].t));
}

/** Current camera, for saving it as the scene's starting view. */
export interface FastViewHandle {
  getView: () => { position: V3; lookAt: V3 };
}

async function fetchWithProgress(url: string, signal: AbortSignal, onProgress: (pct: number) => void): Promise<ArrayBuffer> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`Could not load the splat (${res.status})`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !total) return res.arrayBuffer();
  const out = new Uint8Array(total);
  const reader = res.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > out.length) throw new Error("Download size mismatch");
    out.set(value, got);
    got += value.length;
    onProgress(Math.round((got / total) * 100));
  }
  return out.buffer.slice(0, got);
}

export interface FastViewStats {
  drawn: number;
  total: number;
}

interface Props {
  plyUrl: string;
  up: V3;
  initialPosition: V3;
  initialLookAt: V3;
  maxDistance?: number | null;
  autoRotate: boolean;
  /** fast = level of detail; high = every splat in view */
  quality: ViewerQuality;
  /** bump to put the camera back */
  resetNonce: number;
  onProgress: (pct: number) => void;
  onReady: () => void;
  onError: (msg: string) => void;
  onStats?: (s: FastViewStats) => void;
  /** a single tap / click sets the orbit pivot (a double tap always does) */
  pivotMode?: boolean;
  onPivot?: () => void;
  handleRef?: React.MutableRefObject<FastViewHandle | null>;
}

export const FastSplatView: React.FC<Props> = ({
  plyUrl, up, initialPosition, initialLookAt, maxDistance, autoRotate, quality, resetNonce,
  onProgress, onReady, onError, onStats, pivotMode = false, onPivot, handleRef,
}) => {
  const sv16Ref = useRef<ArrayBuffer | null>(null);
  /** pivot change in progress: the camera stays put and turns to the new point */
  const pivotAnimRef = useRef<{ from: V3; to: V3; pos: V3; start: number } | null>(null);
  const pivotModeRef = useRef(pivotMode);
  pivotModeRef.current = pivotMode;
  const onPivotRef = useRef(onPivot);
  onPivotRef.current = onPivot;
  const upRef = useRef(up);
  upRef.current = up;
  if (handleRef) {
    handleRef.current = {
      getView: () => {
        const o = orbitRef.current;
        return { position: basis(o).pos, lookAt: [...o.target] as V3 };
      },
    };
  }
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const orbitRef = useRef<Orbit>(makeOrbit(initialPosition, initialLookAt, up));
  const homeDistRef = useRef(orbitRef.current.dist);
  const dirtyRef = useRef(true);
  const autoRef = useRef(autoRotate);
  autoRef.current = autoRotate;
  const qualityRef = useRef(quality);
  qualityRef.current = quality;
  /** set by the render loop: switch the level-of-detail profile without reloading */
  const applyQualityRef = useRef<((q: ViewerQuality) => void) | null>(null);
  useEffect(() => {
    applyQualityRef.current?.(quality);
  }, [quality]);
  const cbRef = useRef({ onProgress, onReady, onError, onStats });
  cbRef.current = { onProgress, onReady, onError, onStats };

  // Camera home: initial pose, or after Reset / an up-axis change
  useEffect(() => {
    orbitRef.current = makeOrbit(initialPosition, initialLookAt, up);
    homeDistRef.current = orbitRef.current.dist;
    dirtyRef.current = true;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetNonce, up[0], up[1], up[2], plyUrl]);

  useEffect(() => {
    if (autoRotate) dirtyRef.current = true;
  }, [autoRotate]);

  // Load, then render
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const abort = new AbortController();
    let renderer: SplatRenderer | null = null;
    let sorter: Worker | null = null;
    let raf = 0;
    let ro: ResizeObserver | null = null;

    void (async () => {
      let sv16: ArrayBuffer;
      try {
        try {
          sv16 = await fetchWithProgress(plyUrl.replace(/splat\.ply$/, "splat.sv16"), abort.signal, (p) =>
            cbRef.current.onProgress(p)
          );
          if (String.fromCharCode(...new Uint8Array(sv16, 0, 4)) !== "SV16") throw new Error("not SV16");
        } catch (err) {
          if (abort.signal.aborted) return;
          // older server or an unusual .ply: convert in the browser
          const ply = await fetchWithProgress(plyUrl, abort.signal, (p) => cbRef.current.onProgress(p));
          sv16 = plyToSv16(ply).sv16;
        }
      } catch (err: any) {
        if (!abort.signal.aborted) cbRef.current.onError(err?.message || "Failed to load the splat.");
        return;
      }
      if (abort.signal.aborted) return;
      sv16Ref.current = sv16;

      const total = new DataView(sv16).getUint32(4, true);
      let profile = lodProfile("auto", qualityRef.current);
      try {
        renderer = new SplatRenderer(canvas, Math.max(total, 1), SV16_LOG_SCALE_MIN, LS_RANGE);
      } catch (err: any) {
        cbRef.current.onError(err?.message || "Could not start the WebGL2 renderer.");
        return;
      }
      renderer.maxDpr = profile.maxDpr;
      const r = renderer;
      let governor = new BudgetGovernor(profile);
      applyQualityRef.current = (q) => {
        profile = lodProfile("auto", q);
        governor = new BudgetGovernor(profile);
        r.maxDpr = profile.maxDpr;
        dirtyRef.current = true;
      };
      sorter = new Worker(new URL("../video/sortWorker.ts", import.meta.url), { type: "module" });
      let pending = false;
      let sentBuffer = false;
      let haveOrder = false;
      let redraw = true;
      let lastStats = 0;

      sorter.onmessage = (e: MessageEvent<{ indices: Uint32Array; sizes: Float32Array | null; count: number }>) => {
        pending = false;
        const { indices, sizes } = e.data;
        if (!haveOrder) {
          r.setFrame(sv16, indices, sizes);
          haveOrder = true;
          cbRef.current.onReady();
        } else {
          r.setOrder(indices, sizes);
        }
        redraw = true;
      };

      const requestSort = (view: Float32Array, w: number, h: number) => {
        const fy = (0.5 * h) / Math.tan(0.5 * FOV_Y);
        const lod = lodParams(profile, governor.budget, fy, fy, w, h, 1.3, SV16_LOG_SCALE_MIN, LS_RANGE);
        pending = true;
        if (!sentBuffer) {
          sorter!.postMessage({ frame: 0, view, lod, buffer: sv16.slice(0) });
          sentBuffer = true;
        } else {
          sorter!.postMessage({ frame: 0, view, lod });
        }
      };

      ro = new ResizeObserver(() => {
        dirtyRef.current = true;
      });
      ro.observe(canvas);

      let last = performance.now();
      const tick = (now: number) => {
        raf = requestAnimationFrame(tick);
        const dt = Math.min(0.1, (now - last) / 1000);
        last = now;
        if (autoRef.current) {
          orbitRef.current.yaw += AUTO_ROTATE_RAD_PER_S * dt;
          dirtyRef.current = true;
        }
        const anim = pivotAnimRef.current;
        if (anim) {
          const k = Math.min(1, (now - anim.start) / 350);
          const e = k * k * (3 - 2 * k);
          const target = add(anim.from, mul(sub(anim.to, anim.from), e));
          orbitRef.current = makeOrbit(anim.pos, target, upRef.current);
          if (k >= 1) pivotAnimRef.current = null;
          dirtyRef.current = true;
        }
        if (!dirtyRef.current && !redraw) return; // nothing changed: save the battery
        const [w, h] = r.fitCanvas();
        const view = viewMatrix(orbitRef.current);
        if (dirtyRef.current && !pending) {
          dirtyRef.current = false;
          requestSort(view, w, h);
        }
        redraw = false;
        if (!haveOrder) return;
        r.render(view, FOV_Y);
        if (governor.frame(now)) dirtyRef.current = true;
        if (now - lastStats > 500) {
          lastStats = now;
          cbRef.current.onStats?.({ drawn: r.drawn, total });
        }
      };
      raf = requestAnimationFrame(tick);
    })();

    return () => {
      applyQualityRef.current = null;
      abort.abort();
      cancelAnimationFrame(raf);
      ro?.disconnect();
      sorter?.terminate();
      renderer?.dispose();
      sv16Ref.current = null;
    };
  }, [plyUrl]);

  // Touch / mouse controls: one finger orbits, two fingers pinch-zoom and pan;
  // mouse: left drag orbits, right (or shift) drag pans, wheel zooms
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const pointers = new Map<number, { x: number; y: number }>();
    let pinch = 0;
    let mid: { x: number; y: number } | null = null;
    let panMouse = false;
    let tap: { x: number; y: number; t: number } | null = null;
    let lastTap = 0;

    const setPivotAt = (clientX: number, clientY: number) => {
      const data = sv16Ref.current;
      if (!data) return;
      const rect = canvas.getBoundingClientRect();
      const o = orbitRef.current;
      const { pos, fwd, right, down } = basis(o);
      const fy = (0.5 * rect.height) / Math.tan(0.5 * FOV_Y);
      const x = (clientX - rect.left - rect.width / 2) / fy;
      const y = (clientY - rect.top - rect.height / 2) / fy;
      const dir = norm(add(fwd, add(mul(right, x), mul(down, y))));
      const hit = pickSplat(data, pos, dir, 1 / fy);
      if (!hit) return;
      pivotAnimRef.current = { from: [...o.target] as V3, to: hit, pos, start: performance.now() };
      dirtyRef.current = true;
      onPivotRef.current?.();
    };

    const zoom = (factor: number) => {
      const o = orbitRef.current;
      const home = homeDistRef.current;
      const maxD = Math.max(maxDistance || 0, home * 8);
      const minD = home * 0.05;
      const next = o.dist * factor;
      if (next < minD) {
        // keep moving forward into the scene instead of stopping at the target
        const { fwd } = basis(o);
        o.target = add(o.target, mul(fwd, o.dist - next));
      } else {
        o.dist = Math.min(maxD, next);
      }
      dirtyRef.current = true;
    };
    const pan = (dx: number, dy: number) => {
      const o = orbitRef.current;
      const { right, down } = basis(o);
      const k = (o.dist * 2 * Math.tan(FOV_Y / 2)) / Math.max(canvas.clientHeight, 1);
      o.target = sub(o.target, add(mul(right, dx * k), mul(down, dy * k)));
      dirtyRef.current = true;
    };
    const rotate = (dx: number, dy: number) => {
      const o = orbitRef.current;
      const k = (2 * Math.PI) / Math.max(canvas.clientHeight, 1);
      o.yaw += dx * k * 0.5;
      o.pitch = Math.max(-1.5, Math.min(1.5, o.pitch - dy * k * 0.5));
      dirtyRef.current = true;
    };

    const onDown = (e: PointerEvent) => {
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      tap = pointers.size === 1 && e.button === 0 ? { x: e.clientX, y: e.clientY, t: performance.now() } : null;
      panMouse = e.pointerType === "mouse" && (e.button === 2 || e.shiftKey);
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        pinch = Math.hypot(a.x - b.x, a.y - b.y);
        mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
      }
    };
    const onMove = (e: PointerEvent) => {
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      const cur = { x: e.clientX, y: e.clientY };
      pointers.set(e.pointerId, cur);
      if (pointers.size >= 2) {
        const [a, b] = [...pointers.values()];
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        const m = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
        pivotAnimRef.current = null;
        if (pinch > 0 && d > 0) zoom(pinch / d);
        if (mid) pan(m.x - mid.x, m.y - mid.y);
        pinch = d;
        mid = m;
        return;
      }
      if (tap && Math.hypot(cur.x - tap.x, cur.y - tap.y) >= 6) tap = null;
      if (!tap) pivotAnimRef.current = null; // dragging takes over from a pivot change
      const dx = cur.x - prev.x, dy = cur.y - prev.y;
      if (panMouse) pan(dx, dy);
      else rotate(dx, dy);
    };
    const onUp = (e: PointerEvent) => {
      pointers.delete(e.pointerId);
      if (tap && e.type === "pointerup" && pointers.size === 0) {
        const now = performance.now();
        const still = Math.hypot(e.clientX - tap.x, e.clientY - tap.y) < 6 && now - tap.t < 400;
        if (still) {
          if (pivotModeRef.current || now - lastTap < 350) {
            setPivotAt(e.clientX, e.clientY);
            lastTap = 0;
          } else {
            lastTap = now;
          }
        }
      }
      tap = null;
      if (pointers.size < 2) {
        pinch = 0;
        mid = null;
      }
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      zoom(Math.exp(e.deltaY * 0.001));
    };
    const noMenu = (e: Event) => e.preventDefault();

    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("pointercancel", onUp);
    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("contextmenu", noMenu);
    return () => {
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointercancel", onUp);
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("contextmenu", noMenu);
    };
  }, [maxDistance]);

  return <canvas ref={canvasRef} className="fast-splat-canvas" style={{ width: "100%", height: "100%", display: "block" }} />;
};
