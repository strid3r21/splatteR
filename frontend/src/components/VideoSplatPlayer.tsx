import React, { useCallback, useEffect, useRef, useState } from "react";
import { Glasses, Loader2, Minus, Pause, Play, Plus, Repeat, RotateCcw, Video, X } from "lucide-react";
import type { SceneRecord } from "../types";
import { SplatRenderer } from "../video/splatRenderer";
import { placementMatrix, requestVrSession, useVrSupport, vrPlacement, xrViewParams } from "../xr";
import { plyToSv16, SV16_LOG_SCALE_MAX, SV16_LOG_SCALE_MIN } from "../splatData";
import {
  applyOffset,
  enterCardboardScreen,
  exitCardboardScreen,
  HeadTracker,
  headingOffset,
  headTrackingAvailable,
  poseFromView,
  quatFromYawPitch,
  stereoViews,
  type ScenePose,
} from "../cardboard";

const CARDBOARD_FOV = (85 * Math.PI) / 180;
const IPD_M = 0.064;

interface CardboardState {
  on: boolean;
  tracker: HeadTracker | null;
  offset: [number, number, number, number] | null;
  pose: ScenePose | null;
  ipdScale: number;
  dragYaw: number;
  dragPitch: number;
  sensor: boolean;
}

interface Manifest {
  fps: number;
  frame_count: number;
  frames: string[];
  splat_counts: number[];
  target_depth: number;
  focal_px: number;
  width: number;
  height: number;
  log_scale_min: number;
  log_scale_max: number;
  /** Moving-camera videos: static scene drawn under every frame (shared SV16 bbox) */
  static?: string;
  static_count?: number;
  /** Per-frame original camera, row-major 4x4 OpenCV camera-to-world */
  cameras?: number[][];
}

interface OrbitState {
  yaw: number;
  pitch: number;
  dist: number;
  target: [number, number, number];
}

const LOAD_CONCURRENCY = 6;

type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const norm = (a: V3): V3 => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

/** Orbit camera in SHARP's OpenCV frame (+y down). yaw=pitch=0 is the original camera. */
function cameraBasis(o: OrbitState) {
  const cp = Math.cos(o.pitch);
  const pos: V3 = [
    o.target[0] + o.dist * Math.sin(o.yaw) * cp,
    o.target[1] - o.dist * Math.sin(o.pitch),
    o.target[2] - o.dist * Math.cos(o.yaw) * cp,
  ];
  const fwd = norm(sub(o.target, pos));
  const right = norm(cross([0, 1, 0], fwd));
  const down = cross(fwd, right);
  return { pos, fwd, right, down };
}

/** Column-major world->camera from a row-major camera->world matrix. */
function viewFromC2w(m: number[]): Float32Array {
  const out = new Float32Array(16);
  const t = [m[3], m[7], m[11]];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) out[c * 4 + r] = m[c * 4 + r]; // R^T
    out[12 + r] = -(m[r] * t[0] + m[4 + r] * t[1] + m[8 + r] * t[2]);
  }
  out[15] = 1;
  return out;
}

/** Orbit state that reproduces a camera (row-major c2w) looking `dist` ahead. */
function orbitFromC2w(m: number[], dist: number): OrbitState {
  const pos: V3 = [m[3], m[7], m[11]];
  const fwd = norm([m[2], m[6], m[10]]);
  return {
    yaw: Math.atan2(-fwd[0], fwd[2]),
    pitch: Math.asin(Math.max(-1, Math.min(1, fwd[1]))),
    dist,
    target: [pos[0] + fwd[0] * dist, pos[1] + fwd[1] * dist, pos[2] + fwd[2] * dist],
  };
}

function viewMatrix(o: OrbitState): Float32Array {
  const { pos, fwd, right, down } = cameraBasis(o);
  // column-major world->camera; rows are the camera axes
  return new Float32Array([
    right[0], down[0], fwd[0], 0,
    right[1], down[1], fwd[1], 0,
    right[2], down[2], fwd[2], 0,
    -dot(right, pos), -dot(down, pos), -dot(fwd, pos), 1,
  ]);
}

interface PlayerProps {
  scene: SceneRecord;
  onClose?: () => void;
  /** show the scene's photo splat (.ply) instead of its 3D video (used for Cardboard) */
  photo?: boolean;
  /** open straight into Cardboard mode */
  autoCardboard?: boolean;
}

export const VideoSplatPlayer: React.FC<PlayerProps> = ({ scene, onClose, photo = false, autoCardboard = false }) => {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [cardboard, setCardboard] = useState(false);
  const [cbUi, setCbUi] = useState(true);
  const cbRef = useRef<CardboardState>({
    on: false, tracker: null, offset: null, pose: null, ipdScale: 1, dragYaw: 0, dragPitch: 0, sensor: false,
  });
  const upRef = useRef<[number, number, number]>(
    photo && scene.camera?.camera_up?.length === 3 ? (scene.camera.camera_up as [number, number, number]) : [0, -1, 0]
  );
  const currentViewRef = useRef<Float32Array | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [loaded, setLoaded] = useState(0);
  const [loadedBytes, setLoadedBytes] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useState(true);
  const [frameIdx, setFrameIdx] = useState(0);

  const framesRef = useRef<(ArrayBuffer | null)[]>([]);
  const staticRef = useRef<ArrayBuffer | null>(null);
  const combinedRef = useRef<ArrayBuffer | null>(null);
  const [follow, setFollow] = useState(true);
  const followRef = useRef(true);
  followRef.current = follow;
  const camsRef = useRef<number[][] | null>(null);
  const orbitRef = useRef<OrbitState>({ yaw: 0, pitch: 0, dist: 2, target: [0, 0, 2] });
  const homeRef = useRef<OrbitState>({ yaw: 0, pitch: 0, dist: 2, target: [0, 0, 2] });
  const viewDirtyRef = useRef(true);
  const playRef = useRef({ playing: false, loop: true, t0: 0, startFrame: 0 });
  const wantedFrameRef = useRef(0);
  const setFrameIdxRef = useRef(setFrameIdx);
  setFrameIdxRef.current = setFrameIdx;
  const vr = useVrSupport();
  const [inVr, setInVr] = useState(false);
  const startXrRef = useRef<((session: any) => Promise<void>) | null>(null);
  const togglePlayRef = useRef<() => void>(() => {});

  // Load manifest + all frames (kept in memory for smooth looping playback)
  useEffect(() => {
    if (!photo || !scene.ply_url) return;
    const abort = new AbortController();
    setManifest(null);
    setLoaded(0);
    setError(null);
    framesRef.current = [];
    staticRef.current = null;
    camsRef.current = null;
    void (async () => {
      try {
        const res = await fetch(scene.ply_url!, { signal: abort.signal });
        if (!res.ok) throw new Error(`Could not load the splat (${res.status})`);
        const buf = await res.arrayBuffer();
        setLoadedBytes(buf.byteLength);
        const { sv16, count } = plyToSv16(buf);
        framesRef.current = [sv16];
        const cam = scene.camera;
        const p = cam?.initial_position ?? [0, 0, 0];
        const l = cam?.initial_look_at ?? [0, 0, 2];
        const td = Math.max(0.3, Math.hypot(l[0] - p[0], l[1] - p[1], l[2] - p[2]));
        homeRef.current = { yaw: 0, pitch: 0, dist: td, target: [0, 0, td] };
        orbitRef.current = { ...homeRef.current, target: [...homeRef.current.target] as V3 };
        viewDirtyRef.current = true;
        setManifest({
          fps: 1, frame_count: 1, frames: ["scene.ply"], splat_counts: [count], target_depth: td,
          focal_px: 1000, width: 1000, height: 1000 * 2 * Math.tan((30 * Math.PI) / 180),
          log_scale_min: SV16_LOG_SCALE_MIN, log_scale_max: SV16_LOG_SCALE_MAX,
        });
        setLoaded(1);
      } catch (err: any) {
        if (!abort.signal.aborted) setError(err?.message || "Failed to load the splat.");
      }
    })();
    return () => abort.abort();
  }, [photo, scene.ply_url]);

  useEffect(() => {
    if (photo || !scene.video_url) return;
    const base = scene.video_url.replace(/manifest\.json$/, "");
    const abort = new AbortController();
    setManifest(null);
    setLoaded(0);
    setLoadedBytes(0);
    setError(null);
    setPlaying(false);
    setFrameIdx(0);
    framesRef.current = [];
    staticRef.current = null;
    combinedRef.current = null;
    camsRef.current = null;
    void (async () => {
      try {
        const res = await fetch(scene.video_url!, { signal: abort.signal });
        if (!res.ok) throw new Error(`Could not load 3D video manifest (${res.status})`);
        const man: Manifest = await res.json();
        framesRef.current = new Array(man.frame_count).fill(null);
        camsRef.current = man.cameras?.length === man.frame_count ? man.cameras : null;
        setFollow(Boolean(camsRef.current));
        if (man.static) {
          const r = await fetch(base + man.static, { signal: abort.signal });
          if (!r.ok) throw new Error(`Static scene failed to load (${r.status})`);
          staticRef.current = await r.arrayBuffer();
        }
        const td = man.target_depth || 2;
        homeRef.current = { yaw: 0, pitch: 0, dist: td, target: [0, 0, td] };
        orbitRef.current = { ...homeRef.current, target: [...homeRef.current.target] as V3 };
        viewDirtyRef.current = true;
        setManifest(man);
        let next = 0;
        let done = 0;
        let bytes = staticRef.current?.byteLength ?? 0;
        const worker = async () => {
          while (next < man.frame_count && !abort.signal.aborted) {
            const i = next++;
            const r = await fetch(base + man.frames[i], { signal: abort.signal });
            if (!r.ok) throw new Error(`Frame ${i} failed to load (${r.status})`);
            const buf = await r.arrayBuffer();
            framesRef.current[i] = buf;
            done++;
            bytes += buf.byteLength;
            if (done % 4 === 0 || done === man.frame_count) {
              setLoaded(done);
              setLoadedBytes(bytes);
            }
          }
        };
        await Promise.all(Array.from({ length: LOAD_CONCURRENCY }, worker));
      } catch (err: any) {
        if (!abort.signal.aborted) setError(err?.message || "Failed to load 3D video.");
      }
    })();
    return () => abort.abort();
  }, [scene.video_url]);

  /** A frame's SV16 data; for moving-camera videos the static scene + this frame's
   *  moving splats in one buffer (all files share one quantisation box). */
  const getFrame = (i: number): ArrayBuffer | null => {
    const fb = framesRef.current[i];
    if (!fb) return null;
    const sb = staticRef.current;
    if (!sb) return fb;
    const sCount = new DataView(sb).getUint32(4, true);
    const fCount = new DataView(fb).getUint32(4, true);
    const need = 32 + 16 * (sCount + fCount);
    let buf = combinedRef.current;
    if (!buf || buf.byteLength < need) buf = combinedRef.current = new ArrayBuffer(need + 16 * 65536);
    const u8 = new Uint8Array(buf);
    u8.set(new Uint8Array(sb, 0, 32 + 16 * sCount), 0);
    u8.set(new Uint8Array(fb, 32, 16 * fCount), 32 + 16 * sCount);
    new DataView(buf).setUint32(4, sCount + fCount, true);
    return buf;
  };
  const getFrameRef = useRef(getFrame);
  getFrameRef.current = getFrame;

  // Renderer, sort worker and the animation loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !manifest) return;
    let renderer: SplatRenderer;
    try {
      renderer = new SplatRenderer(
        canvas,
        Math.max(...manifest.splat_counts, 1) + (manifest.static_count ?? 0),
        manifest.log_scale_min,
        manifest.log_scale_max - manifest.log_scale_min
      );
    } catch (err: any) {
      setError(err?.message || "Could not start the WebGL2 renderer.");
      return;
    }
    const sorter = new Worker(new URL("../video/sortWorker.ts", import.meta.url), { type: "module" });
    const fovY = 2 * Math.atan((0.5 * manifest.height) / manifest.focal_px);
    let gpuFrame = -1; // frame whose data is on the GPU
    let workerFrame = -1; // frame whose positions the worker has cached
    let pending = false;
    let raf = 0;

    sorter.onmessage = (e: MessageEvent<{ frame: number; indices: Uint32Array }>) => {
      pending = false;
      const { frame, indices } = e.data;
      if (frame === gpuFrame) {
        renderer.setOrder(indices);
      } else {
        const buf = getFrameRef.current(frame);
        if (buf) {
          renderer.setFrame(buf, indices);
          gpuFrame = frame;
          setFrameIdxRef.current(frame);
        }
      }
      // A camera move during the sort left viewDirtyRef set, so tick() re-sorts next.
    };

    const requestSort = (frame: number, view: Float32Array) => {
      const buf = getFrameRef.current(frame);
      if (!buf) return false;
      pending = true;
      if (frame === workerFrame) {
        sorter.postMessage({ frame, view });
      } else {
        const count = new DataView(buf).getUint32(4, true);
        sorter.postMessage({ frame, view, buffer: buf.slice(0, 32 + 16 * count) });
        workerFrame = frame;
      }
      return true;
    };

    // Playback clock + sort scheduling, shared by the desktop and WebXR loops
    const update = (now: number, sortView: Float32Array) => {
      const p = playRef.current;
      if (p.playing) {
        const elapsed = (now - p.t0) / 1000;
        let f = p.startFrame + Math.floor(elapsed * manifest.fps);
        if (f >= manifest.frame_count) {
          if (p.loop) {
            f %= manifest.frame_count;
          } else {
            f = manifest.frame_count - 1;
            p.playing = false;
            setPlaying(false);
          }
        }
        wantedFrameRef.current = f;
      }
      const view = sortView;
      if (!pending) {
        const wanted = wantedFrameRef.current;
        if (wanted !== gpuFrame) {
          if (!requestSort(wanted, view) && p.playing) {
            // Not downloaded yet: hold playback here until it arrives
            p.t0 = now - ((gpuFrame >= 0 ? gpuFrame : 0) - p.startFrame) * (1000 / manifest.fps);
          }
          if (framesRef.current[wanted]) viewDirtyRef.current = false;
        } else if (viewDirtyRef.current && gpuFrame >= 0) {
          viewDirtyRef.current = false;
          requestSort(gpuFrame, view);
        }
      }
    };

    const tick = (now: number) => {
      const cams = camsRef.current;
      const shown = gpuFrame >= 0 ? gpuFrame : wantedFrameRef.current;
      const following = Boolean(followRef.current && cams);
      const view = following ? viewFromC2w(cams![shown]) : viewMatrix(orbitRef.current);
      currentViewRef.current = view;
      const cb = cbRef.current;
      if (cb.on && cb.pose) {
        // Cardboard: both eyes side by side, steered by the phone's orientation
        let head = cb.tracker?.get() ?? null;
        if (head) {
          if (!cb.offset) cb.offset = headingOffset(head);
          head = applyOffset(cb.offset, head);
          cb.sensor = true;
          if (cb.dragYaw) head = applyOffset(quatFromYawPitch(cb.dragYaw, 0), head);
        } else {
          head = quatFromYawPitch(cb.dragYaw, cb.dragPitch);
        }
        const [w, h] = renderer.fitCanvas();
        const ipd = IPD_M * cb.ipdScale * (photo ? 1 : 1);
        const { views, center } = stereoViews(cb.pose, head, ipd, w, h, CARDBOARD_FOV);
        viewDirtyRef.current = true; // the head keeps moving: keep re-sorting
        update(now, center);
        renderer.renderViews(null, views);
        raf = requestAnimationFrame(tick);
        return;
      }
      if (following && playRef.current.playing) viewDirtyRef.current = true; // camera moves with the video
      update(now, view);
      renderer.render(view, fovY);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);

    // WebXR: stand at the original camera position (1:1 metric scale from SHARP)
    let xrSession: any = null;
    const placement = placementMatrix(vrPlacement([0, 0, 0], [0, 0, 1], [0, -1, 0]));
    startXrRef.current = async (session: any) => {
      const gl = renderer.context;
      await (gl as any).makeXRCompatible();
      const XRLayer = (window as any).XRWebGLLayer;
      const layer = new XRLayer(session, gl);
      session.updateRenderState({ baseLayer: layer });
      const space = await session.requestReferenceSpace("local");
      xrSession = session;
      cancelAnimationFrame(raf);
      setInVr(true);
      const onXrFrame = (now: number, frame: any) => {
        if (xrSession !== session) return;
        session.requestAnimationFrame(onXrFrame);
        const pose = frame.getViewerPose(space);
        if (!pose) return;
        const views = pose.views.map((v: any) => xrViewParams(v, layer.getViewport(v), placement));
        viewDirtyRef.current = true; // the head is always moving: keep re-sorting
        update(now, views[0].view);
        renderer.renderViews(layer.framebuffer, views);
      };
      session.requestAnimationFrame(onXrFrame);
      session.addEventListener("select", () => togglePlayRef.current());
      session.addEventListener("end", () => {
        if (xrSession !== session) return;
        xrSession = null;
        setInVr(false);
        viewDirtyRef.current = true;
        raf = requestAnimationFrame(tick);
      });
    };

    return () => {
      startXrRef.current = null;
      if (xrSession) {
        const s = xrSession;
        xrSession = null;
        void s.end().catch(() => {});
      }
      cancelAnimationFrame(raf);
      sorter.terminate();
      renderer.dispose();
    };
  }, [manifest]);

  // Orbit / pan / zoom controls (mouse, touch, wheel)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !manifest) return;
    const pointers = new Map<number, { x: number; y: number }>();
    let pinchDist = 0;
    let panMode = false;
    const td = manifest.target_depth || 2;

    let cbStart: { x: number; y: number; moved: boolean } | null = null;
    const onDown = (e: PointerEvent) => {
      if (cbRef.current.on) {
        canvas.setPointerCapture(e.pointerId);
        cbStart = { x: e.clientX, y: e.clientY, moved: false };
        pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        return;
      }
      const cams = camsRef.current;
      if (followRef.current && cams) {
        // Take over from wherever the original camera is right now
        orbitRef.current = orbitFromC2w(cams[wantedFrameRef.current] ?? cams[0], orbitRef.current.dist);
        followRef.current = false;
        setFollow(false);
      }
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      panMode = e.button === 2 || e.shiftKey;
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        pinchDist = Math.hypot(a.x - b.x, a.y - b.y);
      }
    };
    const onMove = (e: PointerEvent) => {
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (cbRef.current.on) {
        // drag turns you around (and looks up/down when there's no motion sensor)
        const cb = cbRef.current;
        if (cbStart && Math.hypot(e.clientX - cbStart.x, e.clientY - cbStart.y) > 10) cbStart.moved = true;
        cb.dragYaw += dx * 0.005;
        if (!cb.sensor) cb.dragPitch = Math.max(-1.4, Math.min(1.4, cb.dragPitch + dy * 0.005));
        return;
      }
      const o = orbitRef.current;
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        if (pinchDist > 0) o.dist = Math.min(4 * td, Math.max(0.15 * td, o.dist * (pinchDist / dist)));
        pinchDist = dist;
      } else if (panMode) {
        const { right, down } = cameraBasis(o);
        const k = o.dist * 0.0015;
        o.target = [
          o.target[0] - (right[0] * dx + down[0] * dy) * k,
          o.target[1] - (right[1] * dx + down[1] * dy) * k,
          o.target[2] - (right[2] * dx + down[2] * dy) * k,
        ];
      } else {
        o.yaw -= dx * 0.005;
        o.pitch = Math.max(-1.3, Math.min(1.3, o.pitch + dy * 0.005));
      }
      viewDirtyRef.current = true;
    };
    const onUp = (e: PointerEvent) => {
      if (cbRef.current.on && cbStart && !cbStart.moved) setCbUi((v) => !v); // tap: show/hide buttons
      cbStart = null;
      pointers.delete(e.pointerId);
      if (pointers.size < 2) pinchDist = 0;
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (cbRef.current.on) return;
      const cams = camsRef.current;
      if (followRef.current && cams) {
        orbitRef.current = orbitFromC2w(cams[wantedFrameRef.current] ?? cams[0], orbitRef.current.dist);
        followRef.current = false;
        setFollow(false);
      }
      const o = orbitRef.current;
      o.dist = Math.min(4 * td, Math.max(0.15 * td, o.dist * Math.exp(e.deltaY * 0.001)));
      viewDirtyRef.current = true;
    };
    const onContext = (e: Event) => e.preventDefault();
    const onDbl = () => resetView();
    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("pointercancel", onUp);
    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("contextmenu", onContext);
    canvas.addEventListener("dblclick", onDbl);
    return () => {
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointercancel", onUp);
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("contextmenu", onContext);
      canvas.removeEventListener("dblclick", onDbl);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [manifest]);

  const resetView = useCallback(() => {
    const h = homeRef.current;
    orbitRef.current = { ...h, target: [...h.target] as V3 };
    viewDirtyRef.current = true;
  }, []);

  const togglePlay = () => {
    const p = playRef.current;
    if (!manifest) return;
    if (p.playing) {
      p.playing = false;
      setPlaying(false);
      return;
    }
    p.startFrame = frameIdx >= manifest.frame_count - 1 && !loop ? 0 : frameIdx;
    p.t0 = performance.now();
    p.playing = true;
    p.loop = loop;
    setPlaying(true);
  };

  const seek = (f: number) => {
    const p = playRef.current;
    wantedFrameRef.current = f;
    p.startFrame = f;
    p.t0 = performance.now();
    setFrameIdx(f);
  };

  useEffect(() => {
    playRef.current.loop = loop;
  }, [loop]);
  togglePlayRef.current = togglePlay;

  // ---------- Cardboard ----------
  const enterCardboard = async () => {
    const cb = cbRef.current;
    if (cb.on) return;
    const view = currentViewRef.current ?? viewMatrix(orbitRef.current);
    const tracker = new HeadTracker();
    await tracker.start(); // inside the tap: iOS asks for motion access here
    if (wrapRef.current) await enterCardboardScreen(wrapRef.current);
    Object.assign(cb, {
      on: true, tracker, offset: null, pose: poseFromView(view, upRef.current), dragYaw: 0, dragPitch: 0, sensor: false,
    });
    setCardboard(true);
    setCbUi(true);
    window.setTimeout(() => setCbUi(false), 3500);
  };

  const exitCardboard = useCallback(async () => {
    const cb = cbRef.current;
    if (!cb.on) return;
    cb.on = false;
    cb.tracker?.stop();
    cb.tracker = null;
    setCardboard(false);
    viewDirtyRef.current = true;
    await exitCardboardScreen();
    if (autoCardboard) onClose?.();
  }, [autoCardboard, onClose]);

  const recenter = () => {
    const cb = cbRef.current;
    cb.offset = null; // next sensor sample becomes "straight ahead"
    cb.dragYaw = 0;
    cb.dragPitch = 0;
  };

  // leaving the player always restores the screen
  useEffect(
    () => () => {
      const cb = cbRef.current;
      if (cb.on) {
        cb.on = false;
        cb.tracker?.stop();
        void exitCardboardScreen();
      }
    },
    []
  );

  // In the app the native side handles fullscreen + sensors, so no tap is needed
  const autoStarted = useRef(false);
  useEffect(() => {
    if (autoCardboard && manifest && !autoStarted.current && (window as any).SplatterApp?.setCardboard) {
      autoStarted.current = true;
      void enterCardboard();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoCardboard, manifest]);

  const enterVr = async () => {
    try {
      const session = await requestVrSession(); // inside the click: a user gesture
      if (!startXrRef.current) {
        await session.end();
        return;
      }
      await startXrRef.current(session);
    } catch (err: any) {
      setError(`Could not start VR: ${err?.message || err}`);
    }
  };

  const total = manifest?.frame_count ?? 0;
  const fps = manifest?.fps ?? 24;
  const allLoaded = total > 0 && loaded >= total;

  return (
    <div ref={wrapRef} className={`video-player ${cardboard ? "cardboard-on" : ""}`}>
      {cardboard && <div className="cardboard-divider" />}
      {cardboard && cbUi && (
        <div className="cardboard-ui">
          <button type="button" onClick={() => void exitCardboard()} title="Leave Cardboard">
            <X size={18} />
          </button>
          <button type="button" onClick={recenter} title="Recenter: look straight ahead">
            <RotateCcw size={18} />
          </button>
          <button
            type="button"
            onClick={() => (cbRef.current.ipdScale = Math.max(0.25, cbRef.current.ipdScale / 1.5))}
            title="Less 3D depth"
          >
            <Minus size={18} />
          </button>
          <span>3D</span>
          <button
            type="button"
            onClick={() => (cbRef.current.ipdScale = Math.min(8, cbRef.current.ipdScale * 1.5))}
            title="More 3D depth"
          >
            <Plus size={18} />
          </button>
          {!photo && (
            <button type="button" onClick={togglePlay} title={playing ? "Pause" : "Play"}>
              {playing ? <Pause size={18} /> : <Play size={18} />}
            </button>
          )}
          {!headTrackingAvailable() && <small>No motion sensor here: drag to look around</small>}
        </div>
      )}
      {autoCardboard && !cardboard && manifest && !(window as any).SplatterApp?.setCardboard && (
        <div className="viewer-overlay-center">
          <div className="empty-state-card">
            <Glasses size={34} className="accent-icon" />
            <h2>Cardboard VR</h2>
            <p>Put the phone in a Cardboard-style viewer. Tap to start, then tap the screen any time for options.</p>
            <button type="button" className="primary-btn" onClick={() => void enterCardboard()}>
              Start Cardboard
            </button>
          </div>
        </div>
      )}
      {onClose && !cardboard && (
        <button className="hud-close video-close" onClick={onClose} title="Close this video (show nothing)">
          ×
        </button>
      )}
      <canvas ref={canvasRef} className="video-canvas" />

      {!manifest && !error && (
        <div className="viewer-loading-pill">
          <Loader2 size={16} className="spin" />
          <span>{photo ? "Loading splat for Cardboard..." : "Loading 3D video..."}</span>
        </div>
      )}
      {manifest && !allLoaded && !error && (
        <div className="viewer-loading-pill">
          <Loader2 size={16} className="spin" />
          <span>
            Loading frames {loaded}/{total} ({(loadedBytes / 1e6).toFixed(0)} MB)
          </span>
        </div>
      )}
      {error && (
        <div className="viewer-overlay-center">
          <div className="empty-state-card error-card">
            <h2>3D Video Error</h2>
            <p className="error-pre">{error}</p>
          </div>
        </div>
      )}

      {manifest && !cardboard && !photo && (
        <div className="video-controls">
          <button type="button" className="icon-btn" onClick={togglePlay} title={playing ? "Pause" : "Play"}>
            {playing ? <Pause size={16} /> : <Play size={16} />}
          </button>
          <input
            type="range"
            className="video-scrubber"
            min={0}
            max={Math.max(0, total - 1)}
            value={frameIdx}
            onChange={(e) => seek(Number(e.target.value))}
            style={{
              background: `linear-gradient(to right, var(--accent) ${
                total ? (100 * loaded) / total : 0
              }%, var(--border-strong) 0)`,
            }}
          />
          <span className="video-time">
            {(frameIdx / fps).toFixed(1)}s / {(total / fps).toFixed(1)}s
          </span>
          <button
            type="button"
            className={`icon-btn ${loop ? "active" : ""}`}
            onClick={() => setLoop((v) => !v)}
            title="Loop"
          >
            <Repeat size={15} />
          </button>
          {manifest.cameras && (
            <button
              type="button"
              className={`icon-btn ${follow ? "active" : ""}`}
              onClick={() => {
                followRef.current = !follow;
                setFollow(!follow);
                viewDirtyRef.current = true;
              }}
              title={follow ? "Following the original camera (drag to look around freely)" : "Follow the original camera"}
            >
              <Video size={15} />
            </button>
          )}
          <button type="button" className="icon-btn" onClick={resetView} title="Reset view (double-click)">
            <RotateCcw size={15} />
          </button>
          <button
            type="button"
            className={`icon-btn ${inVr ? "active" : ""}`}
            onClick={() => void enterVr()}
            disabled={!vr.supported || inVr || !allLoaded}
            title={
              vr.supported
                ? allLoaded
                  ? "View in VR (trigger = play/pause)"
                  : "VR is available once all frames have loaded"
                : vr.reason || "VR unavailable"
            }
          >
            <Glasses size={15} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => void enterCardboard()}
            disabled={!allLoaded}
            title="Cardboard VR: side-by-side view for a phone headset, steered by the phone's motion"
          >
            <span className="cb-label">CB</span>
          </button>
        </div>
      )}
      {!cardboard && !photo && <div className="video-hint">
        {manifest?.static
          ? "Drag: look around (the scene is fused from every frame) · Right/Shift-drag: pan · Scroll: zoom"
          : "Drag: look around · Right/Shift-drag: pan · Scroll: zoom · Best within ~30° of the camera"}
      </div>}
    </div>
  );
};
