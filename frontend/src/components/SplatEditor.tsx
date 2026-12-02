import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import * as THREE from "three";
import {
  Eraser,
  Eye,
  EyeOff,
  Hand,
  Layers,
  Loader2,
  MapPin,
  Move,
  Plus,
  Redo2,
  RotateCcw,
  Save,
  Sparkles,
  SquareDashed,
  Trash2,
  Undo2,
  X,
} from "lucide-react";
import type { SceneRecord } from "../types";
import { revertSplatEdits, saveSplatEdit, type EditLayerPayload } from "../api";
import { packRemoved, parseSplatPly, trimmedPlyBlob, type SplatData } from "../splatData";

/**
 * Splat editor: erase splats with a brush or a box, remove strays, and place other
 * splats (e.g. a character) into the scene. Edits show live by writing straight into
 * the viewer's splat colour data; saving sends erase masks + placements to the server.
 */

type Tool = "navigate" | "erase" | "rect" | "move" | "place";

interface Layer {
  scene: SceneRecord;
  data: SplatData;
  alive: Uint8Array;
  aliveCount: number;
  visible: boolean;
  brightness: number;
  warmth: number;
  /** local centroid: the point that moves / rotates / scales */
  centroid: THREE.Vector3;
  pos: THREE.Vector3;
  yaw: number;
  pitch: number;
  roll: number;
  scale: number;
  align: THREE.Quaternion;
  isBase: boolean;
  /** robust world-ish extent of the splat in its own units */
  size: number;
  /** first index of this layer in the viewer's splat list */
  offset: number;
  /** viewer colours as loaded (RGBA per splat), for live erase / recolour */
  orig: Uint8Array | null;
  url: string;
}

interface UndoStep {
  layer: Layer;
  idx: Uint32Array;
}

interface Props {
  scene: SceneRecord;
  scenes: SceneRecord[];
  onClose: () => void;
  onSaved: (record: SceneRecord, replacedId: string | null) => void;
}

const MAX_LAYERS = 8;
const DEG = Math.PI / 180;

function vec(a: number[] | undefined, d: [number, number, number]): THREE.Vector3 {
  return new THREE.Vector3().fromArray(a && a.length === 3 ? a : d);
}

function gainOf(l: Layer): [number, number, number] {
  const b = l.brightness;
  return [b * (1 + 0.12 * l.warmth), b, b * (1 - 0.12 * l.warmth)];
}

function robustCentroid(d: SplatData, alive: Uint8Array): THREE.Vector3 {
  // median of a sample: one stray splat far away shouldn't move the pivot
  const step = Math.max(1, Math.floor(d.count / 20000));
  const xs: number[] = [], ys: number[] = [], zs: number[] = [];
  for (let i = 0; i < d.count; i += step) {
    if (!alive[i] || d.opacity[i] < 0.2) continue;
    xs.push(d.xyz[3 * i]); ys.push(d.xyz[3 * i + 1]); zs.push(d.xyz[3 * i + 2]);
  }
  const med = (a: number[]) => (a.length ? a.sort((p, q) => p - q)[a.length >> 1] : 0);
  return new THREE.Vector3(med(xs), med(ys), med(zs));
}

function robustSize(d: SplatData): number {
  const step = Math.max(1, Math.floor(d.count / 20000));
  const axes: number[][] = [[], [], []];
  for (let i = 0; i < d.count; i += step) {
    if (d.opacity[i] < 0.2) continue;
    for (let k = 0; k < 3; k++) axes[k].push(d.xyz[3 * i + k]);
  }
  let s2 = 0;
  for (const a of axes) {
    if (!a.length) continue;
    a.sort((p, q) => p - q);
    const span = a[Math.floor(a.length * 0.95)] - a[Math.floor(a.length * 0.05)];
    s2 += span * span;
  }
  return Math.sqrt(s2) || 1;
}

export const SplatEditor: React.FC<Props> = ({ scene, scenes, onClose, onSaved }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<any>(null);
  const layersRef = useRef<Layer[]>([]);
  const liveRef = useRef(true);
  const undoRef = useRef<UndoStep[]>([]);
  const redoRef = useRef<UndoStep[]>([]);
  const cursorRef = useRef<HTMLDivElement | null>(null);

  const [tool, setTool] = useState<Tool>("erase");
  const toolRef = useRef<Tool>("erase");
  toolRef.current = tool;
  const [brush, setBrush] = useState(28);
  const brushRef = useRef(28);
  brushRef.current = brush;
  const [surfaceOnly, setSurfaceOnly] = useState(true);
  const surfaceRef = useRef(true);
  surfaceRef.current = surfaceOnly;
  const [active, setActive] = useState(0);
  const activeRef = useRef(0);
  activeRef.current = active;
  const [, setTick] = useState(0);
  const refresh = useCallback(() => setTick((t) => t + 1), []);
  const [busy, setBusy] = useState<string | null>("Loading splat…");
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [rect, setRect] = useState<{ x0: number; y0: number; x1: number; y1: number; keep: boolean } | null>(null);
  const [showPicker, setShowPicker] = useState(false);
  const [pickerQuery, setPickerQuery] = useState("");
  const [saveName, setSaveName] = useState("");
  const [panelOpen, setPanelOpen] = useState(true);

  const envUp = useMemo(() => vec(scene.camera?.camera_up, [0, -1, 0]).normalize(), [scene.id]);
  // two horizontal axes for pitch / roll
  const [axisA, axisB] = useMemo(() => {
    const ref = Math.abs(envUp.x) < 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 0, 1);
    const a = new THREE.Vector3().crossVectors(envUp, ref).normalize();
    const b = new THREE.Vector3().crossVectors(envUp, a).normalize();
    return [a, b];
  }, [envUp]);

  const layerQuat = useCallback(
    (l: Layer) =>
      new THREE.Quaternion()
        .setFromAxisAngle(envUp, l.yaw)
        .multiply(new THREE.Quaternion().setFromAxisAngle(axisA, l.pitch))
        .multiply(new THREE.Quaternion().setFromAxisAngle(axisB, l.roll))
        .multiply(l.align),
    [envUp, axisA, axisB]
  );

  /** local -> world: world = pos + R * (scale * (x - centroid)) */
  const layerMatrix = useCallback(
    (l: Layer) => {
      const q = layerQuat(l);
      const t = l.pos.clone().sub(l.centroid.clone().multiplyScalar(l.scale).applyQuaternion(q));
      return new THREE.Matrix4().compose(t, q, new THREE.Vector3(l.scale, l.scale, l.scale));
    },
    [layerQuat]
  );

  const sceneOptionsFor = useCallback(
    (l: Layer) => {
      const m = layerMatrix(l);
      const p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
      m.decompose(p, q, s);
      return {
        path: l.url,
        format: GaussianSplats3D.SceneFormat.Ply,
        splatAlphaRemovalThreshold: 0,
        showLoadingUI: false,
        position: p.toArray(),
        rotation: q.toArray(),
        scale: s.toArray(),
      };
    },
    [layerMatrix]
  );

  // ---------- viewer <-> layer data ----------

  const applyTransform = useCallback(
    (i: number) => {
      const v = viewerRef.current;
      const l = layersRef.current[i];
      if (!v || !l) return;
      try {
        const s = v.getSplatScene(i);
        const m = layerMatrix(l);
        m.decompose(s.position, s.quaternion, s.scale);
        s.visible = l.visible;
        v.forceRenderNextFrame?.();
      } catch {
        // scene not built yet
      }
    },
    [layerMatrix]
  );

  /** Write a layer's erase state + colour gain into the viewer's splat colours. */
  const applyColors = useCallback((l: Layer, from = 0, to = l.data.count - 1) => {
    const v = viewerRef.current;
    if (!v || !liveRef.current || !l.orig || to < from) return;
    const mesh = v.splatMesh;
    const colors: Uint8Array = mesh.splatDataTextures.baseData.colors;
    const [gr, gg, gb] = gainOf(l);
    const plain = gr === 1 && gg === 1 && gb === 1;
    const o = l.orig;
    for (let i = from; i <= to; i++) {
      const d = 4 * (l.offset + i);
      const s = 4 * i;
      if (!l.alive[i]) {
        colors[d + 3] = 0;
        continue;
      }
      if (plain) {
        colors[d] = o[s]; colors[d + 1] = o[s + 1]; colors[d + 2] = o[s + 2];
      } else {
        colors[d] = Math.min(255, o[s] * gr);
        colors[d + 1] = Math.min(255, o[s + 1] * gg);
        colors[d + 2] = Math.min(255, o[s + 2] * gb);
      }
      colors[d + 3] = o[s + 3];
    }
    mesh.updateDataTexturesFromBaseData(l.offset + from, l.offset + to);
    v.forceRenderNextFrame?.();
  }, []);

  /** Put the loaded colours back before the viewer rebuilds, so the next snapshot is clean. */
  const restoreOrig = () => {
    const colors: Uint8Array | undefined = viewerRef.current?.splatMesh?.splatDataTextures?.baseData?.colors;
    if (!colors || !liveRef.current) return;
    for (const l of layersRef.current) if (l.orig) colors.set(l.orig, 4 * l.offset);
  };

  /** After (re)building the viewer: find each layer's splats and re-apply edits. */
  const syncViewer = useCallback(() => {
    const v = viewerRef.current;
    const layers = layersRef.current;
    const mesh = v?.splatMesh;
    const base = mesh?.splatDataTextures?.baseData;
    let live = Boolean(base?.colors && base?.centers && typeof mesh?.updateDataTexturesFromBaseData === "function");
    const total = layers.reduce((s, l) => s + l.data.count, 0);
    if (live && mesh.getSplatCount() !== total) live = false;
    let off = 0;
    for (const l of layers) {
      l.offset = off;
      off += l.data.count;
    }
    if (live) {
      // the viewer must hold the splats in file order; check a sample
      const c: Float32Array = base.centers;
      outer: for (const l of layers) {
        const n = l.data.count;
        for (let k = 0; k < 64; k++) {
          const i = Math.floor((k / 63) * (n - 1));
          for (let a = 0; a < 3; a++) {
            const want = l.data.xyz[3 * i + a];
            if (Math.abs(c[3 * (l.offset + i) + a] - want) > 1e-3 * (1 + Math.abs(want))) {
              live = false;
              break outer;
            }
          }
        }
      }
    }
    liveRef.current = live;
    layers.forEach((l, i) => {
      l.orig = live ? base.colors.slice(4 * l.offset, 4 * (l.offset + l.data.count)) : null;
      applyTransform(i);
    });
    if (live) layers.forEach((l) => {
      if (l.aliveCount < l.data.count || l.brightness !== 1 || l.warmth !== 0) applyColors(l);
    });
    if (!live) setNote("Live preview isn't available here: erased splats disappear when you release the brush.");
  }, [applyColors, applyTransform]);

  const disposeViewer = async () => {
    const v = viewerRef.current;
    viewerRef.current = null;
    if (v) {
      try {
        await v.dispose();
      } catch {
        // ignore
      }
    }
    if (mountRef.current) mountRef.current.innerHTML = "";
  };

  /** (Re)create the viewer with all layers, keeping the current camera. */
  const buildViewer = useCallback(async () => {
    const container = mountRef.current;
    if (!container) return;
    const old = viewerRef.current;
    const camPos = old?.camera ? old.camera.position.toArray() : vec(scene.camera?.initial_position, [0, 0, -0.5]).toArray();
    const camTarget = old?.controls ? old.controls.target.toArray() : vec(scene.camera?.initial_look_at, [0, 0, 2.5]).toArray();
    await disposeViewer();
    const viewer = new GaussianSplats3D.Viewer({
      rootElement: container,
      cameraUp: envUp.toArray(),
      initialCameraPosition: camPos,
      initialCameraLookAt: camTarget,
      sharedMemoryForWorkers: Boolean(window.crossOriginIsolated),
      gpuAcceleratedSort: false,
      integerBasedSort: false,
      useBuiltInControls: true,
      dynamicScene: true,
      optimizeSplatData: false,
      selfDrivenMode: true,
    });
    viewerRef.current = viewer;
    const layers = layersRef.current;
    if (!liveRef.current) {
      // no live editing: load trimmed copies instead
      for (const l of layers) {
        if (l.aliveCount < l.data.count) {
          URL.revokeObjectURL(l.url);
          l.url = URL.createObjectURL(trimmedPlyBlob(l.data, l.alive));
        }
      }
    }
    await viewer.addSplatScenes(layers.map(sceneOptionsFor), false);
    if (viewerRef.current !== viewer) return;
    viewer.start();
    if (viewer.controls) viewer.controls.enableDamping = true;
    if (liveRef.current) syncViewer();
    else layers.forEach((_, i) => applyTransform(i));
  }, [envUp, scene.id, sceneOptionsFor, syncViewer, applyTransform]);

  const loadLayerData = async (s: SceneRecord): Promise<{ data: SplatData; url: string }> => {
    const res = await fetch(s.ply_url!);
    if (!res.ok) throw new Error(`Could not download ${s.name} (${res.status})`);
    const buf = await res.arrayBuffer();
    const data = parseSplatPly(buf);
    const url = URL.createObjectURL(new Blob([buf], { type: "application/octet-stream" }));
    return { data, url };
  };

  // Initial load
  useEffect(() => {
    let cancelled = false;
    liveRef.current = true;
    void (async () => {
      try {
        const { data, url } = await loadLayerData(scene);
        if (cancelled) return URL.revokeObjectURL(url);
        const alive = new Uint8Array(data.count).fill(1);
        const c = robustCentroid(data, alive);
        layersRef.current = [{
          scene, data, alive, aliveCount: data.count, visible: true, brightness: 1, warmth: 0,
          centroid: c, pos: c.clone(), yaw: 0, pitch: 0, roll: 0, scale: 1,
          align: new THREE.Quaternion(), isBase: true, size: robustSize(data), offset: 0, orig: null, url,
        }];
        await buildViewer();
        if (!cancelled) setBusy(null);
        refresh();
      } catch (err: any) {
        if (!cancelled) {
          setError(err?.message || "Could not open this splat for editing.");
          setBusy(null);
        }
      }
    })();
    return () => {
      cancelled = true;
      void disposeViewer();
      for (const l of layersRef.current) URL.revokeObjectURL(l.url);
      layersRef.current = [];
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scene.id]);

  // Left button / one finger belong to the tool; right-drag orbits, middle pans, wheel zooms
  useEffect(() => {
    const c = viewerRef.current?.controls;
    if (!c) return;
    c.mouseButtons = tool === "navigate" ? { LEFT: 0, MIDDLE: 1, RIGHT: 2 } : { LEFT: 0, MIDDLE: 2, RIGHT: 0 };
  }, [tool, busy]);

  // ---------- editing ----------

  const pushUndo = (layer: Layer, idx: number[] | Uint32Array) => {
    if (!idx.length) return;
    undoRef.current.push({ layer, idx: idx instanceof Uint32Array ? idx : Uint32Array.from(idx) });
    if (undoRef.current.length > 100) undoRef.current.shift();
    redoRef.current = [];
  };

  const rebuildTimer = useRef<number | null>(null);
  /** Show changed alive flags: live write, or (no live mode) reload soon. */
  const showChanges = (l: Layer, from: number, to: number) => {
    if (liveRef.current) applyColors(l, from, to);
    else {
      if (rebuildTimer.current) window.clearTimeout(rebuildTimer.current);
      rebuildTimer.current = window.setTimeout(() => {
        setBusy("Updating…");
        void buildViewer().finally(() => setBusy(null));
      }, 150);
    }
  };

  const setAlive = (l: Layer, idx: Uint32Array, value: 0 | 1) => {
    let lo = Infinity, hi = -1;
    for (const i of idx) {
      if (l.alive[i] !== value) {
        l.alive[i] = value;
        l.aliveCount += value ? 1 : -1;
      }
      if (i < lo) lo = i;
      if (i > hi) hi = i;
    }
    if (hi >= 0) showChanges(l, lo, hi);
  };

  const undo = () => {
    const step = undoRef.current.pop();
    if (!step || !layersRef.current.includes(step.layer)) return;
    setAlive(step.layer, step.idx, 1);
    redoRef.current.push(step);
    refresh();
  };
  const redo = () => {
    const step = redoRef.current.pop();
    if (!step || !layersRef.current.includes(step.layer)) return;
    setAlive(step.layer, step.idx, 0);
    undoRef.current.push(step);
    refresh();
  };

  /** Screen position (CSS px) and view depth of every splat of a layer. */
  const project = (l: Layer) => {
    const v = viewerRef.current;
    const el = mountRef.current!;
    const W = el.clientWidth, H = el.clientHeight;
    const cam: THREE.PerspectiveCamera = v.camera;
    cam.updateMatrixWorld();
    const m = new THREE.Matrix4()
      .multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse)
      .multiply(layerMatrix(l));
    const e = m.elements;
    const n = l.data.count;
    const xyz = l.data.xyz;
    const sx = new Float32Array(n), sy = new Float32Array(n), w = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
      const cw = e[3] * x + e[7] * y + e[11] * z + e[15];
      w[i] = cw;
      if (cw <= 1e-6) {
        sx[i] = NaN;
        sy[i] = NaN;
        continue;
      }
      sx[i] = ((e[0] * x + e[4] * y + e[8] * z + e[12]) / cw * 0.5 + 0.5) * W;
      sy[i] = (0.5 - (e[1] * x + e[5] * y + e[9] * z + e[13]) / cw * 0.5) * H;
    }
    return { sx, sy, w, W, H };
  };

  // Brush stroke state: projected splats bucketed into screen cells (camera is still while painting)
  const strokeRef = useRef<{
    l: Layer; sx: Float32Array; sy: Float32Array; w: Float32Array;
    cell: number; gw: number; gh: number; start: Int32Array; items: Int32Array;
    surf: Float32Array | null; sg: number; sgw: number; sgh: number; hit: number[];
  } | null>(null);

  const beginStroke = (l: Layer) => {
    const { sx, sy, w, W, H } = project(l);
    const cell = 16;
    const gw = Math.ceil(W / cell) + 1, gh = Math.ceil(H / cell) + 1;
    const n = l.data.count;
    const counts = new Int32Array(gw * gh + 1);
    const cellOf = new Int32Array(n).fill(-1);
    for (let i = 0; i < n; i++) {
      if (!l.alive[i]) continue;
      const x = sx[i], y = sy[i];
      if (!(x >= 0 && x < W && y >= 0 && y < H)) continue;
      const c = Math.floor(y / cell) * gw + Math.floor(x / cell);
      cellOf[i] = c;
      counts[c + 1]++;
    }
    for (let c = 0; c < gw * gh; c++) counts[c + 1] += counts[c];
    const start = counts.slice();
    const fill = counts.slice();
    const items = new Int32Array(counts[gw * gh]);
    for (let i = 0; i < n; i++) if (cellOf[i] >= 0) items[fill[cellOf[i]]++] = i;
    let surf: Float32Array | null = null;
    const sg = 4, sgw = Math.ceil(W / sg) + 1, sgh = Math.ceil(H / sg) + 1;
    if (surfaceRef.current) {
      // nearest opaque splat per 4px cell = the visible surface
      surf = new Float32Array(sgw * sgh).fill(Infinity);
      for (let i = 0; i < n; i++) {
        if (cellOf[i] < 0 || l.data.opacity[i] < 0.15) continue;
        const c = Math.floor(sy[i] / sg) * sgw + Math.floor(sx[i] / sg);
        if (w[i] < surf[c]) surf[c] = w[i];
      }
    }
    strokeRef.current = { l, sx, sy, w, cell, gw, gh, start, items, surf, sg, sgw, sgh, hit: [] };
  };

  const eraseAt = (x: number, y: number) => {
    const s = strokeRef.current;
    if (!s) return;
    const r = brushRef.current, r2 = r * r;
    const cx0 = Math.max(0, Math.floor((x - r) / s.cell)), cx1 = Math.min(s.gw - 1, Math.floor((x + r) / s.cell));
    const cy0 = Math.max(0, Math.floor((y - r) / s.cell)), cy1 = Math.min(s.gh - 1, Math.floor((y + r) / s.cell));
    const l = s.l;
    let lo = Infinity, hi = -1;
    for (let cy = cy0; cy <= cy1; cy++) {
      for (let cx = cx0; cx <= cx1; cx++) {
        const c = cy * s.gw + cx;
        for (let k = s.start[c]; k < s.start[c + 1]; k++) {
          const i = s.items[k];
          if (!l.alive[i]) continue;
          const dx = s.sx[i] - x, dy = s.sy[i] - y;
          if (dx * dx + dy * dy > r2) continue;
          if (s.surf) {
            const gx = Math.floor(s.sx[i] / s.sg), gy = Math.floor(s.sy[i] / s.sg);
            let m = Infinity;
            for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
              const yy = gy + oy, xx = gx + ox;
              if (yy >= 0 && yy < s.sgh && xx >= 0 && xx < s.sgw) m = Math.min(m, s.surf[yy * s.sgw + xx]);
            }
            if (Number.isFinite(m) && s.w[i] > m * 1.04 + 1e-4) continue;
          }
          l.alive[i] = 0;
          l.aliveCount--;
          s.hit.push(i);
          if (i < lo) lo = i;
          if (i > hi) hi = i;
        }
      }
    }
    if (hi >= 0 && liveRef.current) applyColors(l, lo, hi);
  };

  const endStroke = () => {
    const s = strokeRef.current;
    strokeRef.current = null;
    if (!s || !s.hit.length) return;
    pushUndo(s.l, s.hit);
    if (!liveRef.current) showChanges(s.l, 0, s.l.data.count - 1);
    refresh();
  };

  const applyRect = (r: { x0: number; y0: number; x1: number; y1: number; keep: boolean }) => {
    const l = layersRef.current[activeRef.current];
    if (!l) return;
    const x0 = Math.min(r.x0, r.x1), x1 = Math.max(r.x0, r.x1);
    const y0 = Math.min(r.y0, r.y1), y1 = Math.max(r.y0, r.y1);
    if (x1 - x0 < 3 || y1 - y0 < 3) return;
    const { sx, sy } = project(l);
    const hit: number[] = [];
    for (let i = 0; i < l.data.count; i++) {
      if (!l.alive[i]) continue;
      const inside = sx[i] >= x0 && sx[i] <= x1 && sy[i] >= y0 && sy[i] <= y1; // NaN (behind) -> outside
      if (inside !== r.keep) hit.push(i);
    }
    if (!hit.length) return;
    const idx = Uint32Array.from(hit);
    setAlive(l, idx, 0);
    pushUndo(l, idx);
    refresh();
  };

  const removeStrays = () => {
    const l = layersRef.current[activeRef.current];
    if (!l) return;
    setBusy("Finding stray splats…");
    window.setTimeout(() => {
      try {
        const d = l.data;
        const ref = vec(l.scene.camera?.initial_position, [0, 0, 0]);
        const n = d.count;
        const az = new Float32Array(n), el = new Float32Array(n), ld = new Float32Array(n);
        const samples: number[][] = [[], [], []];
        for (let i = 0; i < n; i++) {
          const x = d.xyz[3 * i] - ref.x, y = d.xyz[3 * i + 1] - ref.y, z = d.xyz[3 * i + 2] - ref.z;
          const r = Math.hypot(x, y, z) + 1e-9;
          az[i] = Math.atan2(x, z);
          el[i] = Math.asin(Math.max(-1, Math.min(1, y / r)));
          ld[i] = Math.log(r);
          if (l.alive[i] && (i % 17 === 0)) { samples[0].push(az[i]); samples[1].push(el[i]); samples[2].push(ld[i]); }
        }
        // Cells in (azimuth, elevation, log distance) are equally sized: a patch of size s at
        // distance r spans ~s/r in all three. Size them so a surface cell holds ~16 splats.
        const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
        let nAlive = 0;
        for (let i = 0; i < n; i++) {
          if (!l.alive[i]) continue;
          nAlive++;
          const v3 = [az[i], el[i], ld[i]];
          for (let k = 0; k < 3; k++) { if (v3[k] < lo[k]) lo[k] = v3[k]; if (v3[k] > hi[k]) hi[k] = v3[k]; }
        }
        const pr = (a: number[]) => {
          a.sort((p, q) => p - q);
          return (a[Math.floor(a.length * 0.98)] ?? 1) - (a[Math.floor(a.length * 0.02)] ?? 0);
        };
        const area = Math.max(pr(samples[0]) * pr(samples[1]), 1e-8);
        const K = 4096;
        const ang = Math.max(Math.sqrt((area * 16) / Math.max(1, nAlive)), (Math.max(...hi.map((h, k) => h - lo[k])) + 1e-9) / (K - 8));
        const key = (i: number) => {
          const ia = Math.min(K - 1, Math.floor((az[i] - lo[0]) / ang) + 2);
          const ie = Math.min(K - 1, Math.floor((el[i] - lo[1]) / ang) + 2);
          const id = Math.min(K - 1, Math.floor((ld[i] - lo[2]) / ang) + 2);
          return (ia * K + ie) * K + id;
        };
        const counts = new Map<number, number>();
        const keys = new Float64Array(n);
        for (let i = 0; i < n; i++) {
          if (!l.alive[i]) continue;
          const k = key(i);
          keys[i] = k;
          counts.set(k, (counts.get(k) ?? 0) + 1);
        }
        const hit: number[] = [];
        for (let i = 0; i < n; i++) {
          if (!l.alive[i]) continue;
          if (d.opacity[i] < 0.02) { hit.push(i); continue; }
          const k = keys[i];
          if ((counts.get(k) ?? 0) >= 3) continue;
          let sum = 0;
          for (let da = -1; da <= 1; da++) for (let de = -1; de <= 1; de++) for (let dd = -1; dd <= 1; dd++) {
            sum += counts.get(k + (da * K + de) * K + dd) ?? 0;
          }
          if (sum <= 2) hit.push(i); // alone, or with a single neighbour
        }
        if (hit.length) {
          const idx = Uint32Array.from(hit);
          setAlive(l, idx, 0);
          pushUndo(l, idx);
        }
        setNote(hit.length ? `Removed ${hit.length.toLocaleString()} stray / near-invisible splats (Undo brings them back).` : "No stray splats found.");
        refresh();
      } finally {
        setBusy(null);
      }
    }, 30);
  };

  // ---------- placing layers ----------

  const pivotWorld = (l: Layer) => l.pos.clone();

  const moveDragRef = useRef<{ x: number; y: number; rotate: boolean } | null>(null);

  const dragMove = (dx: number, dy: number, rotate: boolean) => {
    const l = layersRef.current[activeRef.current];
    const v = viewerRef.current;
    if (!l || l.isBase || !v) return;
    if (rotate) {
      l.yaw += dx * 0.01;
    } else {
      const cam: THREE.PerspectiveCamera = v.camera;
      const H = mountRef.current!.clientHeight;
      const dist = cam.position.distanceTo(pivotWorld(l));
      const perPx = (2 * dist * Math.tan((cam.fov * DEG) / 2)) / H;
      const right = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0);
      const up = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 1);
      l.pos.addScaledVector(right, dx * perPx).addScaledVector(up, -dy * perPx);
    }
    applyTransform(activeRef.current);
  };

  /** Click: put the active layer's base on the surface under the cursor. */
  const placeAt = (x: number, y: number) => {
    const ai = activeRef.current;
    const l = layersRef.current[ai];
    if (!l || l.isBase) {
      setNote("Pick an added splat in the layer list first, then click where it should stand.");
      return;
    }
    let best = Infinity;
    let hitPoint: THREE.Vector3 | null = null;
    layersRef.current.forEach((o, oi) => {
      if (oi === ai || !o.visible) return;
      const { sx, sy, w } = project(o);
      const m = layerMatrix(o);
      for (let i = 0; i < o.data.count; i++) {
        if (!o.alive[i] || o.data.opacity[i] < 0.3) continue;
        const dx = sx[i] - x, dy = sy[i] - y;
        if (dx * dx + dy * dy > 36 || w[i] >= best) continue;
        best = w[i];
        hitPoint = new THREE.Vector3(o.data.xyz[3 * i], o.data.xyz[3 * i + 1], o.data.xyz[3 * i + 2]).applyMatrix4(m);
      }
    });
    if (!hitPoint) {
      setNote("No surface under the cursor — click on the ground of the scene.");
      return;
    }
    // lowest point of the layer along "up", relative to its pivot
    const q = layerQuat(l);
    const hs: number[] = [];
    const step = Math.max(1, Math.floor(l.data.count / 40000));
    const p = new THREE.Vector3();
    for (let i = 0; i < l.data.count; i += step) {
      if (!l.alive[i] || l.data.opacity[i] < 0.3) continue;
      p.set(l.data.xyz[3 * i], l.data.xyz[3 * i + 1], l.data.xyz[3 * i + 2]).sub(l.centroid).multiplyScalar(l.scale).applyQuaternion(q);
      hs.push(p.dot(envUp));
    }
    hs.sort((a, b) => a - b);
    const bottom = hs.length ? hs[Math.floor(hs.length * 0.01)] : 0;
    l.pos.copy(hitPoint as THREE.Vector3).addScaledVector(envUp, -bottom);
    applyTransform(ai);
    refresh();
  };

  const addLayer = async (s: SceneRecord) => {
    setShowPicker(false);
    if (layersRef.current.length >= MAX_LAYERS) return;
    setBusy(`Loading ${s.name}…`);
    try {
      const { data, url } = await loadLayerData(s);
      const alive = new Uint8Array(data.count).fill(1);
      const v = viewerRef.current;
      const c = robustCentroid(data, alive);
      const target: THREE.Vector3 = v?.controls?.target?.clone() ?? new THREE.Vector3();
      const camDist = v?.camera ? v.camera.position.distanceTo(target) : 2;
      const layerUp = vec(s.camera?.camera_up, [0, -1, 0]).normalize();
      const size = robustSize(data);
      const l: Layer = {
        scene: s, data, alive, aliveCount: data.count, visible: true, brightness: 1, warmth: 0,
        centroid: c, pos: target, yaw: 0, pitch: 0, roll: 0,
        scale: Math.max(1e-4, (0.35 * camDist) / size),
        align: new THREE.Quaternion().setFromUnitVectors(layerUp, envUp),
        isBase: false, size, offset: 0, orig: null, url,
      };
      if (liveRef.current && v) restoreOrig();
      layersRef.current = [...layersRef.current, l];
      if (liveRef.current && v) {
        await v.addSplatScenes([sceneOptionsFor(l)], false);
        syncViewer();
      } else {
        await buildViewer();
      }
      setActive(layersRef.current.length - 1);
      setTool("move");
      setNote("Drag to move · Shift+drag to turn · scroll to resize · Place tool: click the floor to stand it there.");
    } catch (err: any) {
      layersRef.current = layersRef.current.filter((x) => x.scene.id !== s.id || x.isBase);
      setError(err?.message || "Could not add that splat.");
    } finally {
      setBusy(null);
      refresh();
    }
  };

  const removeLayer = async (i: number) => {
    const l = layersRef.current[i];
    if (!l || l.isBase) return;
    setBusy("Removing…");
    try {
      if (liveRef.current) restoreOrig();
      layersRef.current = layersRef.current.filter((x) => x !== l);
      undoRef.current = undoRef.current.filter((u) => u.layer !== l);
      redoRef.current = redoRef.current.filter((u) => u.layer !== l);
      const v = viewerRef.current;
      if (liveRef.current && v) {
        await v.removeSplatScenes([i], false);
        syncViewer();
      } else {
        await buildViewer();
      }
      URL.revokeObjectURL(l.url);
      setActive(0);
    } catch (err: any) {
      setError(err?.message || "Could not remove that layer.");
    } finally {
      setBusy(null);
      refresh();
    }
  };

  // ---------- pointer + keyboard ----------

  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;
    const pos = (e: PointerEvent | WheelEvent) => {
      const r = el.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };
    let down = false;
    const ours = (e: PointerEvent) => toolRef.current !== "navigate" && (e.pointerType !== "mouse" || e.button === 0);
    const onDown = (e: PointerEvent) => {
      if (!viewerRef.current || busyRef.current || !ours(e)) return;
      e.stopPropagation();
      e.preventDefault();
      el.setPointerCapture(e.pointerId);
      down = true;
      const { x, y } = pos(e);
      const l = layersRef.current[activeRef.current];
      const t = toolRef.current;
      if (t === "erase" && l) {
        beginStroke(l);
        eraseAt(x, y);
      } else if (t === "rect") {
        setRect({ x0: x, y0: y, x1: x, y1: y, keep: e.shiftKey });
      } else if (t === "move") {
        if (l?.isBase) setNote("The first splat is the base scene and stays put — select an added splat to move it.");
        moveDragRef.current = { x, y, rotate: e.shiftKey };
      } else if (t === "place") {
        placeAt(x, y);
      }
    };
    const onMove = (e: PointerEvent) => {
      const { x, y } = pos(e);
      if (cursorRef.current) {
        cursorRef.current.style.transform = `translate(${x - brushRef.current}px, ${y - brushRef.current}px)`;
        cursorRef.current.style.opacity = "1";
      }
      if (!down) return;
      e.stopPropagation();
      const t = toolRef.current;
      if (t === "erase") eraseAt(x, y);
      else if (t === "rect") setRect((r) => (r ? { ...r, x1: x, y1: y } : r));
      else if (t === "move" && moveDragRef.current) {
        const m = moveDragRef.current;
        dragMove(x - m.x, y - m.y, m.rotate || e.shiftKey);
        m.x = x;
        m.y = y;
      }
    };
    const onUp = (e: PointerEvent) => {
      if (!down) return;
      down = false;
      e.stopPropagation();
      try {
        el.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      const t = toolRef.current;
      if (t === "erase") endStroke();
      else if (t === "rect") {
        setRect((r) => {
          if (r) window.setTimeout(() => applyRect(r), 0);
          return null;
        });
      } else if (t === "move") {
        moveDragRef.current = null;
        refresh();
      }
    };
    const onWheel = (e: WheelEvent) => {
      if (toolRef.current !== "move") return;
      const l = layersRef.current[activeRef.current];
      if (!l || l.isBase) return;
      e.stopPropagation();
      e.preventDefault();
      l.scale *= Math.exp(-e.deltaY * 0.0015);
      applyTransform(activeRef.current);
      refresh();
    };
    el.addEventListener("pointerdown", onDown, true);
    el.addEventListener("pointermove", onMove, true);
    el.addEventListener("pointerup", onUp, true);
    el.addEventListener("pointercancel", onUp, true);
    el.addEventListener("wheel", onWheel, { capture: true, passive: false });
    return () => {
      el.removeEventListener("pointerdown", onDown, true);
      el.removeEventListener("pointermove", onMove, true);
      el.removeEventListener("pointerup", onUp, true);
      el.removeEventListener("pointercancel", onUp, true);
      el.removeEventListener("wheel", onWheel, true);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const busyRef = useRef<string | null>(null);
  busyRef.current = busy;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT")) return;
      const k = e.key.toLowerCase();
      let handled = true;
      if ((e.ctrlKey || e.metaKey) && k === "z") (e.shiftKey ? redo : undo)();
      else if ((e.ctrlKey || e.metaKey) && k === "y") redo();
      else if (e.ctrlKey || e.metaKey || e.altKey) handled = false;
      else if (k === "v") setTool("navigate");
      else if (k === "e") setTool("erase");
      else if (k === "r") setTool("rect");
      else if (k === "g") setTool("move");
      else if (k === "f") setTool("place");
      else if (k === "[") setBrush((b) => Math.max(4, Math.round(b / 1.2)));
      else if (k === "]") setBrush((b) => Math.min(300, Math.round(b * 1.2)));
      else if (k === "escape") setTool("navigate");
      else handled = false;
      if (handled) {
        e.preventDefault();
        e.stopImmediatePropagation(); // keep the viewer's own shortcuts out of it
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ---------- saving ----------

  const [saving, setSaving] = useState(false);
  const payload = (): EditLayerPayload[] =>
    layersRef.current.map((l) => {
      const g = gainOf(l);
      return {
        scene_id: l.scene.id,
        removed: packRemoved(l.alive),
        matrix: l.isBase ? null : layerMatrix(l).clone().transpose().toArray(),
        gain: g.every((x) => Math.abs(x - 1) < 1e-4) ? null : g,
      };
    });

  const changed = () =>
    layersRef.current.length > 1 ||
    layersRef.current.some((l) => l.aliveCount < l.data.count || l.brightness !== 1 || l.warmth !== 0);

  const save = async (mode: "overwrite" | "new") => {
    if (!changed()) {
      setNote("Nothing to save yet.");
      return;
    }
    setSaving(true);
    setError(null);
    try {
      const rec = await saveSplatEdit(payload(), mode, saveName.trim() || undefined);
      onSaved(rec, mode === "overwrite" ? scene.id : null);
    } catch (err: any) {
      setError(err?.message || "Saving failed.");
    } finally {
      setSaving(false);
    }
  };

  const revert = async () => {
    if (!window.confirm("Put back the splat as it was generated? Your saved edits to it are discarded.")) return;
    try {
      const rec = await revertSplatEdits(scene.id);
      onSaved(rec, scene.id);
    } catch (err: any) {
      setError(err?.message || "Could not revert.");
    }
  };

  // ---------- UI ----------

  const layers = layersRef.current;
  const activeLayer = layers[active];
  const canOverwrite = layers.length === 1;
  const candidates = scenes.filter(
    (s) =>
      s.status === "completed" && s.ply_url && s.kind !== "video" &&
      !layers.some((l) => l.scene.id === s.id) &&
      `${s.name} ${s.backend}`.toLowerCase().includes(pickerQuery.toLowerCase())
  );
  const setLayer = (fn: (l: Layer) => void, colours = false) => {
    if (!activeLayer) return;
    fn(activeLayer);
    applyTransform(active);
    if (colours) {
      if (liveRef.current) applyColors(activeLayer);
      else setNote("Colour changes are applied when you save.");
    }
    refresh();
  };
  const toolBtn = (id: Tool, icon: React.ReactNode, label: string, key: string) => (
    <button
      className={`toolbar-btn ${tool === id ? "active" : ""}`}
      onClick={() => setTool(id)}
      title={`${label} (${key})`}
    >
      {icon}
      <span>{label}</span>
    </button>
  );

  return (
    <div className="viewer-shell editor-shell">
      <div
        ref={mountRef}
        className={`viewer-canvas-mount ${tool === "erase" ? "cursor-none" : tool !== "navigate" ? "cursor-cross" : ""}`}
      />

      {tool === "erase" && (
        <div ref={cursorRef} className="brush-cursor" style={{ width: brush * 2, height: brush * 2, opacity: 0 }} />
      )}
      {rect && (
        <div
          className={`select-rect ${rect.keep ? "keep" : ""}`}
          style={{
            left: Math.min(rect.x0, rect.x1), top: Math.min(rect.y0, rect.y1),
            width: Math.abs(rect.x1 - rect.x0), height: Math.abs(rect.y1 - rect.y0),
          }}
        />
      )}

      <div className="editor-topbar">
        <div className="editor-tools">
          {toolBtn("navigate", <Hand size={14} />, "View", "V")}
          {toolBtn("erase", <Eraser size={14} />, "Erase", "E")}
          {toolBtn("rect", <SquareDashed size={14} />, "Box", "R")}
          {layers.length > 1 && toolBtn("move", <Move size={14} />, "Move", "G")}
          {layers.length > 1 && toolBtn("place", <MapPin size={14} />, "Place", "F")}
          <span className="editor-sep" />
          <button className="toolbar-btn" onClick={undo} disabled={!undoRef.current.length} title="Undo (Ctrl+Z)">
            <Undo2 size={14} />
          </button>
          <button className="toolbar-btn" onClick={redo} disabled={!redoRef.current.length} title="Redo (Ctrl+Shift+Z)">
            <Redo2 size={14} />
          </button>
          <button className="toolbar-btn" onClick={removeStrays} title="Remove floating stray splats and near-invisible ones from the selected layer">
            <Sparkles size={14} />
            <span>Clean strays</span>
          </button>
        </div>
        {tool === "erase" && (
          <div className="editor-tools">
            <label className="editor-field" title="Brush size ([ and ])">
              Size
              <input type="range" min={4} max={300} value={brush} onChange={(e) => setBrush(Number(e.target.value))} />
            </label>
            <button
              className={`toolbar-btn ${surfaceOnly ? "active" : ""}`}
              onClick={() => setSurfaceOnly(true)}
              title="Erase only the front-most surface under the brush"
            >
              Surface
            </button>
            <button
              className={`toolbar-btn ${!surfaceOnly ? "active" : ""}`}
              onClick={() => setSurfaceOnly(false)}
              title="Erase everything under the brush, all the way through"
            >
              Through
            </button>
          </div>
        )}
      </div>

      <div className={`editor-panel ${panelOpen ? "" : "collapsed"}`}>
        <div className="editor-panel-head">
          <Layers size={14} />
          <span>Layers</span>
          <button className="icon-btn-xs" onClick={() => setPanelOpen((v) => !v)} title={panelOpen ? "Collapse" : "Expand"}>
            {panelOpen ? "–" : "+"}
          </button>
        </div>
        {panelOpen && (
          <>
            <div className="layer-list">
              {layers.map((l, i) => (
                <div
                  key={l.scene.id}
                  className={`layer-row ${i === active ? "active" : ""}`}
                  onClick={() => setActive(i)}
                >
                  <button
                    className="icon-btn-xs"
                    title={l.visible ? "Hide while editing (still saved)" : "Show"}
                    onClick={(e) => {
                      e.stopPropagation();
                      l.visible = !l.visible;
                      applyTransform(i);
                      refresh();
                    }}
                  >
                    {l.visible ? <Eye size={13} /> : <EyeOff size={13} />}
                  </button>
                  <div className="layer-name">
                    <span>{l.scene.name}</span>
                    <small>
                      {i === 0 ? "base · " : ""}
                      {l.aliveCount.toLocaleString()}
                      {l.aliveCount < l.data.count ? ` / ${l.data.count.toLocaleString()}` : ""} splats
                    </small>
                  </div>
                  {!l.isBase && (
                    <button
                      className="icon-btn-xs"
                      title="Remove this layer"
                      onClick={(e) => {
                        e.stopPropagation();
                        void removeLayer(i);
                      }}
                    >
                      <Trash2 size={13} />
                    </button>
                  )}
                </div>
              ))}
            </div>
            {layers.length < MAX_LAYERS && (
              <button className="secondary-btn" onClick={() => setShowPicker(true)} disabled={Boolean(busy)}>
                <Plus size={13} />
                <span>Add splat</span>
              </button>
            )}

            {activeLayer && (
              <div className="layer-props">
                {!activeLayer.isBase && (
                  <>
                    <label className="editor-field">
                      Size ×{activeLayer.scale.toPrecision(3)}
                      <input
                        type="range" min={-4} max={4} step={0.01}
                        value={Math.log10(Math.max(1e-4, activeLayer.scale * activeLayer.size))}
                        onChange={(e) => setLayer((l) => { l.scale = Math.pow(10, Number(e.target.value)) / l.size; })}
                        title="Overall size of this splat"
                      />
                    </label>
                    <label className="editor-field">
                      Turn {Math.round(((activeLayer.yaw / DEG) % 360 + 540) % 360 - 180)}°
                      <input
                        type="range" min={-180} max={180} step={1}
                        value={Math.round(((activeLayer.yaw / DEG) % 360 + 540) % 360 - 180)}
                        onChange={(e) => setLayer((l) => { l.yaw = Number(e.target.value) * DEG; })}
                      />
                    </label>
                    <label className="editor-field">
                      Tilt fwd {Math.round(activeLayer.pitch / DEG)}°
                      <input
                        type="range" min={-90} max={90} step={1} value={Math.round(activeLayer.pitch / DEG)}
                        onChange={(e) => setLayer((l) => { l.pitch = Number(e.target.value) * DEG; })}
                      />
                    </label>
                    <label className="editor-field">
                      Tilt side {Math.round(activeLayer.roll / DEG)}°
                      <input
                        type="range" min={-90} max={90} step={1} value={Math.round(activeLayer.roll / DEG)}
                        onChange={(e) => setLayer((l) => { l.roll = Number(e.target.value) * DEG; })}
                      />
                    </label>
                    <button
                      className="secondary-btn"
                      onClick={() => setLayer((l) => {
                        l.yaw = l.pitch = l.roll = 0;
                      })}
                    >
                      <RotateCcw size={12} />
                      <span>Straighten</span>
                    </button>
                  </>
                )}
                <label className="editor-field">
                  Brightness {Math.round(activeLayer.brightness * 100)}%
                  <input
                    type="range" min={0.4} max={1.8} step={0.01} value={activeLayer.brightness}
                    onChange={(e) => setLayer((l) => { l.brightness = Number(e.target.value); }, true)}
                  />
                </label>
                <label className="editor-field">
                  Warmth {activeLayer.warmth > 0 ? "+" : ""}{activeLayer.warmth.toFixed(2)}
                  <input
                    type="range" min={-1} max={1} step={0.01} value={activeLayer.warmth}
                    onChange={(e) => setLayer((l) => { l.warmth = Number(e.target.value); }, true)}
                  />
                </label>
              </div>
            )}

            <div className="editor-save">
              <input
                className="text-input"
                placeholder={layers.length > 1 ? "Name for the combined scene" : "Name for the copy"}
                value={saveName}
                onChange={(e) => setSaveName(e.target.value)}
              />
              {canOverwrite && (
                <button
                  className="primary-btn"
                  disabled={saving || Boolean(busy)}
                  onClick={() => void save("overwrite")}
                  title="Replace this scene's splat (the generated original is kept and can be restored)"
                >
                  {saving ? <Loader2 size={14} className="spin" /> : <Save size={14} />}
                  <span>Save</span>
                </button>
              )}
              <button
                className={canOverwrite ? "secondary-btn" : "primary-btn"}
                disabled={saving || Boolean(busy)}
                onClick={() => void save("new")}
                title="Save as a new scene in the gallery"
              >
                {saving && !canOverwrite ? <Loader2 size={14} className="spin" /> : <Save size={14} />}
                <span>{canOverwrite ? "Save as copy" : "Save combined scene"}</span>
              </button>
              {Boolean(scene.params?.edited) && !scene.params?.edited_from && layers.length === 1 && (
                <button className="secondary-btn" onClick={() => void revert()} title="Restore the splat as generated">
                  <RotateCcw size={13} />
                  <span>Revert to original</span>
                </button>
              )}
              <button className="secondary-btn" onClick={onClose}>
                <X size={13} />
                <span>Close editor</span>
              </button>
            </div>
          </>
        )}
      </div>

      <div className="viewer-hint editor-hint">
        {tool === "navigate"
          ? "Drag: orbit · Right-drag: pan · Scroll: zoom"
          : tool === "erase"
          ? "Paint to erase · Right-drag: orbit · Scroll: zoom · [ ] brush size · Ctrl+Z undo"
          : tool === "rect"
          ? "Drag a box to erase inside it · Shift+drag: keep only what's inside · Right-drag: orbit"
          : tool === "move"
          ? "Drag: move · Shift+drag: turn · Scroll: resize · Right-drag: orbit"
          : "Click the floor where the selected splat should stand"}
      </div>

      {(note || error) && (
        <div className={`editor-note ${error ? "error" : ""}`}>
          <span>{error || note}</span>
          <button className="icon-btn-xs" onClick={() => { setError(null); setNote(null); }}>×</button>
        </div>
      )}

      {busy && (
        <div className="viewer-loading-pill">
          <Loader2 size={16} className="spin" />
          <span>{busy}</span>
        </div>
      )}

      {showPicker && (
        <div className="editor-picker">
          <div className="editor-panel-head">
            <span>Add a splat to this scene</span>
            <button className="icon-btn-xs" onClick={() => setShowPicker(false)}>×</button>
          </div>
          <input
            className="text-input"
            autoFocus
            placeholder="Search…"
            value={pickerQuery}
            onChange={(e) => setPickerQuery(e.target.value)}
          />
          <div className="picker-list">
            {candidates.length === 0 && <div className="picker-empty">No other finished photo splats.</div>}
            {candidates.map((s) => (
              <button key={s.id} className="picker-item" onClick={() => void addLayer(s)}>
                {s.image_url ? <img src={s.image_url} alt="" /> : <div className="picker-noimg" />}
                <span>{s.name}</span>
                <small>{s.backend}</small>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
