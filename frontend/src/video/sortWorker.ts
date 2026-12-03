/// <reference lib="webworker" />
// Depth-sorts one SV16 frame's splats front-to-back for the given view matrix.
// Positions are decoded once per frame and cached, so camera-only re-sorts are cheap.
//
// With `lod` set it also thins the splats out for speed (phones):
//  - splats outside the view are skipped;
//  - splats that would be tiny on screen (far away) are kept with probability
//    p = alpha * (radius_px / targetPx)^2 and drawn 1/sqrt(p) times bigger, so the
//    surface they cover still looks the same while far fewer are drawn. Each splat has
//    a fixed rank, so zooming in brings back the same splats every time (no flicker);
//  - targetPx grows until at most `budget` splats are drawn.

export interface LodParams {
  fx: number;
  fy: number;
  /** half the view size in pixels */
  halfW: number;
  halfH: number;
  /** max splats to draw */
  budget: number;
  /** splats with a screen radius (1 sigma) below this get thinned out, even under budget */
  minPx: number;
  /** keep splats this far outside the view (1 = exactly the view); more when the head turns */
  margin: number;
  logScaleMin: number;
  logScaleRange: number;
}

interface SortRequest {
  frame: number;
  view: Float32Array; // column-major world->camera (OpenCV: +z forward)
  buffer?: ArrayBuffer; // SV16 frame (header + splats); omitted when re-sorting the cached frame
  lod?: LodParams;
}

let cachedFrame = -1;
let cachedBuffer: ArrayBuffer | null = null;
let positions = new Float32Array(0);
let maxScale = new Float32Array(0); // largest axis, world units
let alpha = new Float32Array(0);
let rank = new Float32Array(0);
let count = 0;
let depthKeys = new Uint32Array(0);
let depths = new Float32Array(0);
let keptIdx = new Uint32Array(0);
let keptMul = new Float32Array(0);
let decodedLs: [number, number] = [NaN, NaN];
const counts = new Uint32Array(65536);
const starts = new Uint32Array(65536);
const HIST = 256;
const hist = new Float64Array(HIST);
const histVal = new Float64Array(HIST);

function decode(buffer: ArrayBuffer, lod?: LodParams): void {
  const dv = new DataView(buffer);
  count = dv.getUint32(4, true);
  const bmin = [dv.getFloat32(8, true), dv.getFloat32(12, true), dv.getFloat32(16, true)];
  const bmax = [dv.getFloat32(20, true), dv.getFloat32(24, true), dv.getFloat32(28, true)];
  const ext = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
  const u16 = new Uint16Array(buffer, 32, count * 8); // 16 bytes = 8 uint16 per splat
  if (positions.length < count * 3) positions = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const o = i * 8;
    positions[i * 3] = bmin[0] + (u16[o] / 65535) * ext[0];
    positions[i * 3 + 1] = bmin[1] + (u16[o + 1] / 65535) * ext[1];
    positions[i * 3 + 2] = bmin[2] + (u16[o + 2] / 65535) * ext[2];
  }
  decodedLs = [NaN, NaN];
  if (lod) decodeLod(buffer, lod);
}

function decodeLod(buffer: ArrayBuffer, lod: LodParams): void {
  if (maxScale.length < count) {
    maxScale = new Float32Array(count);
    alpha = new Float32Array(count);
    rank = new Float32Array(count);
  }
  const u8 = new Uint8Array(buffer, 32, count * 16);
  const k = lod.logScaleRange / 255;
  for (let i = 0; i < count; i++) {
    const o = i * 16;
    const s = Math.max(u8[o + 6], u8[o + 7], u8[o + 8]);
    maxScale[i] = Math.exp(s * k + lod.logScaleMin);
    alpha[i] = u8[o + 15] / 255;
    // golden-ratio sequence: neighbouring splats get well spread ranks, so any
    // fraction of them is an even sample of the surface
    rank[i] = (i * 0.6180339887498949) % 1;
  }
  decodedLs = [lod.logScaleMin, lod.logScaleRange];
}

function grow(n: number): void {
  if (depthKeys.length < n) {
    depthKeys = new Uint32Array(n);
    depths = new Float32Array(n);
    keptIdx = new Uint32Array(n);
    keptMul = new Float32Array(n);
  }
}

self.onmessage = (e: MessageEvent<SortRequest>) => {
  const { frame, view, buffer, lod } = e.data;
  if (buffer) {
    decode(buffer, lod);
    cachedFrame = frame;
    cachedBuffer = buffer;
  } else if (frame !== cachedFrame) {
    return; // main thread will resend with the frame's data
  }
  grow(count);

  const m0 = view[0], m4 = view[4], m8 = view[8], m12 = view[12];
  const m1 = view[1], m5 = view[5], m9 = view[9], m13 = view[13];
  const m2 = view[2], m6 = view[6], m10 = view[10], m14 = view[14];

  // ---- choose which splats to draw ----
  let n = 0;
  let mulOut: Float32Array | null = null;
  if (lod) {
    if ((decodedLs[0] !== lod.logScaleMin || decodedLs[1] !== lod.logScaleRange) && cachedBuffer) {
      decodeLod(cachedBuffer, lod); // LOD switched on for an already cached frame
    }
    const limX = lod.halfW * lod.margin, limY = lod.halfH * lod.margin;
    // pass 1: visible splats and their "weight" v = alpha * r_px^2 (screen coverage)
    hist.fill(0);
    histVal.fill(0);
    let nv = 0;
    for (let i = 0; i < count; i++) {
      const x = positions[i * 3], y = positions[i * 3 + 1], zc = positions[i * 3 + 2];
      const z = m2 * x + m6 * y + m10 * zc + m14;
      if (z < 0.02) continue;
      const iz = 1 / z;
      const rx = lod.fx * maxScale[i] * iz; // 1-sigma radius in pixels
      const px = (m0 * x + m4 * y + m8 * zc + m12) * lod.fx * iz;
      const py = (m1 * x + m5 * y + m9 * zc + m13) * lod.fy * iz;
      const pad = 3 * rx;
      if (px - pad > limX || px + pad < -limX || py - pad > limY || py + pad < -limY) continue;
      const v = alpha[i] * rx * rx;
      depths[nv] = z;
      keptIdx[nv] = i;
      keptMul[nv] = v;
      nv++;
      // log2 histogram of v, from 2^-16 to 2^16 px^2
      let b = ((Math.log2(v + 1e-30) + 16) * (HIST / 32)) | 0;
      b = b < 0 ? 0 : b >= HIST ? HIST - 1 : b;
      hist[b]++;
      histVal[b] += v;
    }
    // pass 2: smallest target size t (px^2) whose expected draw count fits the budget.
    // expected(t) = sum over splats of min(1, v / t)
    const expected = (t: number) => {
      let s = 0;
      for (let b = 0; b < HIST; b++) {
        if (!hist[b]) continue;
        const hi = Math.pow(2, ((b + 1) * 32) / HIST - 16);
        s += hi <= t ? histVal[b] / t : hist[b]; // bins straddling t count as kept: errs low
      }
      return s;
    };
    let t = lod.minPx * lod.minPx;
    if (expected(t) > lod.budget) {
      let lo = t, hi = t;
      while (expected(hi) > lod.budget && hi < 1e8) hi *= 2;
      for (let it = 0; it < 24; it++) {
        const mid = Math.sqrt(lo * hi);
        if (expected(mid) > lod.budget) lo = mid;
        else hi = mid;
      }
      t = hi;
    }
    // pass 3: keep with probability p = v / t, enlarged by 1/sqrt(p)
    for (let j = 0; j < nv; j++) {
      const i = keptIdx[j];
      const p = keptMul[j] / t;
      if (p >= 1) {
        keptMul[n] = 1;
      } else {
        if (rank[i] >= p) continue;
        keptMul[n] = Math.min(1 / Math.sqrt(p), 16);
      }
      keptIdx[n] = i;
      depths[n] = depths[j];
      n++;
    }
    mulOut = keptMul;
  } else {
    for (let i = 0; i < count; i++) {
      depths[i] = m2 * positions[i * 3] + m6 * positions[i * 3 + 1] + m10 * positions[i * 3 + 2] + m14;
      keptIdx[i] = i;
    }
    n = count;
  }

  // ---- counting sort by camera depth, quantised to 16 bits over its range ----
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (let j = 0; j < n; j++) {
    const z = depths[j];
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const scale = 65535 / Math.max(maxZ - minZ, 1e-6);
  counts.fill(0);
  for (let j = 0; j < n; j++) {
    const k = ((depths[j] - minZ) * scale) | 0;
    depthKeys[j] = k;
    counts[k]++;
  }
  // Ascending depth = nearest first (front-to-back "under" compositing)
  starts[0] = 0;
  for (let k = 1; k < 65536; k++) starts[k] = starts[k - 1] + counts[k - 1];
  const indices = new Uint32Array(n);
  const sizes = mulOut ? new Float32Array(n) : null;
  for (let j = 0; j < n; j++) {
    const dst = starts[depthKeys[j]]++;
    indices[dst] = keptIdx[j];
    if (sizes) sizes[dst] = mulOut![j];
  }

  const transfer: Transferable[] = [indices.buffer];
  if (sizes) transfer.push(sizes.buffer);
  (self as unknown as Worker).postMessage({ frame, indices, sizes, count: n, total: count }, transfer);
};

export {};
