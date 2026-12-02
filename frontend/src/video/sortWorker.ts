/// <reference lib="webworker" />
// Depth-sorts one SV16 frame's splats front-to-back for the given view matrix.
// Positions are decoded once per frame and cached, so camera-only re-sorts are cheap.

interface SortRequest {
  frame: number;
  view: Float32Array; // column-major world->camera (OpenCV: +z forward)
  buffer?: ArrayBuffer; // SV16 frame (header + splats); omitted when re-sorting the cached frame
}

let cachedFrame = -1;
let positions = new Float32Array(0);
let count = 0;
let depthKeys = new Uint32Array(0);
const counts = new Uint32Array(65536);
const starts = new Uint32Array(65536);

function decode(buffer: ArrayBuffer): void {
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
}

self.onmessage = (e: MessageEvent<SortRequest>) => {
  const { frame, view, buffer } = e.data;
  if (buffer) {
    decode(buffer);
    cachedFrame = frame;
  } else if (frame !== cachedFrame) {
    return; // main thread will resend with the frame's data
  }
  if (depthKeys.length < count) depthKeys = new Uint32Array(count);

  // Camera-space depth (row 2 of the view matrix), quantised to 16 bits over its range
  const m2 = view[2], m6 = view[6], m10 = view[10], m14 = view[14];
  let minZ = Infinity;
  let maxZ = -Infinity;
  const depths = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const z = m2 * positions[i * 3] + m6 * positions[i * 3 + 1] + m10 * positions[i * 3 + 2] + m14;
    depths[i] = z;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const scale = 65535 / Math.max(maxZ - minZ, 1e-6);
  counts.fill(0);
  for (let i = 0; i < count; i++) {
    const k = ((depths[i] - minZ) * scale) | 0;
    depthKeys[i] = k;
    counts[k]++;
  }
  // Ascending depth = nearest first (front-to-back "under" compositing)
  starts[0] = 0;
  for (let k = 1; k < 65536; k++) starts[k] = starts[k - 1] + counts[k - 1];
  const indices = new Uint32Array(count);
  for (let i = 0; i < count; i++) indices[starts[depthKeys[i]]++] = i;

  (self as unknown as Worker).postMessage({ frame, indices, count }, [indices.buffer]);
};

export {};
