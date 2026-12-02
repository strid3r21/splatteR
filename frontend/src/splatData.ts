/** Browser-side .ply splat reading for the splat editor. */

const TYPE_SIZES: Record<string, number> = {
  char: 1, int8: 1, uchar: 1, uint8: 1,
  short: 2, int16: 2, ushort: 2, uint16: 2,
  int: 4, int32: 4, uint: 4, uint32: 4,
  float: 4, float32: 4, double: 8, float64: 8,
};

type Reader = (dv: DataView, off: number) => number;
const READERS: Record<string, Reader> = {
  char: (d, o) => d.getInt8(o), int8: (d, o) => d.getInt8(o),
  uchar: (d, o) => d.getUint8(o), uint8: (d, o) => d.getUint8(o),
  short: (d, o) => d.getInt16(o, true), int16: (d, o) => d.getInt16(o, true),
  ushort: (d, o) => d.getUint16(o, true), uint16: (d, o) => d.getUint16(o, true),
  int: (d, o) => d.getInt32(o, true), int32: (d, o) => d.getInt32(o, true),
  uint: (d, o) => d.getUint32(o, true), uint32: (d, o) => d.getUint32(o, true),
  float: (d, o) => d.getFloat32(o, true), float32: (d, o) => d.getFloat32(o, true),
  double: (d, o) => d.getFloat64(o, true), float64: (d, o) => d.getFloat64(o, true),
};

export interface SplatData {
  count: number;
  /** positions in the file's own coordinates */
  xyz: Float32Array;
  /** 0-1 */
  opacity: Float32Array;
  /** the original file, for rebuilding a trimmed copy */
  buffer: ArrayBuffer;
  vertexOffset: number;
  stride: number;
  /** vertex element header lines (element + properties) */
  vertexHeader: string[];
}

export function parseSplatPly(buffer: ArrayBuffer): SplatData {
  const head = new TextDecoder().decode(new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 65536)));
  const end = head.indexOf("end_header\n");
  if (!head.startsWith("ply") || end < 0) throw new Error("Not a .ply file");
  const lines = head.slice(0, end).split("\n").map((l) => l.trim());
  if (!lines.some((l) => l === "format binary_little_endian 1.0")) {
    throw new Error("Only binary little-endian .ply splats can be edited");
  }
  type Elem = { name: string; count: number; props: { name: string; type: string; list: boolean }[]; lines: string[] };
  const elems: Elem[] = [];
  for (const l of lines) {
    const p = l.split(/\s+/);
    if (p[0] === "element") elems.push({ name: p[1], count: Number(p[2]), props: [], lines: [l] });
    else if (p[0] === "property" && elems.length) {
      const e = elems[elems.length - 1];
      e.lines.push(l);
      if (p[1] === "list") e.props.push({ name: p[4], type: p[3], list: true });
      else e.props.push({ name: p[2], type: p[1], list: false });
    }
  }
  let offset = end + "end_header\n".length;
  const sizeOf = (e: Elem) => {
    if (e.props.some((p) => p.list)) throw new Error(`.ply element '${e.name}' uses lists before the splats`);
    return e.props.reduce((s, p) => s + (TYPE_SIZES[p.type] ?? NaN), 0);
  };
  for (const e of elems) {
    if (e.name === "vertex") break;
    offset += sizeOf(e) * e.count;
  }
  const v = elems.find((e) => e.name === "vertex");
  if (!v) throw new Error("No splats in this .ply");
  const stride = sizeOf(v);
  if (!Number.isFinite(stride)) throw new Error("Unknown .ply property type");
  const at: Record<string, { off: number; read: Reader }> = {};
  let o = 0;
  for (const p of v.props) {
    at[p.name] = { off: o, read: READERS[p.type] };
    o += TYPE_SIZES[p.type];
  }
  for (const k of ["x", "y", "z", "opacity"]) if (!at[k]) throw new Error(`This .ply has no '${k}' (not a Gaussian splat)`);
  const n = v.count;
  if (offset + n * stride > buffer.byteLength) throw new Error("The .ply file is truncated");
  const dv = new DataView(buffer);
  const xyz = new Float32Array(n * 3);
  const opacity = new Float32Array(n);
  const X = at.x, Y = at.y, Z = at.z, A = at.opacity;
  for (let i = 0, b = offset; i < n; i++, b += stride) {
    xyz[3 * i] = X.read(dv, b + X.off);
    xyz[3 * i + 1] = Y.read(dv, b + Y.off);
    xyz[3 * i + 2] = Z.read(dv, b + Z.off);
    opacity[i] = 1 / (1 + Math.exp(-A.read(dv, b + A.off)));
  }
  return { count: n, xyz, opacity, buffer, vertexOffset: offset, stride, vertexHeader: v.lines };
}

/** A .ply holding only the splats still alive (used when live editing is unavailable). */
export function trimmedPlyBlob(d: SplatData, alive: Uint8Array): Blob {
  let kept = 0;
  for (let i = 0; i < d.count; i++) kept += alive[i];
  const header =
    ["ply", "format binary_little_endian 1.0", `element vertex ${kept}`, ...d.vertexHeader.slice(1), "end_header"].join("\n") + "\n";
  const out = new Uint8Array(kept * d.stride);
  const src = new Uint8Array(d.buffer);
  let w = 0;
  // copy runs of alive rows in one go
  let i = 0;
  while (i < d.count) {
    if (!alive[i]) { i++; continue; }
    let j = i;
    while (j < d.count && alive[j]) j++;
    const from = d.vertexOffset + i * d.stride;
    const len = (j - i) * d.stride;
    out.set(src.subarray(from, from + len), w);
    w += len;
    i = j;
  }
  return new Blob([header, out], { type: "application/octet-stream" });
}

/** Erased rows as a packed little-endian bitmask in base64, or null if none. */
export function packRemoved(alive: Uint8Array): string | null {
  const bytes = new Uint8Array((alive.length + 7) >> 3);
  let any = false;
  for (let i = 0; i < alive.length; i++) {
    if (!alive[i]) {
      bytes[i >> 3] |= 1 << (i & 7);
      any = true;
    }
  }
  if (!any) return null;
  let s = "";
  const CH = 0x8000;
  for (let i = 0; i < bytes.length; i += CH) s += String.fromCharCode(...bytes.subarray(i, i + CH));
  return btoa(s);
}
