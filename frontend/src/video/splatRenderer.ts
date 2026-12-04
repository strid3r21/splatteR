// Minimal WebGL2 renderer for SV16 Gaussian-splat frames (see sharp_video_worker.py).
// Each splat is one RGBA32UI texel decoded in the vertex shader; splats are drawn as
// instanced quads in front-to-back order with "under" blending.

const TEX_WIDTH = 2048;

const VERT = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;

uniform usampler2D u_data;
uniform mat4 u_proj;
uniform mat4 u_view;
uniform vec2 u_focal;
uniform vec2 u_viewport;
uniform vec3 u_bmin;
uniform vec3 u_bext;
uniform float u_lsmin;
uniform float u_lsrange;

in vec2 a_corner;
in uint a_index;
in float a_size; // level-of-detail enlargement (1 = as stored)

out vec4 v_color;
out vec2 v_pos;

float i8(uint b) { int v = int(b); return float(v > 127 ? v - 256 : v) / 127.0; }

void main() {
  ivec2 tc = ivec2(int(a_index & 2047u), int(a_index >> 11u));
  uvec4 t = texelFetch(u_data, tc, 0);
  vec3 p = u_bmin + u_bext * vec3(float(t.x & 0xFFFFu), float(t.x >> 16u), float(t.y & 0xFFFFu)) / 65535.0;
  vec4 cam = u_view * vec4(p, 1.0);
  vec4 clip = u_proj * cam;
  float clipb = 1.2 * clip.w;
  if (cam.z < 0.02 || clip.x < -clipb || clip.x > clipb || clip.y < -clipb || clip.y > clipb) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec3 s = exp(vec3(float((t.y >> 16u) & 0xFFu), float(t.y >> 24u), float(t.z & 0xFFu)) / 255.0 * u_lsrange + u_lsmin) * a_size;
  vec3 qv = vec3(i8((t.z >> 8u) & 0xFFu), i8((t.z >> 16u) & 0xFFu), i8(t.z >> 24u));
  vec4 q = normalize(vec4(sqrt(max(0.0, 1.0 - dot(qv, qv))), qv));
  float w = q.x, x = q.y, y = q.z, z = q.w;
  mat3 R = mat3(
    1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y),
    2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x),
    2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y));
  mat3 M = R * mat3(s.x, 0.0, 0.0, 0.0, s.y, 0.0, 0.0, 0.0, s.z);
  mat3 cov3d = M * transpose(M);

  // EWA projection into pixel space with +y up (matches the y-flipped projection matrix)
  float iz = 1.0 / cam.z;
  mat3 J = mat3(
    u_focal.x * iz, 0.0, 0.0,
    0.0, -u_focal.y * iz, 0.0,
    -u_focal.x * cam.x * iz * iz, u_focal.y * cam.y * iz * iz, 0.0);
  mat3 T = J * mat3(u_view);
  mat3 cov2d = T * cov3d * transpose(T);
  float a = cov2d[0][0] + 0.3;
  float d = cov2d[1][1] + 0.3;
  float b = cov2d[0][1];
  float mid = 0.5 * (a + d);
  float rad = length(vec2(0.5 * (a - d), b));
  float l1 = mid + rad;
  float l2 = mid - rad;
  if (l2 <= 0.0) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }
  vec2 e1 = vec2(b, l1 - a);
  e1 = dot(e1, e1) < 1e-12 ? (a >= d ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(e1);
  vec2 e2 = vec2(-e1.y, e1.x);

  v_color = vec4(float(t.w & 0xFFu), float((t.w >> 8u) & 0xFFu), float((t.w >> 16u) & 0xFFu), float(t.w >> 24u)) / 255.0;
  // Only cover the part that is visible: alpha * exp(-r^2/2) drops below 1/255 at
  // r^2 = 2 ln(255 alpha). Faint splats get much smaller quads (less overdraw).
  float lim = min(3.0, sqrt(max(0.0, 2.0 * log(255.0 * v_color.a))));
  if (lim < 0.05) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }
  v_pos = a_corner * (lim / 3.0);
  vec2 offsetPx = v_pos.x * min(sqrt(l1), 1024.0) * e1 + v_pos.y * min(sqrt(l2), 1024.0) * e2;
  gl_Position = vec4(clip.xy / clip.w + offsetPx * 2.0 / u_viewport, 0.0, 1.0);
}
`;

const FRAG = `#version 300 es
precision highp float;
in vec4 v_color;
in vec2 v_pos;
out vec4 fragColor;
void main() {
  float r2 = dot(v_pos, v_pos);
  if (r2 > 9.0) discard;  // 3 sigma
  float alpha = min(0.99, exp(-0.5 * r2) * v_color.a);
  if (alpha < 1.0 / 255.0) discard;
  fragColor = vec4(v_color.rgb * alpha, alpha);  // premultiplied, composited "under"
}
`;

// Fills whatever the splats left uncovered with the page background, so every pixel ends
// up opaque. Semi-transparent canvas pixels (rounding at faint splat edges can make
// colour exceed alpha) flash white when the Quest composites the browser window.
const BG_VERT = `#version 300 es
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}
`;
const BG_FRAG = `#version 300 es
precision mediump float;
out vec4 fragColor;
void main() { fragColor = vec4(9.0, 11.0, 16.0, 255.0) / 255.0; }
`;

/** One eye / view to draw: matrices are for the shader's OpenCV camera convention. */
export interface ViewParams {
  viewport: [number, number, number, number]; // x, y, w, h in framebuffer pixels
  view: Float32Array; // column-major world -> OpenCV camera (+x right, +y down, +z forward)
  proj: Float32Array; // column-major OpenCV camera -> clip (+y up)
  fx: number;
  fy: number;
}

export interface FrameHeader {
  count: number;
  bmin: [number, number, number];
  bext: [number, number, number];
}

export function parseHeader(buffer: ArrayBuffer): FrameHeader {
  const dv = new DataView(buffer);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== "SV16") throw new Error("Not an SV16 frame");
  const f = (o: number) => dv.getFloat32(o, true);
  const bmin: [number, number, number] = [f(8), f(12), f(16)];
  return {
    count: dv.getUint32(4, true),
    bmin,
    bext: [f(20) - bmin[0], f(24) - bmin[1], f(28) - bmin[2]],
  };
}

function compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type)!;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error(`Shader compile failed: ${gl.getShaderInfoLog(sh)}`);
  }
  return sh;
}

export class SplatRenderer {
  private gl: WebGL2RenderingContext;
  private program: WebGLProgram;
  private tex: WebGLTexture;
  private indexBuf: WebGLBuffer;
  private sizeBuf: WebGLBuffer;
  private aSize: number;
  private capacity: number;
  /** cap on canvas pixels per CSS pixel (lower = faster on high-DPI phones) */
  maxDpr = 2;
  private vao: WebGLVertexArrayObject;
  private staging: Uint32Array;
  private rows: number;
  private uniforms: Record<string, WebGLUniformLocation | null> = {};
  private drawCount = 0;
  private bgProgram: WebGLProgram;
  private bgVao: WebGLVertexArrayObject;
  private header: FrameHeader | null = null;

  constructor(
    private canvas: HTMLCanvasElement,
    maxSplats: number,
    private logScaleMin: number,
    private logScaleRange: number
  ) {
    const gl = canvas.getContext("webgl2", { antialias: false, premultipliedAlpha: true, alpha: true });
    if (!gl) throw new Error("WebGL2 is not available in this browser.");
    this.gl = gl;

    const program = gl.createProgram()!;
    gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERT));
    gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(`Program link failed: ${gl.getProgramInfoLog(program)}`);
    }
    this.program = program;
    const bg = gl.createProgram()!;
    gl.attachShader(bg, compile(gl, gl.VERTEX_SHADER, BG_VERT));
    gl.attachShader(bg, compile(gl, gl.FRAGMENT_SHADER, BG_FRAG));
    gl.linkProgram(bg);
    if (!gl.getProgramParameter(bg, gl.LINK_STATUS)) throw new Error(`Program link failed: ${gl.getProgramInfoLog(bg)}`);
    this.bgProgram = bg;
    this.bgVao = gl.createVertexArray()!;
    for (const n of ["u_data", "u_proj", "u_view", "u_focal", "u_viewport", "u_bmin", "u_bext", "u_lsmin", "u_lsrange"]) {
      this.uniforms[n] = gl.getUniformLocation(program, n);
    }

    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    const corner = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, corner);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-3, -3, 3, -3, 3, 3, -3, 3]), gl.STATIC_DRAW);
    const aCorner = gl.getAttribLocation(program, "a_corner");
    gl.enableVertexAttribArray(aCorner);
    gl.vertexAttribPointer(aCorner, 2, gl.FLOAT, false, 0, 0);

    this.indexBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuf);
    gl.bufferData(gl.ARRAY_BUFFER, maxSplats * 4, gl.DYNAMIC_DRAW);
    const aIndex = gl.getAttribLocation(program, "a_index");
    gl.enableVertexAttribArray(aIndex);
    gl.vertexAttribIPointer(aIndex, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(aIndex, 1);

    this.sizeBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sizeBuf);
    gl.bufferData(gl.ARRAY_BUFFER, maxSplats * 4, gl.DYNAMIC_DRAW);
    this.aSize = gl.getAttribLocation(program, "a_size");
    gl.vertexAttribPointer(this.aSize, 1, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(this.aSize, 1);
    gl.disableVertexAttribArray(this.aSize);
    gl.vertexAttrib1f(this.aSize, 1);
    gl.bindVertexArray(null);
    this.capacity = maxSplats;

    this.rows = Math.max(1, Math.ceil(maxSplats / TEX_WIDTH));
    this.staging = new Uint32Array(this.rows * TEX_WIDTH * 4);
    this.tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32UI, TEX_WIDTH, this.rows);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  }

  /** Upload a frame's splats together with the splats to draw, depth-sorted
   *  (all of them, or a level-of-detail subset with per-splat enlargement). */
  setFrame(buffer: ArrayBuffer, indices: Uint32Array, sizes?: Float32Array | null): void {
    const gl = this.gl;
    const header = parseHeader(buffer);
    const n = Math.min(header.count, this.rows * TEX_WIDTH);
    const rows = Math.ceil(n / TEX_WIDTH);
    this.staging.set(new Uint32Array(buffer, 32, n * 4));
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEX_WIDTH, rows, gl.RGBA_INTEGER, gl.UNSIGNED_INT, this.staging, 0);
    this.header = header;
    this.setOrder(indices, sizes);
  }

  /** New draw list for the frame already on the GPU (camera moved). */
  setOrder(indices: Uint32Array, sizes?: Float32Array | null): void {
    const gl = this.gl;
    const total = this.header ? Math.min(this.header.count, this.capacity) : 0;
    const n = Math.min(total, indices.length);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, indices.subarray(0, n));
    gl.bindVertexArray(this.vao);
    if (sizes) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.sizeBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, sizes.subarray(0, n));
      gl.enableVertexAttribArray(this.aSize);
    } else {
      gl.disableVertexAttribArray(this.aSize);
      gl.vertexAttrib1f(this.aSize, 1);
    }
    gl.bindVertexArray(null);
    this.drawCount = n;
  }

  /** Splats drawn per view right now. */
  get drawn(): number {
    return this.drawCount;
  }

  get context(): WebGL2RenderingContext {
    return this.gl;
  }

  /** Match the canvas resolution to its on-screen size; returns [width, height]. */
  fitCanvas(): [number, number] {
    const dpr = Math.min(window.devicePixelRatio || 1, this.maxDpr);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    return [w, h];
  }

  /** Desktop: draw one view filling the canvas. */
  render(view: Float32Array, fovY: number): void {
    const [w, h] = this.fitCanvas();
    const fy = (0.5 * h) / Math.tan(0.5 * fovY);
    const fx = fy;
    const near = 0.02;
    const far = 1000;
    // OpenCV camera (+x right, +y down, +z forward) -> clip space with +y up
    const proj = new Float32Array([
      (2 * fx) / w, 0, 0, 0,
      0, -(2 * fy) / h, 0, 0,
      0, 0, (far + near) / (far - near), 1,
      0, 0, (-2 * far * near) / (far - near), 0,
    ]);
    this.renderViews(null, [{ viewport: [0, 0, w, h], view, proj, fx, fy }]);
  }

  /** Draw several views (e.g. both eyes of a WebXR frame) into one framebuffer. */
  renderViews(framebuffer: WebGLFramebuffer | null, views: ViewParams[]): void {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    // Front-to-back "under" blending needs destination alpha to start at 0
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const drawing = Boolean(this.header && this.drawCount > 0);
    for (const v of views) {
      gl.viewport(v.viewport[0], v.viewport[1], v.viewport[2], v.viewport[3]);
      if (drawing) this.drawView(v);
      this.drawBackground();
    }
  }

  /** Composite the background "under" the splats: the result is fully opaque. */
  private drawBackground(): void {
    const gl = this.gl;
    gl.useProgram(this.bgProgram);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE_MINUS_DST_ALPHA, gl.ONE, gl.ONE_MINUS_DST_ALPHA, gl.ONE);
    gl.bindVertexArray(this.bgVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }

  private drawView(v: ViewParams): void {
    const gl = this.gl;
    if (!this.header) return;
    gl.useProgram(this.program);
    gl.uniformMatrix4fv(this.uniforms.u_proj, false, v.proj);
    gl.uniformMatrix4fv(this.uniforms.u_view, false, v.view);
    gl.uniform2f(this.uniforms.u_focal, v.fx, v.fy);
    gl.uniform2f(this.uniforms.u_viewport, v.viewport[2], v.viewport[3]);
    gl.uniform3fv(this.uniforms.u_bmin, this.header.bmin);
    gl.uniform3fv(this.uniforms.u_bext, this.header.bext);
    gl.uniform1f(this.uniforms.u_lsmin, this.logScaleMin);
    gl.uniform1f(this.uniforms.u_lsrange, this.logScaleRange);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.uniform1i(this.uniforms.u_data, 0);

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE_MINUS_DST_ALPHA, gl.ONE, gl.ONE_MINUS_DST_ALPHA, gl.ONE);
    gl.bindVertexArray(this.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_FAN, 0, 4, this.drawCount);
    gl.bindVertexArray(null);
  }

  dispose(): void {
    const gl = this.gl;
    gl.deleteTexture(this.tex);
    gl.deleteBuffer(this.indexBuf);
    gl.deleteBuffer(this.sizeBuf);
    gl.deleteVertexArray(this.vao);
    gl.deleteProgram(this.program);
    gl.deleteProgram(this.bgProgram);
    gl.deleteVertexArray(this.bgVao);
  }
}
