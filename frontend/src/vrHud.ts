/**
 * Floating control panel inside WebXR: a textured quad drawn after the splats, in the
 * headset's reference space. Its contents are drawn with Canvas 2D and uploaded as a
 * texture whenever they change. It is placed in front of the viewer when shown and
 * stays put in the world (head-locked panels are uncomfortable).
 */

const VERT = `#version 300 es
in vec2 a_pos;
uniform mat4 u_proj;
uniform mat4 u_view;
uniform mat4 u_model;
out vec2 v_uv;
void main() {
  v_uv = vec2(a_pos.x + 0.5, 0.5 - a_pos.y);
  gl_Position = u_proj * u_view * u_model * vec4(a_pos, 0.0, 1.0);
}
`;
const FRAG = `#version 300 es
precision mediump float;
uniform sampler2D u_tex;
uniform float u_alpha;
in vec2 v_uv;
out vec4 fragColor;
void main() { fragColor = texture(u_tex, v_uv) * u_alpha; }
`;

const TEX_W = 1024;
const TEX_H = 300;
const PANEL_W = 0.95; // metres
const PANEL_H = (PANEL_W * TEX_H) / TEX_W;
const DIST = 1.1;
const DROP = 0.38;

export interface HudContent {
  mode: "video" | "photo";
  playing: boolean;
  frame: number;
  frames: number;
  fps: number;
  /** extra line, e.g. "Scrubbing" */
  status?: string;
  /** the video has sound: is it on? */
  sound?: "on" | "off";
}

function compile(gl: WebGL2RenderingContext, type: number, src: string) {
  const sh = gl.createShader(type)!;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) || "HUD shader");
  return sh;
}

export class VrHud {
  private program: WebGLProgram;
  private vao: WebGLVertexArrayObject;
  private buf: WebGLBuffer;
  private tex: WebGLTexture;
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private u: Record<string, WebGLUniformLocation | null> = {};
  private model = new Float32Array(16);
  private key = "";
  private alpha = 0;
  private visibleUntil = 0;
  private placed = false;
  /** stay visible (paused, or the user pinned it with the grip button) */
  pinned = false;

  constructor(private gl: WebGL2RenderingContext) {
    const p = gl.createProgram()!;
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, VERT));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || "HUD program");
    this.program = p;
    for (const n of ["u_proj", "u_view", "u_model", "u_tex", "u_alpha"]) this.u[n] = gl.getUniformLocation(p, n);
    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    this.buf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(p, "a_pos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    this.tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.canvas = document.createElement("canvas");
    this.canvas.width = TEX_W;
    this.canvas.height = TEX_H;
    this.ctx = this.canvas.getContext("2d")!;
  }

  /** Show for `ms` (re-placed in front of the viewer if it was hidden). */
  show(now: number, ms = 3000): void {
    if (this.alpha < 0.05) this.placed = false;
    this.visibleUntil = Math.max(this.visibleUntil, now + ms);
  }

  hide(): void {
    this.visibleUntil = 0;
    this.pinned = false;
  }

  get visible(): boolean {
    return this.alpha > 0.05;
  }

  /** Place the panel in front of the head (viewer pose matrix, column-major, reference space). */
  private place(head: Float32Array): void {
    const px = head[12], py = head[13], pz = head[14];
    // horizontal forward (-Z of the head)
    let fx = -head[8], fz = -head[10];
    const l = Math.hypot(fx, fz) || 1;
    fx /= l;
    fz /= l;
    const cx = px + fx * DIST, cy = py - DROP, cz = pz + fz * DIST;
    // tilt so it faces the eyes (top edge leans away, the face looks up at the viewer)
    const tilt = Math.atan2(DROP, DIST);
    const ct = Math.cos(tilt), st = Math.sin(tilt);
    const rx = -fz, rz = fx;
    const ux = fx * st, uy = ct, uz = fz * st;
    const nx = -fx * ct, ny = st, nz = -fz * ct;
    const m = this.model;
    m.set([
      rx * PANEL_W, 0, rz * PANEL_W, 0,
      ux * PANEL_H, uy * PANEL_H, uz * PANEL_H, 0,
      nx, ny, nz, 0,
      cx, cy, cz, 1,
    ]);
    this.placed = true;
  }

  private redraw(c: HudContent): void {
    const key = `${c.mode}|${c.playing}|${c.frame}|${c.frames}|${c.status ?? ""}|${c.sound ?? ""}`;
    if (key === this.key) return;
    this.key = key;
    const g = this.ctx;
    g.clearRect(0, 0, TEX_W, TEX_H);
    const r = 36;
    g.fillStyle = "rgba(14,16,22,0.86)";
    g.beginPath();
    g.roundRect(4, 4, TEX_W - 8, TEX_H - 8, r);
    g.fill();
    g.strokeStyle = "rgba(255,255,255,0.18)";
    g.lineWidth = 3;
    g.stroke();
    g.fillStyle = "#fff";
    g.textBaseline = "middle";
    if (c.mode === "video") {
      // play / pause symbol
      const x = 56, y = 78;
      if (c.playing) {
        g.fillRect(x, y - 30, 18, 60);
        g.fillRect(x + 30, y - 30, 18, 60);
      } else {
        g.beginPath();
        g.moveTo(x, y - 32);
        g.lineTo(x + 52, y);
        g.lineTo(x, y + 32);
        g.closePath();
        g.fill();
      }
      // progress bar
      const bx = 140, bw = 620, by = 70, bh = 18;
      g.fillStyle = "rgba(255,255,255,0.25)";
      g.fillRect(bx, by, bw, bh);
      const f = c.frames > 1 ? c.frame / (c.frames - 1) : 0;
      g.fillStyle = "#7c9cff";
      g.fillRect(bx, by, bw * f, bh);
      g.beginPath();
      g.arc(bx + bw * f, by + bh / 2, 20, 0, Math.PI * 2);
      g.fillStyle = "#fff";
      g.fill();
      g.font = "600 40px system-ui, sans-serif";
      g.fillText(`${(c.frame / c.fps).toFixed(1)}s / ${(c.frames / c.fps).toFixed(1)}s`, 790, 80);
      g.font = "32px system-ui, sans-serif";
      g.fillStyle = "rgba(255,255,255,0.85)";
      g.fillText("Trigger or A/X: play / pause    Stick ← →: scrub", 50, 170);
      g.fillText(
        c.sound ? "Stick ↑ ↓: move    Stick click: sound    Grip: keep panel    B/Y: exit" : "Stick ↑ ↓: move    Grip: keep this panel    B/Y: exit VR",
        50,
        230
      );
      if (c.sound) {
        g.font = "600 30px system-ui, sans-serif";
        g.fillStyle = c.sound === "on" ? "#7c9cff" : "rgba(255,255,255,0.6)";
        g.fillText(c.sound === "on" ? "Sound on" : "Sound off", 790, 125);
      }
    } else {
      g.font = "600 44px system-ui, sans-serif";
      g.fillText("Splat in VR", 50, 72);
      g.font = "32px system-ui, sans-serif";
      g.fillStyle = "rgba(255,255,255,0.85)";
      g.fillText("Stick ↑ ↓: move    Stick ← →: turn    A/X: back to start", 50, 160);
      g.fillText("Grip: keep this panel    Trigger: hide    B/Y: exit VR", 50, 220);
    }
    if (c.status) {
      g.font = "600 32px system-ui, sans-serif";
      g.fillStyle = "#ffd479";
      g.fillText(c.status, c.mode === "video" ? 790 : 560, c.mode === "video" ? 30 + 6 : 72);
    }
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.canvas);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  }

  /**
   * Draw into the XR framebuffer after the splats. `views` are XRViews, `viewport(v)`
   * their viewports, `head` the viewer pose matrix.
   */
  draw(
    now: number,
    dt: number,
    framebuffer: WebGLFramebuffer | null,
    views: any[],
    viewport: (v: any) => { x: number; y: number; width: number; height: number },
    head: Float32Array,
    content: HudContent
  ): void {
    const want = this.pinned || now < this.visibleUntil;
    this.alpha = Math.max(0, Math.min(1, this.alpha + (want ? 1 : -1) * dt * 6));
    if (this.alpha <= 0) return;
    if (!this.placed) this.place(head);
    this.redraw(content);
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.useProgram(this.program);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); // premultiplied "over"
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.uniform1i(this.u.u_tex, 0);
    gl.uniform1f(this.u.u_alpha, this.alpha);
    gl.uniformMatrix4fv(this.u.u_model, false, this.model);
    gl.bindVertexArray(this.vao);
    for (const v of views) {
      const vp = viewport(v);
      gl.viewport(vp.x, vp.y, vp.width, vp.height);
      gl.uniformMatrix4fv(this.u.u_proj, false, v.projectionMatrix);
      gl.uniformMatrix4fv(this.u.u_view, false, v.transform.inverse.matrix);
      gl.drawArrays(gl.TRIANGLE_FAN, 0, 4);
    }
    gl.bindVertexArray(null);
  }

  dispose(): void {
    const gl = this.gl;
    gl.deleteTexture(this.tex);
    gl.deleteBuffer(this.buf);
    gl.deleteVertexArray(this.vao);
    gl.deleteProgram(this.program);
  }
}
