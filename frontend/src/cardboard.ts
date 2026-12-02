/**
 * Cardboard VR: side-by-side stereo with phone head tracking, for phones without WebXR
 * (Android WebView, Chrome on Android). Head orientation comes from the splatteR app's
 * native sensor bridge, or from DeviceOrientation events (HTTPS pages only).
 */
import type { ViewParams } from "./video/splatRenderer";

type Quat = [number, number, number, number]; // x, y, z, w
type V3 = [number, number, number];

const qmul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const axisAngle = (ax: V3, ang: number): Quat => {
  const s = Math.sin(ang / 2);
  return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(ang / 2)];
};
const rotate = (q: Quat, v: V3): V3 => {
  const [x, y, z, w] = q;
  // v + 2w(q×v) + 2 q×(q×v)
  const cx = y * v[2] - z * v[1], cy = z * v[0] - x * v[2], cz = x * v[1] - y * v[0];
  const ccx = y * cz - z * cy, ccy = z * cx - x * cz, ccz = x * cy - y * cx;
  return [v[0] + 2 * (w * cx + ccx), v[1] + 2 * (w * cy + ccy), v[2] + 2 * (w * cz + ccz)];
};
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: V3): V3 => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

const screenAngle = () => ((screen.orientation?.angle ?? (window as any).orientation ?? 0) * Math.PI) / 180;

function app(): any {
  return (window as any).SplatterApp;
}

/** Head orientation as a three.js-style camera quaternion: world +Y up, camera looks down -Z. */
export class HeadTracker {
  private dev: { a: number; b: number; g: number } | null = null;
  private onOrient = (e: DeviceOrientationEvent) => {
    if (e.alpha == null || e.beta == null || e.gamma == null) return;
    this.dev = { a: e.alpha, b: e.beta, g: e.gamma };
  };
  private native = false;

  /** Must be called from a tap (iOS asks for motion permission). */
  async start(): Promise<void> {
    const a = app();
    if (a?.startPose) {
      a.startPose();
      this.native = true;
      return;
    }
    const DOE = (window as any).DeviceOrientationEvent;
    if (DOE?.requestPermission) {
      try {
        await DOE.requestPermission();
      } catch {
        // denied: drag-to-look fallback
      }
    }
    window.addEventListener("deviceorientation", this.onOrient);
  }

  stop(): void {
    if (this.native) app()?.stopPose?.();
    window.removeEventListener("deviceorientation", this.onOrient);
  }

  get(): Quat | null {
    const orient = screenAngle();
    if (this.native) {
      // Android rotation vector: device -> world (x east, y north, z up), as "w,x,y,z"
      const s: string = app()?.pose?.() ?? "";
      const p = s.split(",").map(Number);
      if (p.length < 4 || p.some((v) => !Number.isFinite(v))) return null;
      const dev: Quat = [p[1], p[2], p[3], p[0]];
      const cam = qmul(dev, axisAngle([0, 0, 1], -orient)); // screen rotation
      return qmul(axisAngle([1, 0, 0], -Math.PI / 2), cam); // z-up world -> y-up world
    }
    if (!this.dev) return null;
    // three.js DeviceOrientationControls
    const { a, b, g } = this.dev;
    const al = (a * Math.PI) / 180, be = (b * Math.PI) / 180, ga = (-g * Math.PI) / 180;
    // Euler YXZ (x = beta, y = alpha, z = -gamma) -> quaternion
    const c1 = Math.cos(be / 2), c2 = Math.cos(al / 2), c3 = Math.cos(ga / 2);
    const s1 = Math.sin(be / 2), s2 = Math.sin(al / 2), s3 = Math.sin(ga / 2);
    let q: Quat = [
      s1 * c2 * c3 + c1 * s2 * s3,
      c1 * s2 * c3 - s1 * c2 * s3,
      c1 * c2 * s3 - s1 * s2 * c3,
      c1 * c2 * c3 + s1 * s2 * s3,
    ];
    q = qmul(q, [-Math.SQRT1_2, 0, 0, Math.SQRT1_2]); // camera looks out of the back of the phone
    return qmul(q, axisAngle([0, 0, 1], -orient));
  }
}

/** Remove the heading so the current direction becomes "straight ahead". */
export function headingOffset(q: Quat): Quat {
  const f = rotate(q, [0, 0, -1]);
  const phi = Math.atan2(-f[0], -f[2]);
  return axisAngle([0, 1, 0], -phi);
}

export function applyOffset(offset: Quat, q: Quat): Quat {
  return qmul(offset, q);
}

/** Drag-to-look fallback when no sensor data arrives. */
export function quatFromYawPitch(yaw: number, pitch: number): Quat {
  return qmul(axisAngle([0, 1, 0], yaw), axisAngle([1, 0, 0], pitch));
}

/** Level start pose in the scene: position, forward, up (scene coordinates). */
export interface ScenePose {
  pos: V3;
  fwd: V3;
  up: V3;
}

/** Start pose from a column-major OpenCV world->camera view matrix, levelled to `up`. */
export function poseFromView(view: Float32Array, up: V3): ScenePose {
  // rows of R: right, down, forward
  const right: V3 = [view[0], view[4], view[8]];
  const down: V3 = [view[1], view[5], view[9]];
  const fwd: V3 = [view[2], view[6], view[10]];
  const t: V3 = [view[12], view[13], view[14]];
  // camera position = -R^T t
  const pos: V3 = [
    -(right[0] * t[0] + down[0] * t[1] + fwd[0] * t[2]),
    -(right[1] * t[0] + down[1] * t[1] + fwd[1] * t[2]),
    -(right[2] * t[0] + down[2] * t[1] + fwd[2] * t[2]),
  ];
  const u = norm(up);
  let f = norm([fwd[0] - u[0] * dot(fwd, u), fwd[1] - u[1] * dot(fwd, u), fwd[2] - u[2] * dot(fwd, u)]);
  if (!Number.isFinite(f[0]) || Math.hypot(...f) < 0.5) f = norm(cross(u, right));
  return { pos, fwd: f, up: u };
}

/**
 * Left/right eye views side by side in a w x h framebuffer, plus the centre view
 * (for depth sorting). `ipd` is in scene units.
 */
export function stereoViews(
  pose: ScenePose,
  head: Quat,
  ipd: number,
  w: number,
  h: number,
  fovY: number
): { views: ViewParams[]; center: Float32Array } {
  // three.js head axes -> scene: +X = right, +Y = up, -Z = forward
  const right0 = norm(cross(pose.fwd, pose.up));
  const toScene = (v: V3): V3 => [
    right0[0] * v[0] + pose.up[0] * v[1] - pose.fwd[0] * v[2],
    right0[1] * v[0] + pose.up[1] * v[1] - pose.fwd[1] * v[2],
    right0[2] * v[0] + pose.up[2] * v[1] - pose.fwd[2] * v[2],
  ];
  const r = toScene(rotate(head, [1, 0, 0]));
  const u = toScene(rotate(head, [0, 1, 0]));
  const f = toScene(rotate(head, [0, 0, -1]));
  const d: V3 = [-u[0], -u[1], -u[2]];
  const viewAt = (p: V3) =>
    new Float32Array([
      r[0], d[0], f[0], 0,
      r[1], d[1], f[1], 0,
      r[2], d[2], f[2], 0,
      -dot(r, p), -dot(d, p), -dot(f, p), 1,
    ]);
  const ew = Math.floor(w / 2);
  const fy = (0.5 * h) / Math.tan(0.5 * fovY);
  const fx = fy;
  const near = 0.02, far = 1000;
  const proj = new Float32Array([
    (2 * fx) / ew, 0, 0, 0,
    0, -(2 * fy) / h, 0, 0,
    0, 0, (far + near) / (far - near), 1,
    0, 0, (-2 * far * near) / (far - near), 0,
  ]);
  const eye = (s: number): V3 => [pose.pos[0] + r[0] * s, pose.pos[1] + r[1] * s, pose.pos[2] + r[2] * s];
  return {
    views: [
      { viewport: [0, 0, ew, h], view: viewAt(eye(-ipd / 2)), proj, fx, fy },
      { viewport: [ew, 0, ew, h], view: viewAt(eye(ipd / 2)), proj, fx, fy },
    ],
    center: viewAt(pose.pos),
  };
}

/** Fullscreen + landscape (browser), or the app's native landscape/immersive mode. */
export async function enterCardboardScreen(el: HTMLElement): Promise<void> {
  const a = app();
  if (a?.setCardboard) {
    a.setCardboard(true);
    return;
  }
  try {
    await el.requestFullscreen?.();
  } catch {
    // ignore
  }
  try {
    await (screen.orientation as any)?.lock?.("landscape");
  } catch {
    // not supported: the user rotates the phone
  }
}

export async function exitCardboardScreen(): Promise<void> {
  const a = app();
  if (a?.setCardboard) {
    a.setCardboard(false);
    return;
  }
  try {
    (screen.orientation as any)?.unlock?.();
  } catch {
    // ignore
  }
  if (document.fullscreenElement) await document.exitFullscreen().catch(() => {});
}

/** Whether head tracking can work here (otherwise Cardboard falls back to drag-to-look). */
export const headTrackingAvailable = () =>
  Boolean(app()?.startPose) || (window.isSecureContext && "DeviceOrientationEvent" in window);
