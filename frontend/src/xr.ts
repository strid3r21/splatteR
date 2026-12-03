// Shared WebXR helpers (Meta Quest Browser and other WebXR VR browsers).
import { useEffect, useState } from "react";
import { trackXrSession } from "./appLock";

export type Vec3 = [number, number, number];

export interface VrSupport {
  supported: boolean;
  /** Why VR is unavailable, when it isn't (shown as a tooltip). */
  reason: string | null;
}

/** Detects immersive-vr support. WebXR only works on secure origins (HTTPS or localhost). */
export function useVrSupport(): VrSupport {
  const [state, setState] = useState<VrSupport>({ supported: false, reason: null });
  useEffect(() => {
    let alive = true;
    const xr = (navigator as any).xr;
    if (!xr) {
      setState({ supported: false, reason: "This browser has no WebXR (use the Quest Browser)." });
      return;
    }
    if (!window.isSecureContext) {
      setState({
        supported: false,
        reason: "VR needs HTTPS: open splatteR through an HTTPS reverse proxy or Tailscale.",
      });
      return;
    }
    xr.isSessionSupported("immersive-vr")
      .then((ok: boolean) => {
        if (alive) setState({ supported: ok, reason: ok ? null : "No VR headset available." });
      })
      .catch(() => alive && setState({ supported: false, reason: "WebXR VR is blocked here." }));
    return () => {
      alive = false;
    };
  }, []);
  return state;
}

/** Must be called directly from a click/tap handler (browsers require a user gesture). */
export async function requestVrSession(): Promise<any> {
  const xr = (navigator as any).xr;
  const session = await xr.requestSession("immersive-vr", { optionalFeatures: ["local-floor"] });
  trackXrSession(session);
  return session;
}

const normalize = (v: Vec3): Vec3 => {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
};
const crossV = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const dotV = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Row-major 3x3 rotation -> quaternion [x, y, z, w]. */
function quatFromRows(m: [Vec3, Vec3, Vec3]): [number, number, number, number] {
  const [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = m;
  const tr = m00 + m11 + m22;
  if (tr > 0) {
    const s = 0.5 / Math.sqrt(tr + 1);
    return [(m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s, 0.25 / s];
  }
  if (m00 > m11 && m00 > m22) {
    const s = 2 * Math.sqrt(1 + m00 - m11 - m22);
    return [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s];
  }
  if (m11 > m22) {
    const s = 2 * Math.sqrt(1 + m11 - m00 - m22);
    return [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s];
  }
  const s = 2 * Math.sqrt(1 + m22 - m00 - m11);
  return [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s];
}

export interface VrPlacement {
  /** Row-major rotation taking scene coordinates into the headset's (y-up, -z forward) space. */
  rows: [Vec3, Vec3, Vec3];
  quaternion: [number, number, number, number];
  position: Vec3;
}

/**
 * Places a scene so the viewer's head starts at the scene's camera position, looking
 * along its view direction, with the scene's "up" pointing up in the headset.
 * WebXR "local" space has its origin at the head, +Y up and -Z forward.
 */
export function vrPlacement(cameraPos: Vec3, lookAt: Vec3, up: Vec3): VrPlacement {
  const u = normalize(up);
  let f = normalize([lookAt[0] - cameraPos[0], lookAt[1] - cameraPos[1], lookAt[2] - cameraPos[2]]);
  const fu = dotV(f, u);
  f = normalize([f[0] - u[0] * fu, f[1] - u[1] * fu, f[2] - u[2] * fu]); // level the gaze
  const r = crossV(f, u);
  const rows: [Vec3, Vec3, Vec3] = [r, u, [-f[0], -f[1], -f[2]]];
  const rp: Vec3 = [dotV(rows[0], cameraPos), dotV(rows[1], cameraPos), dotV(rows[2], cameraPos)];
  return { rows, quaternion: quatFromRows(rows), position: [-rp[0], -rp[1], -rp[2]] };
}

/** Column-major 4x4 multiply: a * b. */
export function mul4(a: Float32Array | number[], b: Float32Array | number[]): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = sum;
    }
  }
  return out;
}

/** Placement as a column-major 4x4 (scene coordinates -> headset reference space). */
export function placementMatrix(p: VrPlacement): Float32Array {
  const [r0, r1, r2] = p.rows;
  return new Float32Array([
    r0[0], r1[0], r2[0], 0,
    r0[1], r1[1], r2[1], 0,
    r0[2], r1[2], r2[2], 0,
    p.position[0], p.position[1], p.position[2], 1,
  ]);
}

// OpenGL eye (y up, -z forward) <-> OpenCV camera (y down, +z forward)
const FLIP_YZ = [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1];

/**
 * Convert one XRView into the splat renderer's OpenCV-convention matrices.
 * view_cv = F * V_xr * placement, proj_cv = P_xr * F (F flips y and z), so
 * proj_cv * view_cv == P_xr * V_xr * placement exactly.
 */
export function xrViewParams(
  xrView: any,
  viewport: { x: number; y: number; width: number; height: number },
  placement: Float32Array
) {
  const viewGl: Float32Array = xrView.transform.inverse.matrix;
  const projGl: Float32Array = xrView.projectionMatrix;
  return {
    viewport: [viewport.x, viewport.y, viewport.width, viewport.height] as [number, number, number, number],
    view: mul4(FLIP_YZ, mul4(viewGl, placement)),
    proj: mul4(projGl, FLIP_YZ),
    fx: (projGl[0] * viewport.width) / 2,
    fy: (projGl[5] * viewport.height) / 2,
  };
}
