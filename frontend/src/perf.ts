/** Device profile for splat rendering: phones get the lightweight level-of-detail viewer. */
import type { LodParams } from "./video/sortWorker";

const QUALITY_KEY = "splatter.viewerQuality";
const OLD_FAST_KEY = "splatter.fastViewer";

/**
 * Viewer quality:
 *  - fast: splatteR's renderer with level of detail (far splats thinned out), adaptive budget
 *  - high: splatteR's renderer drawing every splat in view (no thinning)
 *  - full: the GaussianSplats3D viewer (desktop only; it overloads standalone headsets)
 */
export type ViewerQuality = "fast" | "high" | "full";

/** Standalone VR headset browser (Meta Quest, Pico, Wolvic). */
export function isHeadset(): boolean {
  if (typeof navigator === "undefined") return false;
  return /OculusBrowser|Quest|Pico|Wolvic/i.test(navigator.userAgent || "");
}

/** Phone or small tablet (the Android app counts; VR headsets don't). */
export function isPhone(): boolean {
  if (typeof window === "undefined") return false;
  if ((window as any).SplatterApp) return true;
  if (isHeadset()) return false;
  const ua = navigator.userAgent || "";
  const coarse = window.matchMedia?.("(pointer: coarse)").matches ?? false;
  return coarse && (/Android|iPhone|iPad|Mobile/i.test(ua) || Math.min(screen.width, screen.height) < 900);
}

/** The qualities offered on this device, in toolbar order. */
export function qualityOptions(): ViewerQuality[] {
  return isHeadset() ? ["fast", "high"] : ["fast", "high", "full"];
}

/** Remembered quality, or this device's default (phones fast, headsets high, desktop full). */
export function preferredQuality(): ViewerQuality {
  const opts = qualityOptions();
  let v: string | null = null;
  try {
    v = localStorage.getItem(QUALITY_KEY);
    if (!v) {
      const old = localStorage.getItem(OLD_FAST_KEY);
      if (old === "1") v = "fast";
      else if (old === "0") v = "full";
    }
  } catch {
    // storage blocked
  }
  if (v && (opts as string[]).includes(v)) return v as ViewerQuality;
  if (v === "full") return "high"; // headset: full isn't offered
  return isPhone() ? "fast" : isHeadset() ? "high" : "full";
}

export function setPreferredQuality(q: ViewerQuality): void {
  try {
    localStorage.setItem(QUALITY_KEY, q);
  } catch {
    // ignore
  }
}

export interface LodProfile {
  /** splats drawn per frame: starting point, and the range the governor may move it in */
  budget: number;
  minBudget: number;
  maxBudget: number;
  /** thin out splats smaller than this on screen (1-sigma radius, canvas pixels) */
  minPx: number;
  maxDpr: number;
  /** average frame time (ms) above which the budget shrinks / below which it grows */
  slowMs: number;
  fastMs: number;
}

/**
 * `xr`: in a VR session (72-90 Hz, where missed frames hurt most). "high" draws every splat
 * in view at full size; the budget only drops (rarely) to keep the headset responsive.
 */
export function lodProfile(kind: "auto" | "xr" = "auto", quality: ViewerQuality = "fast"): LodProfile {
  const high = quality !== "fast";
  if (kind === "xr") {
    return high
      ? { budget: 3_000_000, minBudget: 1_000_000, maxBudget: 6_000_000, minPx: 0, maxDpr: 1, slowMs: 24, fastMs: 14.2 }
      : { budget: 700_000, minBudget: 200_000, maxBudget: 1_600_000, minPx: 0.5, maxDpr: 1, slowMs: 16.5, fastMs: 14.2 };
  }
  if (isPhone()) {
    return high
      ? { budget: 2_000_000, minBudget: 700_000, maxBudget: 4_000_000, minPx: 0, maxDpr: 2, slowMs: 45, fastMs: 19 }
      : { budget: 450_000, minBudget: 120_000, maxBudget: 900_000, minPx: 0.7, maxDpr: 1.5, slowMs: 30, fastMs: 19 };
  }
  if (isHeadset()) {
    // the 2D browser window on a headset
    return high
      ? { budget: 3_000_000, minBudget: 1_000_000, maxBudget: 6_000_000, minPx: 0, maxDpr: 1.5, slowMs: 45, fastMs: 19 }
      : { budget: 700_000, minBudget: 200_000, maxBudget: 1_600_000, minPx: 0.5, maxDpr: 1.25, slowMs: 30, fastMs: 19 };
  }
  return high
    ? { budget: 8_000_000, minBudget: 3_000_000, maxBudget: 12_000_000, minPx: 0, maxDpr: 2, slowMs: 45, fastMs: 19 }
    : { budget: 2_500_000, minBudget: 400_000, maxBudget: 6_000_000, minPx: 0.35, maxDpr: 2, slowMs: 30, fastMs: 19 };
}

/** Build the sort worker's LOD settings for a view of w x h pixels. */
export function lodParams(
  profile: LodProfile,
  budget: number,
  fx: number,
  fy: number,
  w: number,
  h: number,
  margin: number,
  logScaleMin: number,
  logScaleRange: number
): LodParams {
  return {
    fx, fy, halfW: w / 2, halfH: h / 2, budget: Math.round(budget), minPx: profile.minPx, margin,
    logScaleMin, logScaleRange,
  };
}

/**
 * Moves the splat budget to hold a smooth frame rate: fewer splats while frames take
 * too long, more again when there is headroom. Only frames drawn back to back count
 * (the viewer stops drawing when nothing moves).
 */
export class BudgetGovernor {
  budget: number;
  private ema = 0;
  private samples = 0;
  private last = 0;
  private lastChange = 0;

  constructor(private profile: LodProfile) {
    this.budget = profile.budget;
  }

  /** Call once per drawn frame. Returns true when the budget changed (re-sort). */
  frame(now: number): boolean {
    const dt = now - this.last;
    this.last = now;
    if (dt <= 0 || dt > 250) return false; // idle gap, not a slow frame
    this.ema = this.samples ? this.ema * 0.9 + dt * 0.1 : dt;
    this.samples++;
    if (this.samples < 20 || now - this.lastChange < 800) return false;
    const p = this.profile;
    let next = this.budget;
    if (this.ema > p.slowMs) next = Math.max(p.minBudget, this.budget * 0.75);
    else if (this.ema < p.fastMs) next = Math.min(p.maxBudget, this.budget * 1.15);
    if (Math.abs(next - this.budget) < 1000) return false;
    this.budget = next;
    this.lastChange = now;
    this.samples = 0;
    return true;
  }
}
