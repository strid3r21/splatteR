/** Device profile for splat rendering: phones get the lightweight level-of-detail viewer. */
import type { LodParams } from "./video/sortWorker";

const FAST_KEY = "splatter.fastViewer";

/** Phone or small tablet (the Android app counts; VR headsets don't). */
export function isPhone(): boolean {
  if (typeof window === "undefined") return false;
  if ((window as any).SplatterApp) return true;
  const ua = navigator.userAgent || "";
  if (/OculusBrowser|Quest|Pico|Wolvic/i.test(ua)) return false;
  const coarse = window.matchMedia?.("(pointer: coarse)").matches ?? false;
  return coarse && (/Android|iPhone|iPad|Mobile/i.test(ua) || Math.min(screen.width, screen.height) < 900);
}

/** Use the fast viewer? Defaults to yes on phones; the toolbar toggle is remembered. */
export function fastViewerPreferred(): boolean {
  try {
    const v = localStorage.getItem(FAST_KEY);
    if (v === "1") return true;
    if (v === "0") return false;
  } catch {
    // storage blocked
  }
  return isPhone();
}

export function setFastViewerPreferred(on: boolean): void {
  try {
    localStorage.setItem(FAST_KEY, on ? "1" : "0");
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

/** `xr`: a standalone headset (Quest) running at 72-90 Hz, where missed frames hurt most. */
export function lodProfile(kind: "auto" | "xr" = "auto"): LodProfile {
  if (kind === "xr") {
    return { budget: 700_000, minBudget: 200_000, maxBudget: 1_600_000, minPx: 0.5, maxDpr: 1, slowMs: 16.5, fastMs: 14.2 };
  }
  return isPhone()
    ? { budget: 450_000, minBudget: 120_000, maxBudget: 900_000, minPx: 0.7, maxDpr: 1.5, slowMs: 30, fastMs: 19 }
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
