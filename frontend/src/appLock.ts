/**
 * App lock: on phones and headsets, a user with a PIN gets the lock screen whenever
 * splatteR loses focus (another app, the home screen, the Quest menu, screen off) and
 * when it starts. Its own pickers and VR sessions don't count as leaving.
 */
import { isHeadset, isPhone } from "./perf";

/** Devices the lock applies to (the Android app counts as a phone). */
export function lockApplies(): boolean {
  return isPhone() || isHeadset();
}

let xrSessions = 0;
let xrEndedAt = 0;
let pickerOpenUntil = 0;

/** VR sessions take focus from the page; don't treat that as leaving the app. */
export function trackXrSession(session: any): void {
  xrSessions++;
  session.addEventListener?.("end", () => {
    xrSessions = Math.max(0, xrSessions - 1);
    xrEndedAt = performance.now();
  });
}

function exempt(): boolean {
  const now = performance.now();
  if (xrSessions > 0 || now - xrEndedAt < 1500) return true;
  if (now < pickerOpenUntil) return true;
  // a native dropdown (select) can take focus from the window on headsets
  const el = document.activeElement as HTMLElement | null;
  return Boolean(el && el.tagName === "SELECT");
}

/**
 * Calls `lock` whenever the app should lock. Returns a cleanup function.
 */
export function watchForLeaving(lock: () => void): () => void {
  // file pickers and the camera open on top of the page: let them come back unlocked
  const onClick = (e: Event) => {
    const t = e.target as HTMLElement | null;
    if (t instanceof HTMLInputElement && t.type === "file") pickerOpenUntil = performance.now() + 10 * 60_000;
  };
  const pickerDone = () => {
    // focus / change fire as the picker closes; keep the exemption a moment longer
    if (pickerOpenUntil > performance.now()) pickerOpenUntil = performance.now() + 1500;
  };
  const onHidden = () => {
    if (document.visibilityState === "hidden" && !exempt()) lock();
  };
  const onPageHide = () => {
    if (!exempt()) lock();
  };
  let blurTimer = 0;
  const onBlur = () => {
    // headsets: another panel or the system menu took focus
    if (!isHeadset()) return;
    window.clearTimeout(blurTimer);
    blurTimer = window.setTimeout(() => {
      // typing: the Quest system keyboard takes focus from the page too
      const el = document.activeElement as HTMLElement | null;
      const typing = el && (el.tagName === "TEXTAREA" || (el.tagName === "INPUT" && (el as HTMLInputElement).type !== "file"));
      if (!document.hasFocus() && !typing && !exempt()) lock();
    }, 400);
  };
  const onFocus = () => {
    window.clearTimeout(blurTimer);
    pickerDone();
  };
  document.addEventListener("click", onClick, true);
  document.addEventListener("change", pickerDone, true);
  document.addEventListener("visibilitychange", onHidden);
  window.addEventListener("pagehide", onPageHide);
  window.addEventListener("blur", onBlur);
  window.addEventListener("focus", onFocus);
  // the Android app calls this when it goes to the background (before its preview snapshot)
  (window as any).splatterLock = () => {
    if (!exempt()) lock();
  };
  return () => {
    window.clearTimeout(blurTimer);
    document.removeEventListener("click", onClick, true);
    document.removeEventListener("change", pickerDone, true);
    document.removeEventListener("visibilitychange", onHidden);
    window.removeEventListener("pagehide", onPageHide);
    window.removeEventListener("blur", onBlur);
    window.removeEventListener("focus", onFocus);
    delete (window as any).splatterLock;
  };
}

/** Stop anything audible behind the lock screen. */
export function pauseMedia(): void {
  window.dispatchEvent(new Event("splatter-lock"));
  document.querySelectorAll("audio, video").forEach((m) => (m as HTMLMediaElement).pause());
}
