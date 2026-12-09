import type { GpuAdminView, SceneRecord, SystemInfo, UserInfo } from "./types";

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
  } catch {
    // ignore JSON parse failure
  }
  return `Request failed with status ${res.status}`;
}

export async function fetchMe(): Promise<UserInfo | null> {
  const res = await fetch("/api/auth/me");
  if (res.status === 401) return null;
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function login(username: string, password: string): Promise<UserInfo> {
  const res = await fetch("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

/** Set or change (pin) or remove (null) the app lock PIN; the password confirms it. */
export async function setPin(password: string, pin: string | null): Promise<UserInfo> {
  const res = await fetch("/api/auth/pin", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ password, pin }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

/** "ok", or why not: "wrong" (with message) or "signed-out" (too many tries). */
export async function verifyPin(pin: string): Promise<{ result: "ok" | "wrong" | "signed-out"; message?: string }> {
  const res = await fetch("/api/auth/pin/verify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pin }),
  });
  if (res.ok) return { result: "ok" };
  const message = await parseError(res);
  return { result: res.status === 423 || res.status === 401 && /authenticated/i.test(message) ? "signed-out" : "wrong", message };
}

export async function logout(): Promise<void> {
  await fetch("/api/auth/logout", { method: "POST" });
}

export async function adminGpus(): Promise<GpuAdminView> {
  const res = await fetch("/api/admin/gpus");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function adminSetDisabledGpus(disabled: string[]): Promise<GpuAdminView> {
  const res = await fetch("/api/admin/gpus", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ disabled }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function adminAddNode(name: string, url: string, token: string): Promise<GpuAdminView> {
  const res = await fetch("/api/admin/nodes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, url, token }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function adminRemoveNode(name: string): Promise<GpuAdminView> {
  const res = await fetch(`/api/admin/nodes/${encodeURIComponent(name)}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function adminListUsers(): Promise<UserInfo[]> {
  const res = await fetch("/api/admin/users");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function adminCreateUser(
  username: string,
  password: string,
  role: "admin" | "user" = "user"
): Promise<UserInfo> {
  const res = await fetch("/api/admin/users", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password, role }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function adminSetPassword(username: string, password: string): Promise<void> {
  const res = await fetch(`/api/admin/users/${encodeURIComponent(username)}/password`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ password }),
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function adminDeleteUser(username: string): Promise<void> {
  const res = await fetch(`/api/admin/users/${encodeURIComponent(username)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function fetchSystemInfo(): Promise<SystemInfo> {
  const res = await fetch("/api/system");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchScenes(): Promise<SceneRecord[]> {
  const res = await fetch("/api/scenes");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchScene(sceneId: string): Promise<SceneRecord> {
  const res = await fetch(`/api/scenes/${encodeURIComponent(sceneId)}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export interface SceneSettings {
  backend: string;
  name?: string;
  prompt?: string;
  seed?: number;
  /** GPU slot id ("local:0", "node:desk:0"); empty = Auto */
  gpu?: string;
  useVlm?: boolean;
  vlmModel?: string;
  floatOverlays?: boolean;
  extendedParallax?: boolean;
  parallaxStrength?: string;
  overlayMode?: string;
  /** extended parallax: keep SHARP's and FlashWorld's outputs for replaying the merge */
  keepIntermediates?: boolean;
}

function appendSettings(form: FormData, opts: SceneSettings): void {
  form.append("backend", opts.backend);
  if (opts.name) form.append("name", opts.name);
  if (opts.prompt) form.append("prompt", opts.prompt);
  if (opts.seed !== undefined) form.append("seed", String(opts.seed));
  if (opts.gpu) form.append("gpu", opts.gpu);
  if (opts.useVlm !== undefined) form.append("use_vlm", String(opts.useVlm));
  if (opts.vlmModel) form.append("vlm_model", opts.vlmModel);
  if (opts.floatOverlays !== undefined) form.append("float_overlays", String(opts.floatOverlays));
  if (opts.extendedParallax !== undefined) form.append("extended_parallax", String(opts.extendedParallax));
  if (opts.parallaxStrength) form.append("parallax_strength", opts.parallaxStrength);
  if (opts.overlayMode) form.append("overlay_mode", opts.overlayMode);
  if (opts.keepIntermediates) form.append("keep_intermediates", "true");
}

/** Per-scene diagnostics: the generation log, and a zip with log + debug images. */
export const sceneLogUrl = (id: string) => `/api/scenes/${id}/log`;
export const sceneDiagnosticsUrl = (id: string) => `/api/scenes/${id}/diagnostics.zip`;
export const sceneIntermediatesUrl = (id: string) => `/api/scenes/${id}/intermediates.zip`;

/** A photo/video from the server's media folder is sent as its path instead of uploaded. */
export async function generateScene(opts: SceneSettings & { file: File; mediaPath?: string }): Promise<SceneRecord> {
  const form = new FormData();
  if (opts.mediaPath) form.append("media_path", opts.mediaPath);
  else form.append("file", opts.file);
  appendSettings(form, opts);
  const res = await fetch("/api/scenes/generate", { method: "POST", body: form });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export interface VideoSettings {
  name?: string;
  fps: number;
  startS: number;
  durationS: number;
  density: "light" | "standard" | "dense" | "custom";
  /** Splats per frame when density is "custom" (20k - 1,179,648) */
  targetSplats?: number;
  focal35mm: number;
  /** GPU slot id ("local:0", "node:desk:0"); empty = Auto */
  gpu?: string;
  /** "3d_video" = per-frame playback; "orbit" = orbit video -> one 3D scene */
  mode?: "3d_video" | "orbit";
  orbitFrames?: number;
  iterations?: number;
  trainRes?: number;
  subjectOnly?: boolean;
  /** orbit: cut the background, keep it as a backdrop, or train it as real 3D */
  orbitBackground?: "remove" | "keep" | "scene";
  cleanEdges?: boolean;
  bgFill?: boolean;
  stableDepth?: boolean;
  /** 3D video: keep the background or cut everything but the subject away */
  videoBackground?: "keep" | "remove";
}

function appendVideoSettings(form: FormData, v: VideoSettings): void {
  if (v.name) form.append("name", v.name);
  form.append("fps", String(v.fps));
  form.append("start_s", String(v.startS));
  form.append("duration_s", String(v.durationS));
  form.append("density", v.density);
  if (v.density === "custom" && v.targetSplats) form.append("target_splats", String(Math.round(v.targetSplats)));
  form.append("focal_35mm", String(v.focal35mm));
  if (v.gpu) form.append("gpu", v.gpu);
  if (v.mode) {
    form.set("video_mode", v.mode);
    if (v.mode === "orbit") {
      if (v.orbitFrames) form.set("orbit_frames", String(v.orbitFrames));
      if (v.iterations) form.set("iterations", String(v.iterations));
      if (v.trainRes) form.set("train_res", String(v.trainRes));
      if (v.subjectOnly !== undefined) form.set("subject_only", String(v.subjectOnly));
      if (v.orbitBackground) {
        form.set("orbit_background", v.orbitBackground);
        form.set("subject_only", String(v.orbitBackground === "remove"));
      }
    } else {
      if (v.cleanEdges !== undefined) form.set("clean_edges", String(v.cleanEdges));
      if (v.bgFill !== undefined) form.set("bg_fill", String(v.bgFill));
      if (v.stableDepth !== undefined) form.set("stable_depth", String(v.stableDepth));
      if (v.videoBackground) form.set("video_background", v.videoBackground);
    }
  }
}

export async function generateVideoScene(file: File, v: VideoSettings, mediaPath?: string): Promise<SceneRecord> {
  const form = new FormData();
  if (mediaPath) form.append("media_path", mediaPath);
  else form.append("file", file);
  appendVideoSettings(form, v);
  const res = await fetch("/api/scenes/generate-video", { method: "POST", body: form });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function retryScene(
  sceneId: string,
  opts: SceneSettings & { video?: VideoSettings }
): Promise<SceneRecord> {
  const form = new FormData();
  appendSettings(form, opts);
  if (opts.video) appendVideoSettings(form, opts.video);
  const res = await fetch(`/api/scenes/${encodeURIComponent(sceneId)}/retry`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function cancelScene(sceneId: string): Promise<SceneRecord> {
  const res = await fetch(`/api/scenes/${encodeURIComponent(sceneId)}/cancel`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function importPlyFile(file: File, name?: string): Promise<SceneRecord> {
  const form = new FormData();
  form.append("file", file);
  if (name) form.append("name", name);

  const res = await fetch("/api/scenes/import-ply", {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export interface ScenePatch {
  name?: string;
  favorite?: boolean;
  /** starting view + orbit pivot */
  camera?: { initial_position: number[]; initial_look_at: number[] };
  /** back to the generated starting view */
  reset_camera?: boolean;
}

export async function updateScene(
  sceneId: string,
  patch: ScenePatch
): Promise<SceneRecord> {
  const res = await fetch(`/api/scenes/${encodeURIComponent(sceneId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteScene(sceneId: string): Promise<void> {
  const res = await fetch(`/api/scenes/${encodeURIComponent(sceneId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export interface EditLayerPayload {
  scene_id: string;
  /** base64 packed bitmask of erased .ply rows */
  removed: string | null;
  /** row-major 4x4 placement */
  matrix: number[] | null;
  gain: [number, number, number] | null;
}

/** Save the splat editor's result: in place (one scene, original kept) or as a new scene. */
export async function saveSplatEdit(
  layers: EditLayerPayload[],
  mode: "overwrite" | "new",
  name?: string
): Promise<SceneRecord> {
  const res = await fetch("/api/scenes/edit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ layers, mode, name }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function revertSplatEdits(sceneId: string): Promise<SceneRecord> {
  const res = await fetch(`/api/scenes/${encodeURIComponent(sceneId)}/revert-edits`, { method: "POST" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

/** Add the source clip's sound to an existing 3D video. Returns the audio file name. */
export async function addVideoAudio(sceneId: string): Promise<string> {
  const res = await fetch(`/api/scenes/${encodeURIComponent(sceneId)}/video-audio`, { method: "POST" });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()).audio;
}

export interface MediaListing {
  path: string;
  dirs: string[];
  files: { name: string; kind: "image" | "video"; size: number; mtime: number }[];
  total_files: number;
  offset: number;
}

export async function listMedia(path: string, offset = 0): Promise<MediaListing> {
  const res = await fetch(`/api/media/list?path=${encodeURIComponent(path)}&offset=${offset}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export const mediaThumbUrl = (path: string) => `/api/media/thumb?path=${encodeURIComponent(path)}`;
export const mediaFileUrl = (path: string) => `/api/media/file?path=${encodeURIComponent(path)}`;

export interface ApiKeyInfo {
  id: string;
  name: string;
  created_at: string;
  last_used_at: string | null;
  hint: string;
  /** Only in the response that creates the key */
  key?: string;
}

export async function listApiKeys(): Promise<ApiKeyInfo[]> {
  const res = await fetch("/api/auth/api-keys");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createApiKey(name: string): Promise<ApiKeyInfo> {
  const res = await fetch("/api/auth/api-keys", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function revokeApiKey(id: string): Promise<void> {
  const res = await fetch(`/api/auth/api-keys/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await parseError(res));
}
