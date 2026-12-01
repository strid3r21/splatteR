import type { SceneRecord, SystemInfo } from "./types";

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
  } catch {
    // ignore JSON parse failure
  }
  return `Request failed with status ${res.status}`;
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

export async function generateScene(opts: {
  file: File;
  leftImage?: File | null;
  rightImage?: File | null;
  backImage?: File | null;
  backend: string;
  name?: string;
  prompt?: string;
  seed?: number;
  numFrames?: number;
  iterations?: number;
  gpuIndex?: number;
}): Promise<SceneRecord> {
  const form = new FormData();
  form.append("file", opts.file);
  if (opts.leftImage) form.append("left_image", opts.leftImage);
  if (opts.rightImage) form.append("right_image", opts.rightImage);
  if (opts.backImage) form.append("back_image", opts.backImage);
  form.append("backend", opts.backend);
  if (opts.name) form.append("name", opts.name);
  if (opts.prompt) form.append("prompt", opts.prompt);
  if (opts.seed !== undefined) form.append("seed", String(opts.seed));
  if (opts.numFrames !== undefined) form.append("num_frames", String(opts.numFrames));
  if (opts.iterations !== undefined) form.append("iterations", String(opts.iterations));
  if (opts.gpuIndex !== undefined) form.append("gpu_index", String(opts.gpuIndex));

  const res = await fetch("/api/scenes/generate", {
    method: "POST",
    body: form,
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

export async function deleteScene(sceneId: string): Promise<void> {
  const res = await fetch(`/api/scenes/${encodeURIComponent(sceneId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
}
