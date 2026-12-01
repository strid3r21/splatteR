export interface CameraPreset {
  camera_up: [number, number, number];
  initial_position: [number, number, number];
  initial_look_at: [number, number, number];
}

export interface BackendInfo {
  id: string;
  name: string;
  description: string;
  available: boolean;
  reason?: string | null;
  recommended_vram_gb: number;
  scene_type: "scene" | "object" | "preview";
  default_camera: CameraPreset;
}

export interface GpuInfo {
  index: number;
  name: string;
  total_vram_mb: number;
  free_vram_mb?: number | null;
}

export interface SystemInfo {
  app_name: string;
  default_backend: string;
  cuda_available: boolean;
  gpus: GpuInfo[];
  backends: BackendInfo[];
}

export interface SceneRecord {
  id: string;
  name: string;
  backend: string;
  status: "queued" | "running" | "completed" | "failed";
  created_at: string;
  completed_at?: string | null;
  duration_seconds?: number | null;
  error?: string | null;
  image_url?: string | null;
  orbit_url?: string | null;
  ply_url?: string | null;
  ply_size_bytes?: number | null;
  camera: CameraPreset;
  params: Record<string, unknown>;
}
