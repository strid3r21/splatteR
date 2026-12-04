export interface CameraPreset {
  camera_up: [number, number, number];
  initial_position: [number, number, number];
  initial_look_at: [number, number, number];
  max_distance?: number | null;
}

export interface BackendInfo {
  id: string;
  name: string;
  description: string;
  available: boolean;
  reason?: string | null;
  recommended_vram_gb: number;
  scene_type: "scene" | "object" | "preview";
  input_type?: "image" | "video";
  default_camera: CameraPreset;
}

export interface GpuInfo {
  index: number;
  name: string;
  total_vram_mb: number;
  free_vram_mb?: number | null;
  /** "local:N" (the server) or "node:<name>:N" (a remote GPU node) */
  id: string;
  node?: string | null;
  online?: boolean;
  enabled?: boolean;
}

export interface GpuNode {
  name: string;
  url: string;
  online: boolean;
  error?: string | null;
  backends: Record<string, boolean>;
}

export interface GpuAdminView {
  slots: GpuInfo[];
  nodes: GpuNode[];
}

export interface VlmStatus {
  configured: boolean;
  api_url: string;
  default_model: string;
  available_models: string[];
}

export interface SystemInfo {
  app_name: string;
  default_backend: string;
  cuda_available: boolean;
  gpus: GpuInfo[];
  backends: BackendInfo[];
  vlm?: VlmStatus;
  /** a media folder is mounted on the server (pick photos/videos without uploading) */
  media_folder?: boolean;
}

export interface UserInfo {
  username: string;
  role: "admin" | "user";
  created_at: string;
  scene_count: number;
  /** app lock PIN set (phones / headsets ask for it) */
  pin_enabled?: boolean;
}

export interface SceneRecord {
  id: string;
  name: string;
  favorite?: boolean;
  owner: string;
  backend: string;
  kind?: "image" | "video";
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress?: number;
  stage?: string | null;
  created_at: string;
  completed_at?: string | null;
  duration_seconds?: number | null;
  error?: string | null;
  image_url?: string | null;
  orbit_url?: string | null;
  /** orbit video solved with COLMAP: frames + camera model zip (LichtFeld etc.) */
  colmap_url?: string | null;
  /** the generated starting view, set once the user saved their own */
  camera_default?: CameraPreset | null;
  ply_url?: string | null;
  ply_size_bytes?: number | null;
  video_url?: string | null;
  video_size_bytes?: number | null;
  source_video_url?: string | null;
  camera: CameraPreset;
  params: Record<string, unknown>;
  vlm_analysis?: Record<string, any> | null;
}
