import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Loader2,
  RotateCcw,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import type { BackendInfo, GpuInfo, SceneRecord, VlmStatus } from "../types";

const MAX_EXTRA_PHOTOS = 7;
const SEVA_T = 21; // SEVA frames per batch

type QualityPreset = "fast" | "balanced" | "high" | "custom";
const PRESETS: Record<Exclude<QualityPreset, "custom">, {
  rings: number; frames: number; steps: number; iters: number;
}> = {
  // 19 views + 1 photo = one SEVA batch (single pass): fastest multi-height orbit
  fast: { rings: 2, frames: 10, steps: 25, iters: 2000 },
  balanced: { rings: 2, frames: 16, steps: 30, iters: 3000 },
  high: { rings: 3, frames: 21, steps: 50, iters: 4500 },
};

export type VideoDensity = "light" | "standard" | "dense" | "custom";
const MAX_SPLATS_PER_FRAME = 1_179_648; // SHARP's full 2 x 768 x 768 grid
export interface VideoOptions {
  fps: number;
  startS: number;
  durationS: number;
  density: VideoDensity;
  focal35mm: number;
  targetSplats: number;
  mode: "3d_video" | "orbit";
  orbitFrames: number;
  iterations: number;
  trainRes: number;
  subjectOnly: boolean;
  cleanEdges: boolean;
  bgFill: boolean;
  stableDepth: boolean;
}

const ORBIT_MAX_S = 30;

const VIDEO_EXT = /\.(mp4|mov|m4v|webm|mkv)$/i;
const isVideoFile = (f: File) => f.type.startsWith("video/") || VIDEO_EXT.test(f.name);
const MAX_VIDEO_S = 10;
// Measured on an RTX 4070 SUPER: splats per frame and seconds per frame by density
const DENSITY_INFO: Record<Exclude<VideoDensity, "custom">, { splats: number; secPerFrame: number; label: string }> = {
  light: { splats: 74_000, secPerFrame: 0.9, label: "Light" },
  standard: { splats: 130_000, secPerFrame: 1.05, label: "Standard" },
  dense: { splats: 290_000, secPerFrame: 1.35, label: "Dense" },
};
// Fit to the measurements above: ~0.78 s + 2 µs per splat per frame
const secPerFrameFor = (splats: number) => 0.78 + 2.0e-6 * splats;

export interface GenerateOptions {
  isVideo: boolean;
  video: VideoOptions;
  file: File | null;
  extraImages: File[];
  keepExtraViews: boolean;
  name: string;
  prompt: string;
  seed: number;
  numFrames: number;
  orbitRings: number;
  sevaSteps: number;
  iterations: number;
  gpuIndex: number;
  useVlm: boolean;
  vlmModel: string;
  floatOverlays: boolean;
  vlmCritique: boolean;
  subjectOnly: boolean;
  backdrop: boolean;
  extendedParallax: boolean;
  parallaxStrength: string;
  parallaxMethod: string;
  overlayMode: string;
}

interface UploadPanelProps {
  backends: BackendInfo[];
  gpus: GpuInfo[];
  vlm?: VlmStatus;
  selectedBackend: string;
  onSelectBackend: (id: string) => void;
  onGenerate: (opts: GenerateOptions) => Promise<void>;
  onRetry: (sourceId: string, opts: GenerateOptions) => Promise<void>;
  retrySource: SceneRecord | null;
  onClearRetry: () => void;
  isSubmitting: boolean;
}

const num = (v: unknown, fallback: number): number =>
  typeof v === "number" && Number.isFinite(v) ? v : fallback;

export const UploadPanel: React.FC<UploadPanelProps> = ({
  backends,
  gpus,
  vlm,
  selectedBackend,
  onSelectBackend,
  onGenerate,
  onRetry,
  retrySource,
  onClearRetry,
  isSubmitting,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const extraInputRef = useRef<HTMLInputElement | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [extraImages, setExtraImages] = useState<File[]>([]);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [sceneName, setSceneName] = useState("");
  const [prompt, setPrompt] = useState("");
  const [seed, setSeed] = useState(23);
  const [quality, setQuality] = useState<QualityPreset>("balanced");
  const [numFrames, setNumFrames] = useState(PRESETS.balanced.frames);
  const [orbitRings, setOrbitRings] = useState(PRESETS.balanced.rings);
  const [sevaSteps, setSevaSteps] = useState(PRESETS.balanced.steps);
  const [iterations, setIterations] = useState(PRESETS.balanced.iters);
  const [gpuIndex, setGpuIndex] = useState(-1);
  const [useVlm, setUseVlm] = useState(false);
  const [vlmModel, setVlmModel] = useState("");
  const [vlmCritique, setVlmCritique] = useState(true);
  const [subjectOnly, setSubjectOnly] = useState(true);
  const [backdrop, setBackdrop] = useState(false);
  const [extendedParallax, setExtendedParallax] = useState(false);
  const [parallaxStrength, setParallaxStrength] = useState("standard");
  const [parallaxMethod, setParallaxMethod] = useState("flashworld");
  const [overlayMode, setOverlayMode] = useState("remove");
  const [dragOver, setDragOver] = useState(false);
  const [keepExtraViews, setKeepExtraViews] = useState(true);
  const [videoFps, setVideoFps] = useState(24);
  const [videoStart, setVideoStart] = useState(0);
  const [videoDuration, setVideoDuration] = useState(MAX_VIDEO_S);
  const [videoDensity, setVideoDensity] = useState<VideoDensity>("standard");
  const [videoFocal, setVideoFocal] = useState(28);
  const [targetSplats, setTargetSplats] = useState(500_000);
  const [clipLength, setClipLength] = useState<number | null>(null);
  const [videoKind, setVideoKind] = useState<"3d_video" | "orbit">("orbit");
  const [orbitFrames, setOrbitFrames] = useState(48);
  const [orbitIters, setOrbitIters] = useState(5000);
  const [orbitRes, setOrbitRes] = useState(960);
  const [cleanEdges, setCleanEdges] = useState(true);
  const [bgFill, setBgFill] = useState(true);
  const [stableDepth, setStableDepth] = useState(true);

  const retryExtraCount =
    retrySource && Array.isArray(retrySource.params?.extra_views)
      ? (retrySource.params.extra_views as unknown[]).length
      : 0;
  const isRetry = Boolean(retrySource && !file);
  const videoMode = file ? isVideoFile(file) : Boolean(isRetry && retrySource?.kind === "video");

  const applyPreset = (q: QualityPreset) => {
    setQuality(q);
    if (q === "custom") return;
    const p = PRESETS[q];
    setOrbitRings(p.rings);
    setNumFrames(p.frames);
    setSevaSteps(p.steps);
    setIterations(p.iters);
  };
  const setCustom = (setter: (v: number) => void, v: number) => {
    setter(v);
    setQuality("custom");
  };
  const matchPreset = (rings: number, frames: number, steps: number, iters: number) =>
    (Object.entries(PRESETS).find(
      ([, p]) => p.rings === rings && p.frames === frames && p.steps === steps && p.iters === iters
    )?.[0] as QualityPreset | undefined) ?? "custom";
  const keptExtras = isRetry && keepExtraViews ? retryExtraCount : 0;
  const maxNewExtras = Math.max(0, MAX_EXTRA_PHOTOS - keptExtras);
  // Mirrors the backend: eye-level ring skips the input photo's own viewpoint
  const sevaViews = orbitRings * numFrames - 1;
  const sevaInputs = 1 + keptExtras + Math.min(extraImages.length, maxNewExtras);
  // Two-pass batch count fitted to SEVA's chunk scheduler (31→4, 41→5, 62→6)
  const sevaBatches =
    sevaViews + sevaInputs <= SEVA_T ? 1 : 1 + Math.ceil(sevaViews / 12.6);

  // Load a scene's settings into the form when "Retry" is clicked
  useEffect(() => {
    if (!retrySource) return;
    const p = retrySource.params ?? {};
    setFile(null);
    setExtraImages([]);
    setKeepExtraViews(true);
    setSceneName(retrySource.name);
    setPrompt(typeof p.prompt === "string" ? p.prompt : "");
    setSeed(num(p.seed, 23));
    const rings = num(p.orbit_rings, 2);
    const frames = num(p.num_frames, 16);
    const steps = num(p.seva_steps, 30);
    const iters = num(p.iterations, 3000);
    setOrbitRings(rings);
    setNumFrames(frames);
    setSevaSteps(steps);
    setIterations(iters);
    setQuality(matchPreset(rings, frames, steps, iters));
    setGpuIndex(num(p.gpu_requested, -1));
    if (retrySource.kind === "video") {
      setVideoFps(num(p.fps, 24));
      setVideoStart(num(p.start_s, 0));
      setVideoDuration(num(p.duration_s, MAX_VIDEO_S));
      setVideoFocal(num(p.focal_35mm, 28));
      setVideoKind(retrySource.backend === "video_orbit" ? "orbit" : "3d_video");
      setOrbitFrames(num(p.orbit_frames, 48));
      setOrbitIters(num(p.iterations, 5000));
      setOrbitRes(num(p.train_res, 960));
      setCleanEdges(p.clean_edges !== false);
      setBgFill(p.bg_fill !== false);
      setStableDepth(p.stable_depth !== false);
      if (typeof p.target_splats === "number") setTargetSplats(p.target_splats);
      if (p.density === "light" || p.density === "standard" || p.density === "dense" || p.density === "custom") {
        setVideoDensity(p.density);
      }
      setClipLength(null);
    }
    if (typeof p.use_vlm === "boolean") setUseVlm(p.use_vlm);
    if (typeof p.vlm_model === "string" && p.vlm_model) setVlmModel(p.vlm_model);
    if (typeof p.vlm_critique === "boolean") setVlmCritique(p.vlm_critique);
    setSubjectOnly(typeof p.subject_only === "boolean" ? p.subject_only : true);
    setBackdrop(typeof p.backdrop === "boolean" ? p.backdrop : false);
    setExtendedParallax(p.extended_parallax === true);
    if (typeof p.parallax_strength === "string") setParallaxStrength(p.parallax_strength);
    if (p.parallax_method === "flashworld" || p.parallax_method === "anypaint") setParallaxMethod(p.parallax_method);
    if (typeof p.overlay_mode === "string" && p.overlay_mode) setOverlayMode(p.overlay_mode);
    else if (typeof p.float_overlays === "boolean") setOverlayMode(p.float_overlays ? "float" : "auto");
    if (backends.some((b) => b.id === retrySource.backend)) {
      onSelectBackend(retrySource.backend);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [retrySource?.id]);

  useEffect(() => {
    if (vlm?.configured) {
      setUseVlm(true);
      if (vlm.default_model && !vlmModel) {
        setVlmModel(vlm.default_model);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [vlm?.configured, vlm?.default_model]);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleFilePick = (picked: File | undefined | null) => {
    if (!picked) return;
    if (retrySource) onClearRetry(); // a new photo means a fresh scene, not a retry
    setFile(picked);
    if (isVideoFile(picked)) {
      setVideoStart(0);
      setVideoDuration(videoKind === "orbit" ? ORBIT_MAX_S : MAX_VIDEO_S);
      setClipLength(null);
    }
    const stem = picked.name.replace(/\.[^.]+$/, "");
    setSceneName(stem);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped && (dropped.type.startsWith("image/") || isVideoFile(dropped))) {
      handleFilePick(dropped);
    }
  };

  const activeBackendObj = backends.find((b) =>
    videoMode ? b.id === (videoKind === "orbit" ? "video_orbit" : "sharp_video") : b.id === selectedBackend
  );
  const canGenerate = Boolean(
    (file || isRetry) && activeBackendObj?.available && !isSubmitting
  );
  const videoFrames = Math.max(1, Math.round(videoFps * videoDuration));
  const splatsPerFrame = videoDensity === "custom" ? targetSplats : DENSITY_INFO[videoDensity].splats;
  const videoMB = (videoFrames * splatsPerFrame * 16) / 1e6;
  const videoMinutes = (videoFrames * secPerFrameFor(splatsPerFrame) + 15) / 60;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!canGenerate) return;
    const opts: GenerateOptions = {
      isVideo: videoMode,
      video: {
        fps: videoFps,
        startS: videoStart,
        durationS: videoDuration,
        density: videoDensity,
        focal35mm: videoFocal,
        targetSplats,
        mode: videoKind,
        orbitFrames,
        iterations: orbitIters,
        trainRes: orbitRes,
        subjectOnly,
        cleanEdges,
        bgFill,
        stableDepth,
      },
      file,
      extraImages: extraImages.slice(0, maxNewExtras),
      keepExtraViews,
      name: sceneName.trim(),
      prompt: prompt.trim(),
      seed,
      numFrames,
      orbitRings,
      sevaSteps,
      iterations,
      gpuIndex,
      useVlm: Boolean(vlm?.configured && useVlm),
      vlmModel: vlmModel.trim(),
      vlmCritique,
      subjectOnly,
      backdrop: subjectOnly && backdrop,
      extendedParallax: selectedBackend === "sharp" && extendedParallax,
      parallaxStrength,
      parallaxMethod,
      overlayMode,
      floatOverlays: overlayMode === "float",
    };
    if (isRetry && retrySource) {
      await onRetry(retrySource.id, opts);
    } else {
      await onGenerate(opts);
    }
  };

  const shownPreview = previewUrl ?? (isRetry ? retrySource?.image_url ?? null : null);

  return (
    <form className="panel-section" onSubmit={handleSubmit}>
      <div className="section-label">1. Input Image</div>

      {isRetry && retrySource && (
        <div className="retry-banner">
          <RotateCcw size={13} />
          <span>
            Retrying <strong>{retrySource.name}</strong> with its photo. Change any settings
            below; the original scene is kept.
          </span>
          <button type="button" className="icon-btn" title="Cancel retry" onClick={onClearRetry}>
            <X size={13} />
          </button>
        </div>
      )}

      <div
        className={`dropzone ${dragOver ? "drag-over" : ""} ${shownPreview ? "has-preview" : ""}`}
        onClick={() => fileInputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp,video/mp4,video/quicktime,video/webm,video/x-matroska,.mkv,.m4v"
          hidden
          onChange={(e) => handleFilePick(e.target.files?.[0])}
        />

        {shownPreview ? (
          <div className="dropzone-preview">
            {file && isVideoFile(file) ? (
              <video
                src={shownPreview}
                muted
                loop
                autoPlay
                playsInline
                onLoadedMetadata={(e) => {
                  const d = e.currentTarget.duration;
                  if (Number.isFinite(d) && d > 0) {
                    setClipLength(d);
                    setVideoDuration(
                      Math.min(videoKind === "orbit" ? ORBIT_MAX_S : MAX_VIDEO_S, Math.max(0.5, d))
                    );
                  }
                }}
              />
            ) : (
              <img src={shownPreview} alt="Selected preview" />
            )}
            <div className="dropzone-preview-overlay">
              {isRetry ? "Drop a new image to start a fresh scene" : "Click or drop to replace"}
            </div>
          </div>
        ) : (
          <div className="dropzone-empty">
            <Upload size={24} className="accent-icon" />
            <span className="dropzone-title">Drop an image or click to browse</span>
            <span className="dropzone-sub">Photo (PNG, JPG, WEBP) or video clip (MP4, MOV, WEBM)</span>
          </div>
        )}
      </div>

      <div className="field-group">
        <label htmlFor="scene-name">Scene Name</label>
        <input
          id="scene-name"
          type="text"
          value={sceneName}
          onChange={(e) => setSceneName(e.target.value)}
          placeholder="e.g. bear-scene"
        />
      </div>

      {!videoMode && (
      <details className="context-accordion">
        <summary>
          Extra Views &amp; Context{" "}
          {(extraImages.length > 0 || keptExtras > 0 || prompt.trim()) && (
            <span className="mini-tag">Active</span>
          )}
        </summary>

        <div className="field-group">
          <label>Extra Photos of the Subject (optional, up to {MAX_EXTRA_PHOTOS})</label>
          <p className="field-hint">
            Any angle: 3/4 views, profiles, face close-ups. Camera poses are estimated
            automatically and the photos guide SEVA so the subject keeps their likeness.
          </p>
          <input
            ref={extraInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            multiple
            hidden
            onChange={(e) => {
              const picked = Array.from(e.target.files ?? []);
              setExtraImages((prev) => [...prev, ...picked].slice(0, maxNewExtras));
              e.target.value = "";
            }}
          />
          {isRetry && retryExtraCount > 0 && (
            <label className="check-row">
              <input
                type="checkbox"
                checked={keepExtraViews}
                onChange={(e) => setKeepExtraViews(e.target.checked)}
              />
              <span>
                Keep {retryExtraCount} extra photo{retryExtraCount > 1 ? "s" : ""} from the
                original
              </span>
            </label>
          )}
          <div className="ref-views-grid">
            {extraImages.map((img, idx) => (
              <div className="ref-slot" key={`${img.name}-${idx}`}>
                <span className="ref-label">Photo {idx + 2 + keptExtras}</span>
                <span className="ref-file">{img.name}</span>
                <button
                  type="button"
                  className="ref-clear"
                  onClick={() => setExtraImages((prev) => prev.filter((_, i) => i !== idx))}
                >
                  ×
                </button>
              </div>
            ))}
            {extraImages.length < maxNewExtras && (
              <div className="ref-slot" onClick={() => extraInputRef.current?.click()}>
                <span className="ref-label">Add Photos</span>
                <span className="ref-file">+ Add</span>
              </div>
            )}
          </div>
        </div>

        <div className="field-group" style={{ marginTop: 8 }}>
          <label htmlFor="scene-prompt">Scene Context Prompt (optional)</label>
          <textarea
            id="scene-prompt"
            rows={2}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="e.g. outdoor forest park, keep date stamp floating in front..."
          />
        </div>
      </details>
      )}

      {videoMode ? (
        <div className="extra-options" style={{ marginTop: 14 }}>
          <div className="section-label">2. What is this video?</div>
          <div className="segmented">
            <button
              type="button"
              className={videoKind === "orbit" ? "active" : ""}
              onClick={() => {
                setVideoKind("orbit");
                if (clipLength) setVideoDuration(Math.min(ORBIT_MAX_S, clipLength));
              }}
            >
              Orbit → 3D scene
            </button>
            <button
              type="button"
              className={videoKind === "3d_video" ? "active" : ""}
              onClick={() => {
                setVideoKind("3d_video");
                setVideoDuration((d) => Math.min(MAX_VIDEO_S, d));
              }}
            >
              3D video playback
            </button>
          </div>
          {videoKind === "orbit" ? (
            <>
              <p className="field-hint">
                A video circling a person, object or scene that stays still. splatteR recovers
                every frame's camera (VGGT) and trains one high-resolution splat you can orbit.
                Tip for MiniMax H3 FL2VA: use the photo as both the first and last frame and
                prompt something like “the camera slowly orbits 360° around them, everyone
                frozen completely still, no movement”.
              </p>
              <div className="field-row">
                <div className="field-group" style={{ flex: 1 }}>
                  <label htmlFor="orbit-frames">Frames to use</label>
                  <select id="orbit-frames" value={orbitFrames} onChange={(e) => setOrbitFrames(Number(e.target.value))}>
                    <option value={32}>32 · faster</option>
                    <option value={48}>48 · balanced</option>
                    <option value={64}>64</option>
                    <option value={96}>96 · most detail</option>
                  </select>
                </div>
                <div className="field-group" style={{ flex: 1 }}>
                  <label htmlFor="orbit-iters">Training</label>
                  <select id="orbit-iters" value={orbitIters} onChange={(e) => setOrbitIters(Number(e.target.value))}>
                    <option value={3000}>3000 steps</option>
                    <option value={5000}>5000 steps</option>
                    <option value={8000}>8000 steps</option>
                  </select>
                </div>
                <div className="field-group" style={{ flex: 1 }}>
                  <label htmlFor="orbit-res">Resolution</label>
                  <select id="orbit-res" value={orbitRes} onChange={(e) => setOrbitRes(Number(e.target.value))}>
                    <option value={768}>768 px</option>
                    <option value={960}>960 px</option>
                    <option value={1280}>1280 px</option>
                  </select>
                </div>
              </div>
              <div className="field-row">
                <div className="field-group" style={{ flex: 1 }}>
                  <label htmlFor="orbit-start">Start (s)</label>
                  <input
                    id="orbit-start"
                    type="number"
                    min={0}
                    step={0.1}
                    value={videoStart}
                    onChange={(e) => setVideoStart(Math.max(0, Number(e.target.value) || 0))}
                  />
                </div>
                <div className="field-group" style={{ flex: 1 }}>
                  <label htmlFor="orbit-duration">Length (s, max {ORBIT_MAX_S})</label>
                  <input
                    id="orbit-duration"
                    type="number"
                    min={1}
                    max={ORBIT_MAX_S}
                    step={0.5}
                    value={videoDuration}
                    onChange={(e) =>
                      setVideoDuration(Math.min(ORBIT_MAX_S, Math.max(1, Number(e.target.value) || 1)))
                    }
                  />
                </div>
              </div>
              <label className="check-row">
                <input type="checkbox" checked={subjectOnly} onChange={(e) => setSubjectOnly(e.target.checked)} />
                <span>Subject only (cut out the background)</span>
              </label>
              {clipLength !== null && <div className="field-hint">Clip is {clipLength.toFixed(1)}s.</div>}
              {!activeBackendObj?.available && activeBackendObj?.reason && (
                <div className="backend-reason">{activeBackendObj.reason}</div>
              )}
            </>
          ) : (
          <>
          <p className="field-hint">
            Every frame becomes a 3D splat (Apple SHARP). Look around within ~30° of the
            original camera; the back of the subject is not reconstructed.
          </p>
          <div className="field-row">
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="video-fps">Frame Rate</label>
              <select id="video-fps" value={videoFps} onChange={(e) => setVideoFps(Number(e.target.value))}>
                <option value={12}>12 fps</option>
                <option value={24}>24 fps</option>
                <option value={30}>30 fps</option>
              </select>
            </div>
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="video-density">Density</label>
              <select
                id="video-density"
                value={videoDensity}
                onChange={(e) => setVideoDensity(e.target.value as VideoDensity)}
              >
                {(Object.keys(DENSITY_INFO) as Exclude<VideoDensity, "custom">[]).map((k) => (
                  <option key={k} value={k}>
                    {DENSITY_INFO[k].label} · {Math.round(DENSITY_INFO[k].splats / 1000)}k splats
                  </option>
                ))}
                <option value="custom">Custom…</option>
              </select>
            </div>
            {videoDensity === "custom" && (
              <div className="field-group" style={{ flex: 1 }}>
                <label htmlFor="video-splats">Splats / frame (k)</label>
                <input
                  id="video-splats"
                  type="number"
                  min={20}
                  max={Math.floor(MAX_SPLATS_PER_FRAME / 1000)}
                  step={10}
                  value={Math.round(targetSplats / 1000)}
                  onChange={(e) =>
                    setTargetSplats(
                      Math.min(MAX_SPLATS_PER_FRAME, Math.max(20_000, (Number(e.target.value) || 0) * 1000))
                    )
                  }
                />
              </div>
            )}
          </div>
          <div className="field-row">
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="video-start">Start (s)</label>
              <input
                id="video-start"
                type="number"
                min={0}
                step={0.1}
                value={videoStart}
                onChange={(e) => setVideoStart(Math.max(0, Number(e.target.value) || 0))}
              />
            </div>
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="video-duration">Length (s, max {MAX_VIDEO_S})</label>
              <input
                id="video-duration"
                type="number"
                min={0.5}
                max={MAX_VIDEO_S}
                step={0.5}
                value={videoDuration}
                onChange={(e) =>
                  setVideoDuration(Math.min(MAX_VIDEO_S, Math.max(0.5, Number(e.target.value) || 1)))
                }
              />
            </div>
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="video-focal">Lens (35mm eq.)</label>
              <input
                id="video-focal"
                type="number"
                min={10}
                max={200}
                value={videoFocal}
                onChange={(e) => setVideoFocal(Number(e.target.value) || 28)}
              />
            </div>
          </div>
          <div className="field-hint">
            {videoFrames} frames · {Math.round(splatsPerFrame / 1000)}k splats each · ~
            {videoMB.toFixed(0)} MB to stream · ~{videoMinutes.toFixed(1)} min on a 4070 SUPER
            {clipLength !== null && ` · clip is ${clipLength.toFixed(1)}s`}. Phone main
            cameras are ~24–28mm.
          </div>
          {videoMB > 1500 && (
            <div className="backend-reason">
              ~{(videoMB / 1000).toFixed(1)} GB: the player keeps every frame in memory, which may
              be too much for a browser tab (the Quest manages roughly 0.5–1 GB). Fewer splats, a
              lower frame rate or a shorter clip will help.
            </div>
          )}
          <label className="check-row">
            <input type="checkbox" checked={bgFill} onChange={(e) => setBgFill(e.target.checked)} />
            <span>Build one 3D scene from all frames (fills behind people; fixed or moving camera)</span>
          </label>
          <label className="check-row">
            <input type="checkbox" checked={cleanEdges} onChange={(e) => setCleanEdges(e.target.checked)} />
            <span>Clean depth edges (remove stretched “rubber sheet” splats)</span>
          </label>
          <label className="check-row">
            <input type="checkbox" checked={stableDepth} onChange={(e) => setStableDepth(e.target.checked)} />
            <span>Steady depth over time (Video Depth Anything)</span>
          </label>
          <p className="field-hint">
            Fixed camera: a clean background plate is built from what each frame shows behind
            moving people. Moving camera: the cameras are recovered and everything that stays
            still is fused into one 3D scene from every filmed angle (so you can pause and look
            around it), with only the moving people per frame. Moving shots take a few extra
            minutes (camera tracking + training).
          </p>
          {!activeBackendObj?.available && activeBackendObj?.reason && (
            <div className="backend-reason">{activeBackendObj.reason}</div>
          )}
          </>
          )}
        </div>
      ) : (
        <>
      <div className="section-label" style={{ marginTop: 14 }}>
        2. 3DGS Model
      </div>

      <div className="backend-list">
        {backends.filter((b) => b.input_type !== "video").map((b) => {
          const isSelected = b.id === selectedBackend;
          return (
            <button
              key={b.id}
              type="button"
              className={`backend-card ${isSelected ? "selected" : ""} ${!b.available ? "unavailable" : ""}`}
              onClick={() => onSelectBackend(b.id)}
              title={b.reason || b.description}
            >
              <div className="backend-card-top">
                <span className="backend-name">{b.name}</span>
                <span className={`status-pill ${b.available ? "ok" : "off"}`}>
                  {b.available ? (
                    <>
                      <CheckCircle2 size={11} /> Ready
                    </>
                  ) : (
                    <>
                      <AlertCircle size={11} /> Profile Off
                    </>
                  )}
                </span>
              </div>
              <p className="backend-desc">{b.description}</p>
              <div className="backend-meta">
                <Cpu size={11} />
                <span>
                  {b.recommended_vram_gb > 0
                    ? `~${b.recommended_vram_gb} GB VRAM`
                    : "CPU / 0 GB VRAM"}
                </span>
                <span>·</span>
                <span className="capitalize">{b.scene_type}</span>
              </div>
              {!b.available && b.reason && (
                <div className="backend-reason">{b.reason}</div>
              )}
            </button>
          );
        })}
      </div>

      {selectedBackend === "sharp" && (
        <div className="extra-options">
          <label className="check-row">
            <input
              type="checkbox"
              checked={extendedParallax}
              onChange={(e) => setExtendedParallax(e.target.checked)}
            />
            <span>Extended parallax (fill what the photo can't see)</span>
          </label>
          <p className="field-hint">
            Keeps SHARP's sharp splat for everything in the photo and adds generated content
            only where it has gaps: behind people and objects, and past the frame edges.
          </p>
          {extendedParallax && (
            <div className="field-group">
              <label htmlFor="parallax-method">Fill with</label>
              <select
                id="parallax-method"
                value={parallaxMethod}
                onChange={(e) => setParallaxMethod(e.target.value)}
              >
                <option value="flashworld">FlashWorld · consistent from every angle (recommended)</option>
                <option value="anypaint">MOSS AnyPaint · 4 separately inpainted views</option>
              </select>
              <p className="field-hint">
                {parallaxMethod === "flashworld"
                  ? "About 4 minutes on a 3090; uses both GPUs when free. First use downloads ~50 GB."
                  : "About a minute on a 3090; first use downloads ~30 GB and needs a ~20 GB GPU."}
              </p>
            </div>
          )}
          {extendedParallax && (
            <div className="field-group">
              <label htmlFor="parallax-select">Look-around range</label>
              <select
                id="parallax-select"
                value={parallaxStrength}
                onChange={(e) => setParallaxStrength(e.target.value)}
              >
                <option value="subtle">Subtle · ±{parallaxMethod === "flashworld" ? 15 : 10}°</option>
                <option value="standard">Standard · ±{parallaxMethod === "flashworld" ? 25 : 15}°</option>
                <option value="wide">Wide · ±{parallaxMethod === "flashworld" ? 35 : 22}°</option>
              </select>
            </div>
          )}
        </div>
      )}

      {selectedBackend === "flashworld" && (
        <div className="extra-options">
          <div className="field-group">
            <label htmlFor="fw-range-select">Look-around range</label>
            <select
              id="fw-range-select"
              value={parallaxStrength}
              onChange={(e) => setParallaxStrength(e.target.value)}
            >
              <option value="subtle">Subtle · ±15°</option>
              <option value="standard">Standard · ±25°</option>
              <option value="wide">Wide · ±35°</option>
            </select>
          </div>
          <p className="field-hint">
            Generates the whole scene, including what's hidden behind people and past the
            edges, in one consistent pass. First use downloads ~35 GB and needs ~45 GB of
            system RAM while loading; uses a full 24 GB GPU.
          </p>
        </div>
      )}

      {selectedBackend === "seva_orbit" && (
        <div className="extra-options">
          <div className="field-group">
            <label htmlFor="quality-select">Quality</label>
            <select
              id="quality-select"
              value={quality}
              onChange={(e) => applyPreset(e.target.value as QualityPreset)}
            >
              <option value="fast">Fast · 2 rings × 10 views, 1 SEVA pass</option>
              <option value="balanced">Balanced · 2 rings × 16 views</option>
              <option value="high">High · 3 rings × 21 views, 50 steps</option>
              <option value="custom">Custom</option>
            </select>
          </div>
          <label className="check-row">
            <input
              type="checkbox"
              checked={subjectOnly}
              onChange={(e) => setSubjectOnly(e.target.checked)}
            />
            <span>Subject only (cut out the background)</span>
          </label>
          <p className="field-hint">
            Orbits just the person or object. The photo's background can't be rebuilt from
            other angles and is the main source of floaters and dark halos.
          </p>
          {subjectOnly && (
            <label className="check-row">
              <input
                type="checkbox"
                checked={backdrop}
                onChange={(e) => setBackdrop(e.target.checked)}
              />
              <span>Keep the photo's background as a flat backdrop</span>
            </label>
          )}
          <div className="field-row">
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="rings-select">Orbit Rings</label>
              <select
                id="rings-select"
                value={orbitRings}
                onChange={(e) => setCustom(setOrbitRings, Number(e.target.value))}
              >
                <option value={1}>1 · eye level</option>
                <option value={2}>2 · + 28° above</option>
                <option value={3}>3 · + 12° below</option>
              </select>
            </div>
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="frames-select">Views per Ring</label>
              <select
                id="frames-select"
                value={numFrames}
                onChange={(e) => setCustom(setNumFrames, Number(e.target.value))}
              >
                <option value={10}>10</option>
                <option value={16}>16</option>
                <option value={21}>21</option>
                <option value={32}>32</option>
              </select>
            </div>
          </div>
          <div className="field-row">
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="seva-steps-select">SEVA Steps</label>
              <select
                id="seva-steps-select"
                value={sevaSteps}
                onChange={(e) => setCustom(setSevaSteps, Number(e.target.value))}
              >
                <option value={20}>20</option>
                <option value={25}>25</option>
                <option value={30}>30</option>
                <option value={50}>50 (SEVA default)</option>
              </select>
            </div>
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="iters-select">gsplat Steps</label>
              <select
                id="iters-select"
                value={iterations}
                onChange={(e) => setCustom(setIterations, Number(e.target.value))}
              >
                <option value={2000}>2000</option>
                <option value={3000}>3000</option>
                <option value={4500}>4500</option>
              </select>
            </div>
          </div>
          <div className="field-hint">
            {sevaViews} generated views ·{" "}
            {sevaBatches === 1
              ? "1 SEVA batch (single pass, fastest)"
              : `~${sevaBatches} SEVA batches (two passes)`}{" "}
            × {sevaSteps} steps. SEVA time ≈ batches × steps.
          </div>
          <div className="field-group">
            <label htmlFor="seed-seva-input">Random Seed</label>
            <input
              id="seed-seva-input"
              type="number"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value) || 23)}
            />
          </div>
        </div>
      )}

        </>
      )}

      {gpus.length > 1 && (
        <div className="field-group" style={{ marginTop: 10 }}>
          <label htmlFor="gpu-select">Target GPU</label>
          <select
            id="gpu-select"
            value={gpuIndex}
            onChange={(e) => setGpuIndex(Number(e.target.value))}
          >
            <option value={-1}>Auto (least busy GPU)</option>
            {gpus.map((g) => (
              <option key={g.index} value={g.index}>
                GPU {g.index}: {g.name} ({(g.total_vram_mb / 1024).toFixed(0)} GB)
              </option>
            ))}
          </select>
        </div>
      )}

      {!videoMode && (
      <div className="vlm-card">
        <div className="vlm-card-top">
          <label className="vlm-toggle">
            <input
              type="checkbox"
              checked={Boolean(vlm?.configured && useVlm)}
              disabled={!vlm?.configured}
              onChange={(e) => setUseVlm(e.target.checked)}
            />
            <span>VLM Director (llama-swap)</span>
          </label>
          <span className={`status-pill ${vlm?.configured ? "ok" : "off"}`}>
            {vlm?.configured ? "Connected" : "Unconfigured"}
          </span>
        </div>

        {!vlm?.configured ? (
          <div className="vlm-hint">
            Set <code>SPLATTER_VLM_API_URL</code> in Unraid template to enable VLM
            overlay lifting &amp; SEVA frame critique.
          </div>
        ) : (
          useVlm && (
            <div className="vlm-options">
              {vlm.available_models.length > 0 ? (
                <div className="field-group" style={{ marginTop: 6 }}>
                  <label htmlFor="vlm-model-select">Vision-LLM Model</label>
                  <select
                    id="vlm-model-select"
                    value={vlmModel}
                    onChange={(e) => setVlmModel(e.target.value)}
                  >
                    {vlm.available_models.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </div>
              ) : (
                <div className="field-group" style={{ marginTop: 6 }}>
                  <label htmlFor="vlm-model-input">Vision-LLM Model Alias</label>
                  <input
                    id="vlm-model-input"
                    type="text"
                    value={vlmModel}
                    onChange={(e) => setVlmModel(e.target.value)}
                    placeholder="e.g. qwen2.5-vl-7b"
                  />
                </div>
              )}

              <div className="field-group">
                <label htmlFor="overlay-mode">Date stamps &amp; text overlays</label>
                <select
                  id="overlay-mode"
                  value={overlayMode}
                  onChange={(e) => setOverlayMode(e.target.value)}
                >
                  <option value="remove">Remove (paint them out)</option>
                  <option value="float">Float them in front of the scene</option>
                  <option value="keep">Leave as is</option>
                  <option value="auto">Let the Vision-LLM decide</option>
                </select>
              </div>

              {selectedBackend === "seva_orbit" && (
                <label className="check-row">
                  <input
                    type="checkbox"
                    checked={vlmCritique}
                    onChange={(e) => setVlmCritique(e.target.checked)}
                  />
                  <span>Critique &amp; filter SEVA orbit frames before gsplat</span>
                </label>
              )}

            </div>
          )
        )}
      </div>

      )}

      <button type="submit" className="primary-btn" disabled={!canGenerate}>
        {isSubmitting ? (
          <>
            <Loader2 size={16} className="spin" />
            <span>Submitting...</span>
          </>
        ) : (
          <>
            {isRetry ? <RotateCcw size={16} /> : <Sparkles size={16} />}
            <span>
              {isRetry
                ? "Retry with These Settings"
                : videoMode
                  ? "Generate 3D Video"
                  : "Generate 3D Splat"}
            </span>
          </>
        )}
      </button>
    </form>
  );
};
