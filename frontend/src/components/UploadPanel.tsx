import React, { useEffect, useRef, useState } from "react";
import { NumberField } from "./NumberField";
import {
  AlertCircle,
  Camera,
  HardDrive,
  CheckCircle2,
  Cpu,
  Loader2,
  RotateCcw,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import { MediaBrowser, type MediaPick } from "./MediaBrowser";
import { mediaFileUrl, mediaThumbUrl } from "../api";
import { CameraScan, cameraScanSupported, SCAN_MAX_S } from "./CameraScan";
import type { BackendInfo, GpuInfo, SceneRecord, VlmStatus } from "../types";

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
  orbitBackground: "remove" | "keep" | "scene";
  cleanEdges: boolean;
  bgFill: boolean;
  stableDepth: boolean;
  videoBackground: "keep" | "remove";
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
  /** picked from the server's media folder: sent as a path, not uploaded */
  mediaPath?: string;
  name: string;
  prompt: string;
  seed: number;
  /** GPU slot id; "" = Auto */
  gpu: string;
  useVlm: boolean;
  vlmModel: string;
  floatOverlays: boolean;
  extendedParallax: boolean;
  parallaxStrength: string;
  keepIntermediates: boolean;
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
  /** the server has a media folder mounted */
  mediaFolder?: boolean;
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
  mediaFolder,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const captureInputRef = useRef<HTMLInputElement | null>(null);
  const [scanning, setScanning] = useState(false);
  const [showMedia, setShowMedia] = useState(false);
  const [mediaPick, setMediaPick] = useState<MediaPick | null>(null);
  // no live camera (plain HTTP): pick object/room, then the phone's camera app records
  const [scanChoice, setScanChoice] = useState(false);
  const scanTargetRef = useRef<"subject" | "place">("subject");

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [sceneName, setSceneName] = useState("");
  const [prompt, setPrompt] = useState("");
  const [seed, setSeed] = useState(23);
  const [gpu, setGpu] = useState("");
  const [useVlm, setUseVlm] = useState(false);
  const [vlmModel, setVlmModel] = useState("");
  const [subjectOnly, setSubjectOnly] = useState(true);
  const [extendedParallax, setExtendedParallax] = useState(true);
  const [parallaxStrength, setParallaxStrength] = useState("standard");
  const [keepIntermediates, setKeepIntermediates] = useState(false);
  const [overlayMode, setOverlayMode] = useState("remove");
  const [dragOver, setDragOver] = useState(false);
  const [videoFps, setVideoFps] = useState(24);
  const [videoStart, setVideoStart] = useState(0);
  const [videoDuration, setVideoDuration] = useState(MAX_VIDEO_S);
  const [videoDensity, setVideoDensity] = useState<VideoDensity>("standard");
  const [videoFocal, setVideoFocal] = useState(28);
  const [targetSplats, setTargetSplats] = useState(500_000);
  const [clipLength, setClipLength] = useState<number | null>(null);
  const [videoKind, setVideoKind] = useState<"3d_video" | "orbit">("orbit");
  const [orbitFrames, setOrbitFrames] = useState(64);
  const [orbitIters, setOrbitIters] = useState(8000);
  const [orbitBackground, setOrbitBackground] = useState<"remove" | "keep" | "scene">("keep");
  const [orbitRes, setOrbitRes] = useState(960);
  const [cleanEdges, setCleanEdges] = useState(true);
  const [bgFill, setBgFill] = useState(true);
  const [stableDepth, setStableDepth] = useState(true);
  const [videoBackground, setVideoBackground] = useState<"keep" | "remove">("keep");

  const isRetry = Boolean(retrySource && !file);
  const videoMode = file ? isVideoFile(file) : Boolean(isRetry && retrySource?.kind === "video");

  // Load a scene's settings into the form when "Retry" is clicked
  useEffect(() => {
    if (!retrySource) return;
    const p = retrySource.params ?? {};
    setFile(null);
    setSceneName(retrySource.name);
    setPrompt(typeof p.prompt === "string" ? p.prompt : "");
    setSeed(num(p.seed, 23));
    setGpu(
      typeof p.gpu_requested === "string" ? p.gpu_requested
        : typeof p.gpu_requested === "number" && p.gpu_requested >= 0 ? `local:${p.gpu_requested}` : ""
    );
    if (retrySource.kind === "video") {
      setVideoFps(num(p.fps, 24));
      setVideoStart(num(p.start_s, 0));
      setVideoDuration(num(p.duration_s, MAX_VIDEO_S));
      setVideoFocal(num(p.focal_35mm, 28));
      setVideoKind(retrySource.backend === "video_orbit" ? "orbit" : "3d_video");
      setOrbitFrames(num(p.orbit_frames, 64));
      setOrbitIters(num(p.iterations, 8000));
      setOrbitBackground(
        p.background === "remove" || p.background === "keep" || p.background === "scene"
          ? p.background
          : p.subject_only === false ? "scene" : "remove"
      );
      setOrbitRes(num(p.train_res, 960));
      setCleanEdges(p.clean_edges !== false);
      setBgFill(p.bg_fill !== false);
      setStableDepth(p.stable_depth !== false);
      setVideoBackground(p.video_background === "remove" ? "remove" : "keep");
      if (typeof p.target_splats === "number") setTargetSplats(p.target_splats);
      if (p.density === "light" || p.density === "standard" || p.density === "dense" || p.density === "custom") {
        setVideoDensity(p.density);
      }
      setClipLength(null);
    }
    if (typeof p.use_vlm === "boolean") setUseVlm(p.use_vlm);
    if (typeof p.vlm_model === "string" && p.vlm_model) setVlmModel(p.vlm_model);
    setSubjectOnly(typeof p.subject_only === "boolean" ? p.subject_only : true);
    // Scenes from the old standalone FlashWorld method retry as SHARP + extended parallax
    setExtendedParallax(p.extended_parallax === true || retrySource.backend === "flashworld");
    if (typeof p.parallax_strength === "string") setParallaxStrength(p.parallax_strength);
    setKeepIntermediates(p.keep_intermediates === true);
    if (typeof p.overlay_mode === "string" && p.overlay_mode) setOverlayMode(p.overlay_mode);
    else if (typeof p.float_overlays === "boolean") setOverlayMode(p.float_overlays ? "float" : "auto");
    if (backends.some((b) => b.id === retrySource.backend)) {
      onSelectBackend(retrySource.backend);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [retrySource?.id]);

  useEffect(() => {
    if (vlm?.configured) {
      // the detector is opt-in (off until ticked)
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
    setMediaPick(null);
    setFile(picked);
    if (isVideoFile(picked)) {
      setVideoStart(0);
      setVideoDuration(videoKind === "orbit" ? ORBIT_MAX_S : MAX_VIDEO_S);
      setClipLength(null);
    }
    const stem = picked.name.replace(/\.[^.]+$/, "");
    setSceneName(stem);
  };

  const handleMediaPick = (pick: MediaPick) => {
    setShowMedia(false);
    // a stand-in File keeps the photo/video logic; the server reads the real file
    handleFilePick(new File([], pick.name, { type: pick.kind === "video" ? "video/mp4" : "image/jpeg" }));
    setMediaPick(pick);
  };

  /** A walk-around recording from the phone camera -> orbit video -> one 3D scene. */
  const handleScan = (picked: File, seconds: number | null, target: "subject" | "place") => {
    setScanning(false);
    handleFilePick(picked);
    setVideoKind("orbit");
    setSubjectOnly(target === "subject");
    setVideoStart(0);
    if (seconds) {
      setClipLength(seconds);
      setVideoDuration(Math.min(ORBIT_MAX_S, Math.max(0.5, seconds)));
    }
    setSceneName(target === "subject" ? "object-scan" : "room-scan");
  };

  const startScan = () => {
    if (cameraScanSupported()) setScanning(true);
    else setScanChoice((v) => !v);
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
        orbitBackground,
        cleanEdges,
        bgFill,
        stableDepth,
        videoBackground,
      },
      file,
      mediaPath: mediaPick?.path,
      name: sceneName.trim(),
      prompt: prompt.trim(),
      seed,
      gpu,
      useVlm: Boolean(vlm?.configured && useVlm),
      vlmModel: vlmModel.trim(),
      extendedParallax: selectedBackend === "sharp" && extendedParallax,
      parallaxStrength,
      keepIntermediates: selectedBackend === "sharp" && extendedParallax && keepIntermediates,
      overlayMode,
      floatOverlays: overlayMode === "float",
    };
    if (isRetry && retrySource) {
      await onRetry(retrySource.id, opts);
    } else {
      await onGenerate(opts);
    }
  };

  const shownPreview = mediaPick
    ? mediaPick.kind === "video"
      ? mediaFileUrl(mediaPick.path)
      : mediaThumbUrl(mediaPick.path)
    : previewUrl ?? (isRetry ? retrySource?.image_url ?? null : null);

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

      <input
        ref={captureInputRef}
        type="file"
        accept="video/*"
        capture="environment"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleScan(f, null, scanTargetRef.current);
          setScanChoice(false);
          e.target.value = "";
        }}
      />
      {mediaFolder && (
        <button
          type="button"
          className="secondary-btn scan-launch"
          onClick={() => setShowMedia(true)}
          title="Pick a photo or video from the folder mounted on the server (nothing is uploaded)"
        >
          <HardDrive size={14} />
          <span>{mediaPick ? `Server folder: ${mediaPick.name}` : "Pick from server folder"}</span>
        </button>
      )}
      {showMedia && <MediaBrowser onClose={() => setShowMedia(false)} onPick={handleMediaPick} />}
      <button
        type="button"
        className="secondary-btn scan-launch"
        onClick={startScan}
        title={`Record a ${SCAN_MAX_S}-second walk-around with your camera and turn it into a 3D scene`}
      >
        <Camera size={14} />
        <span>Scan with camera</span>
      </button>
      {scanChoice && (
        <div className="scan-choice">
          <span>What are you scanning? Record a slow 15–30 s walk-around; it must stay still.</span>
          <div className="segmented">
            {(
              [
                ["subject", "Object / person"],
                ["place", "Room / place"],
              ] as const
            ).map(([t, label]) => (
              <button
                key={t}
                type="button"
                onClick={() => {
                  scanTargetRef.current = t;
                  captureInputRef.current?.click();
                }}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      )}
      {scanning && <CameraScan onClose={() => setScanning(false)} onCaptured={(f, s, t) => handleScan(f, s, t)} />}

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
          Scene Context{" "}
          {prompt.trim() && (
            <span className="mini-tag">Active</span>
          )}
        </summary>

        <div className="field-group">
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
                every frame's camera (COLMAP / GLOMAP) and trains one high-resolution splat you
                can orbit.
                Tip for MiniMax H3 FL2VA: use the photo as both the first and last frame and
                prompt something like “the camera slowly orbits 360° around them, everyone
                frozen completely still, no movement”.
              </p>
              <div className="field-row">
                <div className="field-group" style={{ flex: 1 }}>
                  <label htmlFor="orbit-frames">Frames to use</label>
                  <select id="orbit-frames" value={orbitFrames} onChange={(e) => setOrbitFrames(Number(e.target.value))}>
                    <option value={32}>32 · faster</option>
                    <option value={48}>48</option>
                    <option value={64}>64 · balanced</option>
                    <option value={96}>96 · most detail</option>
                  </select>
                </div>
                <div className="field-group" style={{ flex: 1 }}>
                  <label htmlFor="orbit-iters">Training</label>
                  <select id="orbit-iters" value={orbitIters} onChange={(e) => setOrbitIters(Number(e.target.value))}>
                    <option value={3000}>3000 steps</option>
                    <option value={5000}>5000 steps</option>
                    <option value={8000}>8000 steps</option>
                    <option value={10000}>10000 steps · sharpest</option>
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
                  <NumberField id="orbit-start" min={0} step={0.1} fallback={0} value={videoStart} onChange={setVideoStart} />
                </div>
                <div className="field-group" style={{ flex: 1 }}>
                  <label htmlFor="orbit-duration">Length (s, max {ORBIT_MAX_S})</label>
                  <NumberField
                    id="orbit-duration"
                    min={1}
                    max={ORBIT_MAX_S}
                    step={0.5}
                    fallback={1}
                    value={videoDuration}
                    onChange={setVideoDuration}
                  />
                </div>
              </div>
              <div className="field-group">
                <label htmlFor="orbit-bg">Background</label>
                <select
                  id="orbit-bg"
                  value={orbitBackground}
                  onChange={(e) => setOrbitBackground(e.target.value as "remove" | "keep" | "scene")}
                >
                  <option value="keep">Keep, as a backdrop behind the subject</option>
                  <option value="remove">Remove (subject only)</option>
                  <option value="scene">Keep, as real 3D (filmed footage of a real place)</option>
                </select>
                <div className="field-hint">
                  {{
                    keep: "The background stays, but always behind the subject: orbiting never puts it in front. Best for generated 360° videos.",
                    remove: "Only the person / object, on transparent space.",
                    scene: "Everything is reconstructed where it really is. Needs a real, consistent scene (e.g. a phone walk-around).",
                  }[orbitBackground]}
                </div>
              </div>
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
                <NumberField
                  id="video-splats"
                  min={20}
                  max={Math.floor(MAX_SPLATS_PER_FRAME / 1000)}
                  step={10}
                  fallback={20}
                  value={Math.round(targetSplats / 1000)}
                  onChange={(k) => setTargetSplats(k * 1000)}
                />
              </div>
            )}
          </div>
          <div className="field-row">
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="video-start">Start (s)</label>
              <NumberField id="video-start" min={0} step={0.1} fallback={0} value={videoStart} onChange={setVideoStart} />
            </div>
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="video-duration">Length (s, max {MAX_VIDEO_S})</label>
              <NumberField
                id="video-duration"
                min={0.5}
                max={MAX_VIDEO_S}
                step={0.5}
                fallback={1}
                value={videoDuration}
                onChange={setVideoDuration}
              />
            </div>
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="video-focal">Lens (35mm eq.)</label>
              <NumberField id="video-focal" min={10} max={200} fallback={28} value={videoFocal} onChange={setVideoFocal} />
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
          <div className="field-group">
            <label htmlFor="video-bg">Background</label>
            <select
              id="video-bg"
              value={videoBackground}
              onChange={(e) => setVideoBackground(e.target.value as "keep" | "remove")}
            >
              <option value="keep">Keep</option>
              <option value="remove">Remove (subject only)</option>
            </select>
            {videoBackground === "remove" && (
              <div className="field-hint">
                Only the person / object, cut out in every frame, on transparent space.
              </div>
            )}
          </div>
          {videoBackground === "keep" && (
          <label className="check-row">
            <input type="checkbox" checked={bgFill} onChange={(e) => setBgFill(e.target.checked)} />
            <span>Build one 3D scene from all frames (fills behind people; fixed or moving camera)</span>
          </label>
          )}
          <label className="check-row">
            <input type="checkbox" checked={cleanEdges} onChange={(e) => setCleanEdges(e.target.checked)} />
            <span>Clean depth edges (remove stretched “rubber sheet” splats)</span>
          </label>
          <label className="check-row">
            <input type="checkbox" checked={stableDepth} onChange={(e) => setStableDepth(e.target.checked)} />
            <span>Steady depth over time (Video Depth Anything)</span>
          </label>
          {videoBackground === "keep" && (
          <p className="field-hint">
            Fixed camera: a clean background plate is built from what each frame shows behind
            moving people. Moving camera: the cameras are recovered and everything that stays
            still is fused into one 3D scene from every filmed angle (so you can pause and look
            around it), with only the moving people per frame. Moving shots take a few extra
            minutes (camera tracking + training).
          </p>
          )}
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
              <label htmlFor="parallax-select">Look-around range</label>
              <select
                id="parallax-select"
                value={parallaxStrength}
                onChange={(e) => setParallaxStrength(e.target.value)}
              >
                <option value="subtle">Subtle · ±15°</option>
                <option value="standard">Standard · ±25°</option>
                <option value="wide">Wide · ±35°</option>
                <option value="xwide">Extra wide · ±45°</option>
                <option value="max">Maximum · ±60°</option>
                <option value="orbit">Full orbit · 360° (experimental)</option>
              </select>
              <p className="field-hint">
                {parallaxStrength === "orbit"
                  ? "FlashWorld circles all the way around the subject, frozen in time, with the photo as its first and " +
                    "last frame, and generates the back and the rest of the room. The front stays SHARP's; the far side " +
                    "is softer and made up, and may not work for every photo. "
                  : parallaxStrength === "xwide" || parallaxStrength === "max"
                    ? "Past ±35° more of the scene is invented, so the fill gets softer the further you turn. "
                    : ""}
                About 4 minutes on a 3090; uses both GPUs when free. First use downloads ~33 GB.
              </p>
            </div>
          )}
          {extendedParallax && (
            <label className="check-row" style={{ marginTop: 8 }}>
              <input
                type="checkbox"
                checked={keepIntermediates}
                onChange={(e) => setKeepIntermediates(e.target.checked)}
              />
              <span>Keep intermediate files (SHARP + FlashWorld outputs, ~250 MB, for tuning the merge)</span>
            </label>
          )}
        </div>
      )}

        </>
      )}

      {gpus.length > 1 && (
        <div className="field-group" style={{ marginTop: 10 }}>
          <label htmlFor="gpu-select">Target GPU</label>
          <select id="gpu-select" value={gpu} onChange={(e) => setGpu(e.target.value)}>
            <option value="">Auto (least busy GPU)</option>
            {gpus.map((g) => (
              <option key={g.id} value={g.id} disabled={g.online === false}>
                {g.node ? `${g.node}` : "Server"} · GPU {g.index}: {g.name.replace(/^NVIDIA (GeForce )?/, "")} (
                {(g.total_vram_mb / 1024).toFixed(0)} GB){g.online === false ? " · offline" : ""}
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
            date stamp / text overlay removal.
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
