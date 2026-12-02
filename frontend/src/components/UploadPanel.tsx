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

export interface GenerateOptions {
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
  const [numFrames, setNumFrames] = useState(21);
  const [orbitRings, setOrbitRings] = useState(2);
  const [sevaSteps, setSevaSteps] = useState(30);
  const [iterations, setIterations] = useState(3000);
  const [gpuIndex, setGpuIndex] = useState(0);
  const [useVlm, setUseVlm] = useState(false);
  const [vlmModel, setVlmModel] = useState("");
  const [floatOverlays, setFloatOverlays] = useState(true);
  const [vlmCritique, setVlmCritique] = useState(true);
  const [dragOver, setDragOver] = useState(false);
  const [keepExtraViews, setKeepExtraViews] = useState(true);

  const retryExtraCount =
    retrySource && Array.isArray(retrySource.params?.extra_views)
      ? (retrySource.params.extra_views as unknown[]).length
      : 0;
  const isRetry = Boolean(retrySource && !file);
  const keptExtras = isRetry && keepExtraViews ? retryExtraCount : 0;
  const maxNewExtras = Math.max(0, MAX_EXTRA_PHOTOS - keptExtras);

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
    setNumFrames(num(p.num_frames, 21));
    setOrbitRings(num(p.orbit_rings, 2));
    setSevaSteps(num(p.seva_steps, 30));
    setIterations(num(p.iterations, 3000));
    setGpuIndex(num(p.gpu_index, 0));
    if (typeof p.use_vlm === "boolean") setUseVlm(p.use_vlm);
    if (typeof p.vlm_model === "string" && p.vlm_model) setVlmModel(p.vlm_model);
    if (typeof p.float_overlays === "boolean") setFloatOverlays(p.float_overlays);
    if (typeof p.vlm_critique === "boolean") setVlmCritique(p.vlm_critique);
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
    const stem = picked.name.replace(/\.[^.]+$/, "");
    setSceneName(stem);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped && dropped.type.startsWith("image/")) {
      handleFilePick(dropped);
    }
  };

  const activeBackendObj = backends.find((b) => b.id === selectedBackend);
  const canGenerate = Boolean(
    (file || isRetry) && activeBackendObj?.available && !isSubmitting
  );

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!canGenerate) return;
    const opts: GenerateOptions = {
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
      floatOverlays,
      vlmCritique,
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
          accept="image/png,image/jpeg,image/webp"
          hidden
          onChange={(e) => handleFilePick(e.target.files?.[0])}
        />

        {shownPreview ? (
          <div className="dropzone-preview">
            <img src={shownPreview} alt="Selected preview" />
            <div className="dropzone-preview-overlay">
              {isRetry ? "Drop a new image to start a fresh scene" : "Click or drop to replace"}
            </div>
          </div>
        ) : (
          <div className="dropzone-empty">
            <Upload size={24} className="accent-icon" />
            <span className="dropzone-title">Drop an image or click to browse</span>
            <span className="dropzone-sub">PNG, JPG, or WEBP</span>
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

      <div className="section-label" style={{ marginTop: 14 }}>
        2. 3DGS Model
      </div>

      <div className="backend-list">
        {backends.map((b) => {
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

      {selectedBackend === "seva_orbit" && (
        <div className="extra-options">
          <div className="field-row">
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="rings-select">Orbit Rings (camera heights)</label>
              <select
                id="rings-select"
                value={orbitRings}
                onChange={(e) => setOrbitRings(Number(e.target.value))}
              >
                <option value={1}>1 ring · eye level (fastest)</option>
                <option value={2}>2 rings · eye level + 28° above (recommended)</option>
                <option value={3}>3 rings · adds 12° below (slowest)</option>
              </select>
            </div>
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="seva-steps-select">SEVA Steps</label>
              <select
                id="seva-steps-select"
                value={sevaSteps}
                onChange={(e) => setSevaSteps(Number(e.target.value))}
              >
                <option value={20}>20 (fastest)</option>
                <option value={30}>30 (balanced)</option>
                <option value={50}>50 (best)</option>
              </select>
            </div>
          </div>
          <div className="field-row">
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="frames-select">Frames per Ring</label>
              <select
                id="frames-select"
                value={numFrames}
                onChange={(e) => setNumFrames(Number(e.target.value))}
              >
                <option value={16}>16 (fast)</option>
                <option value={21}>21 (balanced)</option>
                <option value={32}>32 (dense)</option>
              </select>
            </div>
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="iters-select">gsplat Steps</label>
              <select
                id="iters-select"
                value={iterations}
                onChange={(e) => setIterations(Number(e.target.value))}
              >
                <option value={2000}>2000 (fast)</option>
                <option value={3000}>3000 (balanced)</option>
                <option value={4500}>4500 (high quality)</option>
              </select>
            </div>
          </div>
          <div className="field-hint">
            ~{orbitRings * numFrames} generated views. SEVA time grows with the view count.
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

      {gpus.length > 1 && (
        <div className="field-group" style={{ marginTop: 10 }}>
          <label htmlFor="gpu-select">Target GPU</label>
          <select
            id="gpu-select"
            value={gpuIndex}
            onChange={(e) => setGpuIndex(Number(e.target.value))}
          >
            {gpus.map((g) => (
              <option key={g.index} value={g.index}>
                GPU {g.index}: {g.name} ({(g.total_vram_mb / 1024).toFixed(0)} GB)
              </option>
            ))}
          </select>
        </div>
      )}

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

              <label className="check-row">
                <input
                  type="checkbox"
                  checked={floatOverlays}
                  onChange={(e) => setFloatOverlays(e.target.checked)}
                />
                <span>Float detected timestamps / 2D overlays in 3D</span>
              </label>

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

      <button type="submit" className="primary-btn" disabled={!canGenerate}>
        {isSubmitting ? (
          <>
            <Loader2 size={16} className="spin" />
            <span>Submitting...</span>
          </>
        ) : (
          <>
            {isRetry ? <RotateCcw size={16} /> : <Sparkles size={16} />}
            <span>{isRetry ? "Retry with These Settings" : "Generate 3D Splat"}</span>
          </>
        )}
      </button>
    </form>
  );
};
