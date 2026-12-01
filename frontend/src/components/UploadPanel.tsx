import React, { useEffect, useRef, useState } from "react";
import { CheckCircle2, Cpu, Loader2, Sparkles, Upload, AlertCircle } from "lucide-react";
import type { BackendInfo, GpuInfo, VlmStatus } from "../types";

export interface GenerateOptions {
  file: File;
  leftImage: File | null;
  rightImage: File | null;
  backImage: File | null;
  name: string;
  prompt: string;
  seed: number;
  numFrames: number;
  iterations: number;
  gpuIndex: number;
  useVlm: boolean;
  vlmModel: string;
  floatOverlays: boolean;
  vlmCritique: boolean;
  compositional: boolean;
}

interface UploadPanelProps {
  backends: BackendInfo[];
  gpus: GpuInfo[];
  vlm?: VlmStatus;
  selectedBackend: string;
  onSelectBackend: (id: string) => void;
  onGenerate: (opts: GenerateOptions) => Promise<void>;
  isSubmitting: boolean;
}

export const UploadPanel: React.FC<UploadPanelProps> = ({
  backends,
  gpus,
  vlm,
  selectedBackend,
  onSelectBackend,
  onGenerate,
  isSubmitting,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const leftInputRef = useRef<HTMLInputElement | null>(null);
  const rightInputRef = useRef<HTMLInputElement | null>(null);
  const backInputRef = useRef<HTMLInputElement | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [leftImage, setLeftImage] = useState<File | null>(null);
  const [rightImage, setRightImage] = useState<File | null>(null);
  const [backImage, setBackImage] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [sceneName, setSceneName] = useState("");
  const [prompt, setPrompt] = useState("");
  const [seed, setSeed] = useState(23);
  const [numFrames, setNumFrames] = useState(21);
  const [iterations, setIterations] = useState(1800);
  const [gpuIndex, setGpuIndex] = useState(0);
  const [useVlm, setUseVlm] = useState(false);
  const [vlmModel, setVlmModel] = useState("");
  const [floatOverlays, setFloatOverlays] = useState(true);
  const [vlmCritique, setVlmCritique] = useState(true);
  const [compositional, setCompositional] = useState(false);
  const [dragOver, setDragOver] = useState(false);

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
  const canGenerate = Boolean(file && activeBackendObj?.available && !isSubmitting);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file || !canGenerate) return;
    await onGenerate({
      file,
      leftImage,
      rightImage,
      backImage,
      name: sceneName.trim(),
      prompt: prompt.trim(),
      seed,
      numFrames,
      iterations,
      gpuIndex,
      useVlm: Boolean(vlm?.configured && useVlm),
      vlmModel: vlmModel.trim(),
      floatOverlays,
      vlmCritique,
      compositional,
    });
  };

  return (
    <form className="panel-section" onSubmit={handleSubmit}>
      <div className="section-label">1. Input Image</div>

      <div
        className={`dropzone ${dragOver ? "drag-over" : ""} ${previewUrl ? "has-preview" : ""}`}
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

        {previewUrl ? (
          <div className="dropzone-preview">
            <img src={previewUrl} alt="Selected preview" />
            <div className="dropzone-preview-overlay">Click or drop to replace</div>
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
          {(leftImage || rightImage || backImage || prompt.trim()) && (
            <span className="mini-tag">Active</span>
          )}
        </summary>

        <div className="ref-views-grid">
          <div className="ref-slot" onClick={() => leftInputRef.current?.click()}>
            <input
              ref={leftInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              hidden
              onChange={(e) => setLeftImage(e.target.files?.[0] ?? null)}
            />
            <span className="ref-label">Left View</span>
            <span className="ref-file">{leftImage ? leftImage.name : "+ Add"}</span>
            {leftImage && (
              <button
                type="button"
                className="ref-clear"
                onClick={(e) => {
                  e.stopPropagation();
                  setLeftImage(null);
                }}
              >
                ×
              </button>
            )}
          </div>

          <div className="ref-slot" onClick={() => rightInputRef.current?.click()}>
            <input
              ref={rightInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              hidden
              onChange={(e) => setRightImage(e.target.files?.[0] ?? null)}
            />
            <span className="ref-label">Right View</span>
            <span className="ref-file">{rightImage ? rightImage.name : "+ Add"}</span>
            {rightImage && (
              <button
                type="button"
                className="ref-clear"
                onClick={(e) => {
                  e.stopPropagation();
                  setRightImage(null);
                }}
              >
                ×
              </button>
            )}
          </div>

          <div className="ref-slot" onClick={() => backInputRef.current?.click()}>
            <input
              ref={backInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              hidden
              onChange={(e) => setBackImage(e.target.files?.[0] ?? null)}
            />
            <span className="ref-label">Back View</span>
            <span className="ref-file">{backImage ? backImage.name : "+ Add"}</span>
            {backImage && (
              <button
                type="button"
                className="ref-clear"
                onClick={(e) => {
                  e.stopPropagation();
                  setBackImage(null);
                }}
              >
                ×
              </button>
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
              <label htmlFor="frames-select">360° Orbit Frames</label>
              <select
                id="frames-select"
                value={numFrames}
                onChange={(e) => setNumFrames(Number(e.target.value))}
              >
                <option value={21}>21 frames (balanced)</option>
                <option value={32}>32 frames (dense · 3090)</option>
              </select>
            </div>
            <div className="field-group" style={{ flex: 1 }}>
              <label htmlFor="iters-select">gsplat Steps</label>
              <select
                id="iters-select"
                value={iterations}
                onChange={(e) => setIterations(Number(e.target.value))}
              >
                <option value={1200}>1200 (fast)</option>
                <option value={1800}>1800 (balanced)</option>
                <option value={2500}>2500 (high quality)</option>
              </select>
            </div>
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

      {selectedBackend === "trellis" && (
        <div className="field-group" style={{ marginTop: 10 }}>
          <label htmlFor="seed-input">Random Seed</label>
          <input
            id="seed-input"
            type="number"
            value={seed}
            onChange={(e) => setSeed(Number(e.target.value) || 1)}
          />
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
            overlay lifting, SEVA frame critique &amp; compositional 3DGS.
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

              {selectedBackend === "sharp" &&
                backends.some((b) => b.id === "trellis" && b.available) && (
                  <label className="check-row">
                    <input
                      type="checkbox"
                      checked={compositional}
                      onChange={(e) => setCompositional(e.target.checked)}
                    />
                    <span>Compositional 360° Hero (SHARP + TRELLIS)</span>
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
            <Sparkles size={16} />
            <span>Generate 3D Splat</span>
          </>
        )}
      </button>
    </form>
  );
};
