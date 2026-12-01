import React, { useCallback, useEffect, useRef, useState } from "react";
import { Box, Cpu, FileUp, PanelLeftClose, PanelLeftOpen } from "lucide-react";
import {
  deleteScene,
  fetchScene,
  fetchScenes,
  fetchSystemInfo,
  generateScene,
  importPlyFile,
} from "./api";
import { GalleryPanel } from "./components/GalleryPanel";
import { SplatViewer } from "./components/SplatViewer";
import { UploadPanel, type GenerateOptions } from "./components/UploadPanel";
import type { SceneRecord, SystemInfo } from "./types";

export const App: React.FC = () => {
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [selectedBackend, setSelectedBackend] = useState<string>("sharp");
  const [scenes, setScenes] = useState<SceneRecord[]>([]);
  const [selectedSceneId, setSelectedSceneId] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const plyInputRef = useRef<HTMLInputElement | null>(null);

  const loadInitial = useCallback(async () => {
    try {
      const [sys, list] = await Promise.all([fetchSystemInfo(), fetchScenes()]);
      setSystem(sys);
      setSelectedBackend(sys.default_backend);
      setScenes(list);
      if (list.length > 0 && !selectedSceneId) {
        setSelectedSceneId(list[0].id);
      }
    } catch (err: any) {
      setErrorBanner(err?.message || "Failed to connect to splatteR backend.");
    }
  }, [selectedSceneId]);

  useEffect(() => {
    void loadInitial();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Poll any queued or running jobs until finished
  useEffect(() => {
    const pending = scenes.filter(
      (s) => s.status === "queued" || s.status === "running"
    );
    if (pending.length === 0) return;

    const timer = window.setInterval(async () => {
      try {
        const updates = await Promise.all(pending.map((s) => fetchScene(s.id)));
        setScenes((prev) =>
          prev.map((item) => updates.find((u) => u.id === item.id) ?? item)
        );
      } catch {
        // ignore transient poll errors
      }
    }, 1000);

    return () => window.clearInterval(timer);
  }, [scenes]);

  const handleGenerate = async (opts: GenerateOptions) => {
    setErrorBanner(null);
    setIsSubmitting(true);
    try {
      const created = await generateScene({
        file: opts.file,
        leftImage: opts.leftImage,
        rightImage: opts.rightImage,
        backImage: opts.backImage,
        backend: selectedBackend,
        name: opts.name,
        prompt: opts.prompt,
        seed: opts.seed,
        numFrames: opts.numFrames,
        iterations: opts.iterations,
        gpuIndex: opts.gpuIndex,
      });
      setScenes((prev) => [created, ...prev]);
      setSelectedSceneId(created.id);
    } catch (err: any) {
      setErrorBanner(err?.message || "Failed to start generation.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleImportPly = async (file: File | undefined | null) => {
    if (!file) return;
    setErrorBanner(null);
    try {
      const created = await importPlyFile(file);
      setScenes((prev) => [created, ...prev]);
      setSelectedSceneId(created.id);
    } catch (err: any) {
      setErrorBanner(err?.message || "Failed to import .ply file.");
    }
  };

  const handleDelete = async (sceneId: string) => {
    try {
      await deleteScene(sceneId);
      setScenes((prev) => {
        const next = prev.filter((s) => s.id !== sceneId);
        if (selectedSceneId === sceneId) {
          setSelectedSceneId(next[0]?.id ?? null);
        }
        return next;
      });
    } catch (err: any) {
      setErrorBanner(err?.message || "Failed to delete scene.");
    }
  };

  const selectedScene = scenes.find((s) => s.id === selectedSceneId) ?? null;

  const gpuSummary = () => {
    if (!system) return "Connecting...";
    if (system.gpus.length === 0) return "CPU Mode";
    if (system.gpus.length === 1) {
      const g = system.gpus[0];
      return `${g.name} · ${(g.total_vram_mb / 1024).toFixed(0)} GB`;
    }
    const totalGb = system.gpus.reduce((acc, g) => acc + g.total_vram_mb, 0) / 1024;
    return `${system.gpus.length}× ${system.gpus[0].name} · ${totalGb.toFixed(0)} GB`;
  };

  return (
    <div className="app-root">
      <header className="topbar">
        <div className="topbar-left">
          <button
            className="icon-btn"
            onClick={() => setSidebarOpen((v) => !v)}
            title={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
          >
            {sidebarOpen ? <PanelLeftClose size={18} /> : <PanelLeftOpen size={18} />}
          </button>
          <div className="brand">
            <Box size={20} className="accent-icon" />
            <span>splatteR</span>
          </div>
          <span className="brand-sub">Image → 3D Gaussian Splat Studio</span>
        </div>

        <div className="topbar-right">
          <div className={`gpu-pill ${system?.cuda_available ? "cuda" : ""}`}>
            <Cpu size={14} />
            <span>{gpuSummary()}</span>
          </div>

          <input
            ref={plyInputRef}
            type="file"
            accept=".ply"
            hidden
            onChange={(e) => void handleImportPly(e.target.files?.[0])}
          />
          <button
            className="secondary-btn"
            onClick={() => plyInputRef.current?.click()}
            title="Load an existing .ply Gaussian Splat file"
          >
            <FileUp size={15} />
            <span>Import .PLY</span>
          </button>
        </div>
      </header>

      {errorBanner && (
        <div className="error-banner">
          <span>{errorBanner}</span>
          <button onClick={() => setErrorBanner(null)}>×</button>
        </div>
      )}

      <div className="workspace">
        {sidebarOpen && (
          <aside className="sidebar">
            <UploadPanel
              backends={system?.backends ?? []}
              gpus={system?.gpus ?? []}
              selectedBackend={selectedBackend}
              onSelectBackend={setSelectedBackend}
              onGenerate={handleGenerate}
              isSubmitting={isSubmitting}
            />
            <GalleryPanel
              scenes={scenes}
              selectedSceneId={selectedSceneId}
              onSelect={(s) => setSelectedSceneId(s.id)}
              onDelete={(id) => void handleDelete(id)}
            />
          </aside>
        )}

        <main className="viewport-area">
          <SplatViewer scene={selectedScene} />
        </main>
      </div>
    </div>
  );
};

export default App;
