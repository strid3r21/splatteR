import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Bot,
  Box,
  ChevronLeft,
  ChevronRight,
  Cpu,
  FileUp,
  Lock,
  LogOut,
  Activity,
  Server,
  PanelLeftClose,
  PanelLeftOpen,
  Shield,
  User as UserIcon,
} from "lucide-react";
import {
  cancelScene,
  deleteScene,
  updateScene,
  type ScenePatch,
  fetchMe,
  fetchScene,
  fetchScenes,
  fetchSystemInfo,
  generateScene,
  generateVideoScene,
  importPlyFile,
  logout,
  retryScene,
} from "./api";
import { AdminUsersModal } from "./components/AdminUsersModal";
import { GpuSettingsModal } from "./components/GpuSettingsModal";
import { McpKeysModal } from "./components/McpKeysModal";
import { GalleryPanel } from "./components/GalleryPanel";
import { LoginScreen } from "./components/LoginScreen";
import { LockScreen, PinSettingsModal } from "./components/AppLock";
import { lockApplies, pauseMedia, watchForLeaving } from "./appLock";
import { SplatViewer } from "./components/SplatViewer";
import { SplatEditor } from "./components/SplatEditor";
import { CompareViewer } from "./components/CompareViewer";
import { SystemMonitor } from "./components/SystemMonitor";
import { GalleryModal } from "./components/GalleryModal";
import { UploadPanel, type GenerateOptions } from "./components/UploadPanel";
import { VideoSplatPlayer } from "./components/VideoSplatPlayer";
import type { SceneRecord, SystemInfo, UserInfo } from "./types";

export const App: React.FC = () => {
  const [authChecked, setAuthChecked] = useState(false);
  const [user, setUser] = useState<UserInfo | null>(null);
  const [showUsersModal, setShowUsersModal] = useState(false);
  const [showGpuModal, setShowGpuModal] = useState(false);
  const [showGallery, setShowGallery] = useState(false);
  // App lock: hide everything until the user's PIN is entered (phones / headsets)
  const [locked, setLocked] = useState(false);
  const [showPinModal, setShowPinModal] = useState(false);
  const [showMcpModal, setShowMcpModal] = useState(false);
  // "?scene=<id>" (links the MCP server gives agents): open that scene once it's loaded
  const pendingSceneRef = useRef<string | null>(new URLSearchParams(window.location.search).get("scene"));
  // Draggable sidebar width (remembered per browser)
  const SIDEBAR_DEFAULT = 360;
  const [sidebarWidth, setSidebarWidth] = useState<number>(() => {
    const saved = Number(localStorage.getItem("splatter.sidebarWidth"));
    return Number.isFinite(saved) && saved >= 280 ? saved : SIDEBAR_DEFAULT;
  });
  const startSidebarResize = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    const handle = e.currentTarget;
    handle.setPointerCapture(e.pointerId);
    const startX = e.clientX;
    const startW = sidebarWidth;
    let raf = 0;
    let width = startW;
    const onMove = (ev: PointerEvent) => {
      width = Math.round(Math.max(280, Math.min(window.innerWidth * 0.7, startW + ev.clientX - startX)));
      setSidebarWidth(width);
      cancelAnimationFrame(raf);
      // the 3D viewers only re-measure on window resize
      raf = requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
    };
    const onUp = () => {
      handle.removeEventListener("pointermove", onMove);
      handle.removeEventListener("pointerup", onUp);
      handle.removeEventListener("pointercancel", onUp);
      localStorage.setItem("splatter.sidebarWidth", String(width));
      window.dispatchEvent(new Event("resize"));
    };
    handle.addEventListener("pointermove", onMove);
    handle.addEventListener("pointerup", onUp);
    handle.addEventListener("pointercancel", onUp);
  };
  const resetSidebarWidth = () => {
    setSidebarWidth(SIDEBAR_DEFAULT);
    localStorage.setItem("splatter.sidebarWidth", String(SIDEBAR_DEFAULT));
    requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
  };
  const [showMonitor, setShowMonitor] = useState(() => localStorage.getItem("splatter.monitor") === "1");
  const toggleMonitor = (on: boolean) => {
    setShowMonitor(on);
    localStorage.setItem("splatter.monitor", on ? "1" : "0");
  };

  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [selectedBackend, setSelectedBackend] = useState<string>("sharp");
  const [scenes, setScenes] = useState<SceneRecord[]>([]);
  const [selectedSceneId, setSelectedSceneId] = useState<string | null>(null);
  // Where the open scene came from: the arrows step through that list, and closing the
  // viewer (× or the Android back button) goes back there, scrolled to the scene.
  const [browse, setBrowse] = useState<{ ids: string[]; from: "modal" | "drawer" } | null>(null);
  const [galleryFocusId, setGalleryFocusId] = useState<string | null>(null);
  // Up to two completed splat scenes picked for the side-by-side compare view
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const toggleCompare = (scene: SceneRecord) =>
    setCompareIds((ids) => {
      const next = ids.includes(scene.id) ? ids.filter((i) => i !== scene.id) : [...ids, scene.id].slice(-2);
      if (next.length === 2) closeDrawerOnMobile();
      return next;
    });
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [retrySource, setRetrySource] = useState<SceneRecord | null>(null);
  // Scene open in the splat editor (erase / combine), if any
  const [editingId, setEditingId] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  // Phones: the sidebar becomes a slide-over drawer above the viewer
  const MOBILE_QUERY = "(max-width: 768px)";
  const [isMobile, setIsMobile] = useState(() => window.matchMedia(MOBILE_QUERY).matches);
  useEffect(() => {
    const mq = window.matchMedia(MOBILE_QUERY);
    const onChange = () => setIsMobile(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const closeDrawerOnMobile = () => {
    if (window.matchMedia(MOBILE_QUERY).matches) setSidebarOpen(false);
  };
  const plyInputRef = useRef<HTMLInputElement | null>(null);

  // Check session on load
  useEffect(() => {
    void (async () => {
      try {
        const me = await fetchMe();
        // a returning session starts locked; a fresh password sign-in doesn't
        if (me?.pin_enabled && lockApplies()) setLocked(true);
        setUser(me);
      } catch {
        setUser(null);
      } finally {
        setAuthChecked(true);
      }
    })();
  }, []);

  const pinLock = Boolean(user?.pin_enabled && lockApplies());
  useEffect(() => {
    const app = (window as any).SplatterApp;
    app?.setPrivate?.(pinLock);
    if (!pinLock) {
      setLocked(false);
      return;
    }
    return watchForLeaving(() => {
      pauseMedia();
      setLocked(true);
    });
  }, [pinLock]);

  const loadWorkspace = useCallback(async () => {
    try {
      // the gallery doesn't need system info: show it even if that request fails
      const [sysRes, listRes] = await Promise.allSettled([fetchSystemInfo(), fetchScenes()]);
      if (listRes.status === "fulfilled") setScenes(listRes.value);
      if (sysRes.status === "fulfilled") {
        setSystem(sysRes.value);
        setSelectedBackend(sysRes.value.default_backend);
      }
      const failed = [sysRes, listRes].find((r) => r.status === "rejected") as PromiseRejectedResult | undefined;
      if (failed) throw failed.reason;
      // Nothing is loaded until a scene is picked (big splats take a while on phones)
      setSelectedSceneId(null);
    } catch (err: any) {
      setErrorBanner(err?.message || "Failed to connect to splatteR backend.");
    }
  }, []);

  useEffect(() => {
    if (user) {
      void loadWorkspace();
    } else {
      setScenes([]);
      setSelectedSceneId(null);
      setSystem(null);
    }
  }, [user, loadWorkspace]);

  // Poll any queued or running jobs until finished
  useEffect(() => {
    if (!user) return;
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
  }, [scenes, user]);

  const settingsFrom = (opts: GenerateOptions) => ({
    backend: selectedBackend,
    name: opts.name,
    prompt: opts.prompt,
    seed: opts.seed,
    gpu: opts.gpu,
    useVlm: opts.useVlm,
    vlmModel: opts.vlmModel,
    floatOverlays: opts.floatOverlays,
    extendedParallax: opts.extendedParallax,
    parallaxStrength: opts.parallaxStrength,
    overlayMode: opts.overlayMode,
    keepIntermediates: opts.keepIntermediates,
  });

  const submitScene = async (create: () => Promise<SceneRecord>, failMsg: string) => {
    setErrorBanner(null);
    setIsSubmitting(true);
    try {
      const created = await create();
      setScenes((prev) => [created, ...prev]);
      setSelectedSceneId(created.id);
      setRetrySource(null);
      closeDrawerOnMobile(); // show the progress card
    } catch (err: any) {
      setErrorBanner(err?.message || failMsg);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleGenerate = async (opts: GenerateOptions) => {
    if (!opts.file) return;
    const file = opts.file;
    if (opts.isVideo) {
      await submitScene(
        () => generateVideoScene(file, { ...opts.video, name: opts.name, gpu: opts.gpu }, opts.mediaPath),
        "Failed to start 3D video generation."
      );
      return;
    }
    await submitScene(
      () => generateScene({ ...settingsFrom(opts), file, mediaPath: opts.mediaPath }),
      "Failed to start generation."
    );
  };

  const handleRetry = async (sourceId: string, opts: GenerateOptions) => {
    await submitScene(
      () =>
        retryScene(sourceId, {
          ...settingsFrom(opts),
          video: opts.isVideo ? { ...opts.video, gpu: opts.gpu } : undefined,
        }),
      "Failed to start retry."
    );
  };

  const handleCancel = async (sceneId: string) => {
    try {
      const updated = await cancelScene(sceneId);
      setScenes((prev) => prev.map((s) => (s.id === updated.id ? updated : s)));
    } catch (err: any) {
      setErrorBanner(err?.message || "Failed to cancel scene.");
    }
  };

  const handleStartRetry = (scene: SceneRecord) => {
    setRetrySource(scene);
    setSidebarOpen(true);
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

  /** starting view / pivot from the viewer: not optimistic, the server builds the camera */
  const handleSaveView = async (sceneId: string, patch: ScenePatch) => {
    const updated = await updateScene(sceneId, patch);
    setScenes((prev) => prev.map((s) => (s.id === updated.id ? updated : s)));
  };

  const handleUpdateScene = async (sceneId: string, patch: { name?: string; favorite?: boolean }) => {
    // optimistic: the star/name changes immediately
    setScenes((prev) => prev.map((s) => (s.id === sceneId ? { ...s, ...patch } : s)));
    try {
      const updated = await updateScene(sceneId, patch);
      setScenes((prev) => prev.map((s) => (s.id === updated.id ? updated : s)));
    } catch (err: any) {
      setErrorBanner(err?.message || "Failed to update scene.");
    }
  };

  const handleDeleteMany = async (ids: string[]) => {
    const removed: string[] = [];
    for (const id of ids) {
      try {
        await deleteScene(id);
        removed.push(id);
      } catch (err: any) {
        setErrorBanner(err?.message || "Failed to delete scene.");
      }
    }
    setCompareIds((prev) => prev.filter((i) => !removed.includes(i)));
    setScenes((prev) => {
      const next = prev.filter((s) => !removed.includes(s.id));
      if (selectedSceneId && removed.includes(selectedSceneId)) setSelectedSceneId(null);
      return next;
    });
  };

  const handleDelete = async (sceneId: string) => {
    try {
      await deleteScene(sceneId);
      setScenes((prev) => {
        const next = prev.filter((s) => s.id !== sceneId);
        if (selectedSceneId === sceneId) {
          setSelectedSceneId(null);
        }
        return next;
      });
    } catch (err: any) {
      setErrorBanner(err?.message || "Failed to delete scene.");
    }
  };

  /** Open a scene for viewing, remembering the list it was picked from. */
  const openScene = (id: string, from: "modal" | "drawer", ids: string[]) => {
    const wasOpen = selectedSceneId !== null;
    setSelectedSceneId(id);
    setBrowse({ ids, from });
    setEditingId(null);
    if (compareScenes) setCompareIds([]);
    // one history entry per viewing session: Back closes the viewer
    if (!wasOpen || !window.history.state?.splatScene) window.history.pushState({ splatScene: id }, "");
    else window.history.replaceState({ splatScene: id }, "");
  };

  useEffect(() => {
    const id = pendingSceneRef.current;
    if (!id || !scenes.some((s) => s.id === id)) return;
    pendingSceneRef.current = null;
    window.history.replaceState(window.history.state, "", window.location.pathname);
    openScene(id, "drawer", scenes.map((s) => s.id));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scenes]);

  /** Close the viewer and return to where the scene was picked, scrolled to it. */
  const selectedIdRef = useRef<string | null>(null);
  selectedIdRef.current = selectedSceneId;
  const closeViewer = useCallback(() => {
    const id = selectedIdRef.current;
    if (!id) return;
    setSelectedSceneId(null);
    setGalleryFocusId(id);
    if (browse?.from === "modal") setShowGallery(true);
    else if (browse?.from === "drawer" && window.matchMedia("(max-width: 768px)").matches) setSidebarOpen(true);
  }, [browse]);

  // the × buttons: leave through history so Back and × behave the same
  const requestCloseViewer = () => {
    if (window.history.state?.splatScene) window.history.back();
    else closeViewer();
  };

  useEffect(() => {
    const onPop = () => closeViewer();
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [closeViewer]);

  // scroll the sidebar's list to the scene we came back from
  useEffect(() => {
    if (!galleryFocusId || showGallery) return;
    const t = window.setTimeout(() => {
      document.querySelector(`[data-scene-id="${galleryFocusId}"]`)?.scrollIntoView({ block: "center" });
    }, 50);
    return () => window.clearTimeout(t);
  }, [galleryFocusId, showGallery, sidebarOpen]);

  /** Next / previous scene in the list it was opened from (finished ones only). */
  const stepScene = (dir: 1 | -1) => {
    if (!browse || !selectedSceneId) return;
    const ok = (id: string) => {
      const s = scenes.find((x) => x.id === id);
      return Boolean(s && s.status === "completed" && (s.ply_url || s.video_url));
    };
    const list = browse.ids.filter((id) => ok(id) || id === selectedSceneId);
    const i = list.indexOf(selectedSceneId);
    if (i < 0 || list.length < 2) return;
    const next = list[(i + dir + list.length) % list.length];
    setSelectedSceneId(next);
    setEditingId(null);
    window.history.replaceState({ splatScene: next }, "");
  };

  const handleLogout = async () => {
    await logout();
    setUser(null);
    setLocked(false);
    setShowUsersModal(false);
    setShowPinModal(false);
  };

  if (!authChecked) {
    return <div className="login-shell" />;
  }

  if (!user) {
    return <LoginScreen onSuccess={(u) => setUser(u)} />;
  }

  const selectedScene = scenes.find((s) => s.id === selectedSceneId) ?? null;
  const editingScene = scenes.find((s) => s.id === editingId && s.status === "completed" && s.ply_url) ?? null;
  const comparePair = compareIds
    .map((id) => scenes.find((s) => s.id === id))
    .filter((s): s is SceneRecord => Boolean(s && s.status === "completed" && s.ply_url));
  const compareScenes =
    comparePair.length === 2 ? ([comparePair[0], comparePair[1]] as [SceneRecord, SceneRecord]) : null;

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
    <>
    {locked && (
      <LockScreen username={user.username} onUnlock={() => setLocked(false)} onSignOut={() => void handleLogout()} />
    )}
    <div className={`app-root ${locked ? "app-locked" : ""}`} aria-hidden={locked || undefined}>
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

          <button
            className={`secondary-btn ${showMonitor ? "active" : ""}`}
            onClick={() => toggleMonitor(!showMonitor)}
            title="Show/hide live GPU, CPU, RAM and disk usage"
          >
            <Activity size={14} />
            <span>Monitor</span>
          </button>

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

          {(window as any).SplatterApp && (
            <button
              className="secondary-btn"
              onClick={() => (window as any).SplatterApp.changeServer()}
              title="Connect the app to a different splatteR server"
            >
              <Server size={14} />
              <span>Server</span>
            </button>
          )}

          {user.role === "admin" && (
            <button
              className="secondary-btn"
              onClick={() => setShowUsersModal(true)}
              title="Manage Users"
            >
              <Shield size={14} />
              <span>Users</span>
            </button>
          )}

          {user.role === "admin" && (
            <button className="secondary-btn" onClick={() => setShowGpuModal(true)} title="GPUs and remote GPU nodes">
              <Cpu size={14} />
              <span>GPUs</span>
            </button>
          )}

          <button
            className="secondary-btn"
            onClick={() => setShowMcpModal(true)}
            title="Let an AI agent turn images into splats for you (MCP server + your API keys)"
          >
            <Bot size={14} />
            <span>MCP</span>
          </button>

          <button
            className={`secondary-btn ${user.pin_enabled ? "active" : ""}`}
            onClick={() => setShowPinModal(true)}
            title="App lock: ask for a PIN on phones and Quest whenever splatteR is left"
          >
            <Lock size={14} />
            <span>PIN</span>
          </button>

          <div className="gpu-pill" title={`Signed in as ${user.username}`}>
            <UserIcon size={13} />
            <span>{user.username}</span>
          </div>

          <button
            className="icon-btn"
            onClick={() => void handleLogout()}
            title="Sign Out"
          >
            <LogOut size={16} />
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
          <aside className="sidebar" style={isMobile ? undefined : { width: sidebarWidth }}>
            <UploadPanel
              backends={system?.backends ?? []}
              gpus={system?.gpus ?? []}
              vlm={system?.vlm}
              selectedBackend={selectedBackend}
              onSelectBackend={setSelectedBackend}
              onGenerate={handleGenerate}
              onRetry={handleRetry}
              retrySource={retrySource}
              onClearRetry={() => setRetrySource(null)}
              isSubmitting={isSubmitting}
              mediaFolder={Boolean(system?.media_folder)}
            />
            <GalleryPanel
              scenes={scenes}
              selectedSceneId={selectedSceneId}
              onSelect={(s) => {
                // tapping the scene that's open closes it
                const closing = selectedSceneId === s.id && !compareScenes;
                if (closing) {
                  requestCloseViewer();
                  return;
                }
                openScene(s.id, "drawer", scenes.map((x) => x.id));
                closeDrawerOnMobile();
              }}
              onDelete={(id) => void handleDelete(id)}
              onCancel={(id) => void handleCancel(id)}
              onRetry={handleStartRetry}
              compareIds={compareIds}
              onToggleCompare={toggleCompare}
              onOpenAll={() => setShowGallery(true)}
              onToggleFavorite={(s) => void handleUpdateScene(s.id, { favorite: !s.favorite })}
            />
          </aside>
        )}
        {sidebarOpen && isMobile && (
          <div className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} aria-hidden />
        )}
        {sidebarOpen && !isMobile && (
          <div
            className="sidebar-resizer"
            role="separator"
            aria-orientation="vertical"
            title="Drag to resize · double-click to reset"
            onPointerDown={startSidebarResize}
            onDoubleClick={resetSidebarWidth}
          />
        )}

        <main className="viewport-area">
          {editingScene ? (
            <SplatEditor
              key={`${editingScene.id}:${editingScene.ply_url}`}
              scene={editingScene}
              scenes={scenes}
              onClose={() => setEditingId(null)}
              onSaved={(rec, replacedId) => {
                setScenes((prev) =>
                  replacedId ? prev.map((s) => (s.id === rec.id ? rec : s)) : [rec, ...prev]
                );
                setSelectedSceneId(rec.id);
                setEditingId(null);
              }}
            />
          ) : compareScenes ? (
            <CompareViewer scenes={compareScenes} onClose={() => setCompareIds([])} />
          ) : selectedScene?.kind === "video" &&
          selectedScene.status === "completed" &&
          selectedScene.video_url ? (
            <VideoSplatPlayer key={selectedScene.id} scene={selectedScene} onClose={requestCloseViewer} />
          ) : (
            <SplatViewer
              scene={selectedScene}
              onCancel={(id) => void handleCancel(id)}
              onRetry={handleStartRetry}
              onClose={requestCloseViewer}
              onSaveView={handleSaveView}
              siblings={(browse?.ids ?? []).map((id) => scenes.find((x) => x.id === id)).filter((x): x is SceneRecord => Boolean(x))}
              onEdit={(s) => {
                setEditingId(s.id);
                closeDrawerOnMobile();
              }}
            />
          )}
          {selectedScene && !editingScene && !compareScenes && browse && browse.ids.length > 1 && (
            <>
              <button type="button" className="scene-step prev" onClick={() => stepScene(-1)} title="Previous splat">
                <ChevronLeft size={26} />
              </button>
              <button type="button" className="scene-step next" onClick={() => stepScene(1)} title="Next splat">
                <ChevronRight size={26} />
              </button>
            </>
          )}
        </main>
      </div>

      {showMonitor && <SystemMonitor onClose={() => toggleMonitor(false)} />}

      {showGallery && (
        <GalleryModal
          scenes={scenes}
          backends={system?.backends ?? []}
          selectedSceneId={selectedSceneId}
          compareIds={compareIds}
          onClose={() => setShowGallery(false)}
          focusId={galleryFocusId}
          onOpen={(s, ids) => {
            openScene(s.id, "modal", ids);
            setShowGallery(false);
            closeDrawerOnMobile();
          }}
          onToggleCompare={(s) => {
            const willHaveTwo = !compareIds.includes(s.id) && compareIds.length >= 1;
            toggleCompare(s);
            if (willHaveTwo) setShowGallery(false);
          }}
          onRetry={(s) => {
            setShowGallery(false);
            handleStartRetry(s);
          }}
          onDelete={handleDeleteMany}
          onUpdate={handleUpdateScene}
        />
      )}

      {showGpuModal && (
        <GpuSettingsModal
          onClose={() => setShowGpuModal(false)}
          onChanged={() => void fetchSystemInfo().then(setSystem).catch(() => {})}
        />
      )}
      {showUsersModal && (
        <AdminUsersModal
          currentUsername={user.username}
          onClose={() => setShowUsersModal(false)}
        />
      )}

      {showMcpModal && <McpKeysModal username={user.username} onClose={() => setShowMcpModal(false)} />}

      {showPinModal && (
        <PinSettingsModal user={user} onClose={() => setShowPinModal(false)} onChanged={(u) => setUser(u)} />
      )}
    </div>
    </>
  );
};

export default App;
