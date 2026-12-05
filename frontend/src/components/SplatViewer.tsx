import React, { useEffect, useRef, useState } from "react";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import {
  Box,
  Compass,
  Crosshair,
  Boxes,
  Download,
  Eraser,
  FileText,
  Glasses,
  Image as ImageIcon,
  Keyboard,
  Loader2,
  Maximize2,
  Rocket,
  Square,
  Minimize2,
  Orbit,
  RotateCcw,
  Sparkles,
  Zap,
} from "lucide-react";
import type { SceneRecord } from "../types";
import { requestVrSession, useVrSupport, type Vec3 } from "../xr";
import { VideoSplatPlayer } from "./VideoSplatPlayer";
import { sceneDiagnosticsUrl, sceneIntermediatesUrl, sceneLogUrl, type ScenePatch } from "../api";
import { FastSplatView, type FastViewHandle, type FastViewStats } from "./FastSplatView";
import { isPhone, preferredQuality, qualityOptions, setPreferredQuality, type ViewerQuality } from "../perf";

interface SplatViewerProps {
  scene: SceneRecord | null;
  onCancel?: (sceneId: string) => void;
  onRetry?: (scene: SceneRecord) => void;
  /** open the splat editor (erase / combine) */
  onEdit?: (scene: SceneRecord) => void;
  /** unload the splat (show nothing) */
  onClose?: () => void;
  /** the list this scene was opened from (next / previous in the native viewers) */
  siblings?: SceneRecord[];
  /** save the starting view / orbit pivot */
  onSaveView?: (sceneId: string, patch: ScenePatch) => Promise<void>;
}

/** Android app: hand the splat (and the list it's in, for next / previous) to the native
 *  GPU-sorted viewer. On a Quest that opens in VR unless `flat`. */
function openNative(scene: SceneRecord, siblings: SceneRecord[] | undefined, flat = false) {
  const photo = (s: SceneRecord) => s.status === "completed" && s.ply_url && (s.kind ?? "image") !== "video";
  const list = (siblings ?? []).filter(photo);
  if (!list.some((s) => s.id === scene.id)) list.splice(0, list.length, scene);
  const item = (s: SceneRecord) => {
    const cam = s.camera ?? ({} as any);
    return {
      url: new URL(s.ply_url!.replace(/splat\.ply$/, "splat.sv16"), window.location.href).href,
      pos: cam.initial_position ?? [0, 0, -0.5],
      look: cam.initial_look_at ?? [0, 0, 2.5],
      up: cam.camera_up ?? [0, -1, 0],
      maxDist: cam.max_distance ?? 0,
    };
  };
  // The current splat's fields at the top level too: older app versions only read those
  (window as any).SplatterApp.openNativeViewer(
    JSON.stringify({
      ...item(scene),
      kind: "photo",
      items: list.map(item),
      index: list.findIndex((s) => s.id === scene.id),
      flat,
    })
  );
}

type UpAxisPreset = {
  label: string;
  up: [number, number, number];
};

const UP_AXIS_PRESETS: UpAxisPreset[] = [
  { label: "Y-Down (SHARP / OpenCV)", up: [0, -1, 0] },
  { label: "Y-Up (OpenGL)", up: [0, 1, 0] },
  { label: "Z-Up", up: [0, 0, 1] },
];

function matchUpIndex(up: [number, number, number] | undefined): number {
  if (!up) return 0;
  const idx = UP_AXIS_PRESETS.findIndex(
    (p) =>
      Math.abs(p.up[0] - up[0]) < 0.1 &&
      Math.abs(p.up[1] - up[1]) < 0.1 &&
      Math.abs(p.up[2] - up[2]) < 0.1
  );
  return idx >= 0 ? idx : 0;
}

export const SplatViewer: React.FC<SplatViewerProps> = ({ scene, onCancel, onRetry, onEdit, onClose, siblings, onSaveView }) => {
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const mountRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<any>(null);

  const [loading, setLoading] = useState(false);
  const [loadProgress, setLoadProgress] = useState<number>(0);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [autoRotate, setAutoRotate] = useState(false);
  const [showSourceImage, setShowSourceImage] = useState(true);
  const [showShortcuts, setShowShortcuts] = useState(false);
  const [showVlmInfo, setShowVlmInfo] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [upAxisIdx, setUpAxisIdx] = useState<number>(0);
  const [resetNonce, setResetNonce] = useState<number>(0);
  // Lightweight level-of-detail viewer (default on phones)
  const [quality, setQuality] = useState<ViewerQuality>(() => preferredQuality());
  const fast = quality !== "full";
  const [fastStats, setFastStats] = useState<FastViewStats | null>(null);
  // Pivot: pick the point to orbit around, then save it (with this view) as the default
  const [pivotMode, setPivotMode] = useState(false);
  const [pivotMsg, setPivotMsg] = useState<string | null>(null);
  const [savingView, setSavingView] = useState(false);
  const fastHandleRef = useRef<FastViewHandle | null>(null);
  useEffect(() => {
    setPivotMode(false);
    setPivotMsg(null);
  }, [scene?.id]);

  const currentView = (): { position: number[]; lookAt: number[] } | null => {
    if (fastHandleRef.current && fast) return fastHandleRef.current.getView();
    const v = viewerRef.current;
    if (v?.camera && v?.controls) {
      const p = v.camera.position, t = v.controls.target;
      return { position: [p.x, p.y, p.z], lookAt: [t.x, t.y, t.z] };
    }
    return null;
  };

  const saveView = async () => {
    if (!scene || !onSaveView) return;
    const view = currentView();
    if (!view) return;
    setSavingView(true);
    try {
      await onSaveView(scene.id, { camera: { initial_position: view.position, initial_look_at: view.lookAt } });
      setPivotMode(false);
      setPivotMsg("Saved: the splat now opens at this view and orbits around this pivot (also in the app and VR).");
    } catch (err: any) {
      setPivotMsg(err?.message || "Could not save the view.");
    } finally {
      setSavingView(false);
    }
  };

  const resetView = async () => {
    if (!scene || !onSaveView) return;
    setSavingView(true);
    try {
      await onSaveView(scene.id, { reset_camera: true });
      setResetNonce((n) => n + 1);
      setPivotMsg("Back to the original starting view.");
    } catch (err: any) {
      setPivotMsg(err?.message || "Could not reset the view.");
    } finally {
      setSavingView(false);
    }
  };
  useEffect(() => {
    if (!pivotMsg || pivotMode) return;
    const t = window.setTimeout(() => setPivotMsg(null), 4000);
    return () => window.clearTimeout(t);
  }, [pivotMsg, pivotMode]);
  const vr = useVrSupport();
  // Active WebXR session: the viewer is rebuilt in VR mode while this is set
  const [vrSession, setVrSession] = useState<any>(null);

  const enterVr = async () => {
    try {
      const session = await requestVrSession(); // must run inside the click (user gesture)
      session.addEventListener("end", () => setVrSession(null));
      setVrSession(session);
    } catch (err: any) {
      setViewerError(`Could not start VR: ${err?.message || err}`);
    }
  };

  // Prevent GaussianSplats3D's global window keydown listener from hijacking typing in form fields
  useEffect(() => {
    const guardTyping = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (!target) return;
      const tag = target.tagName;
      if (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        target.isContentEditable
      ) {
        e.stopPropagation();
      }
    };
    document.addEventListener("keydown", guardTyping, false);
    document.addEventListener("keyup", guardTyping, false);
    return () => {
      document.removeEventListener("keydown", guardTyping, false);
      document.removeEventListener("keyup", guardTyping, false);
    };
  }, []);

  // Sync default up axis when switching scenes
  useEffect(() => {
    if (scene?.camera?.camera_up) {
      setUpAxisIdx(matchUpIndex(scene.camera.camera_up));
    }
  }, [scene?.id]);

  // Mount & load GaussianSplats3D viewer when scene.ply_url, upAxisIdx, or resetNonce changes
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    // Clean up any existing viewer
    const disposeViewer = async () => {
      if (viewerRef.current) {
        try {
          await viewerRef.current.dispose();
        } catch {
          // ignore dispose error
        }
        viewerRef.current = null;
      }
      container.innerHTML = "";
    };

    if (!scene || scene.status !== "completed" || !scene.ply_url) {
      void disposeViewer();
      setLoading(false);
      setViewerError(null);
      return;
    }
    if (fast || vrSession) {
      // FastSplatView draws this one; in VR the splat player does
      void disposeViewer();
      setViewerError(null);
      if (vrSession) setLoading(false);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setLoadProgress(0);
    setViewerError(null);

    const upVec = UP_AXIS_PRESETS[upAxisIdx]?.up ?? scene.camera.camera_up ?? [0, -1, 0];
    const initPos = scene.camera.initial_position ?? [0, 0, -0.5];
    const initLookAt = scene.camera.initial_look_at ?? [0, 0, 2.5];

    const startViewer = async () => {
      await disposeViewer();
      if (cancelled) return;

      const sharedMem =
        typeof window !== "undefined" && Boolean(window.crossOriginIsolated);

      try {
        const viewer = new GaussianSplats3D.Viewer({
          rootElement: container,
          cameraUp: upVec,
          initialCameraPosition: initPos,
          initialCameraLookAt: initLookAt,
          sharedMemoryForWorkers: sharedMem,
          gpuAcceleratedSort: false,
          integerBasedSort: true,
          useBuiltInControls: true,
          // phones: render at 1 pixel per CSS pixel (3x fewer pixels on high-DPI screens)
          ignoreDevicePixelRatio: isPhone(),
          dynamicScene: false,
          selfDrivenMode: true,
        });

        if (cancelled) {
          await viewer.dispose();
          return;
        }
        viewerRef.current = viewer;

        await viewer.addSplatScene(scene.ply_url!, {
          splatAlphaRemovalThreshold: 5,
          showLoadingUI: false,
          progressiveLoad: true,
          onProgress: (percent: number) => {
            if (!cancelled) setLoadProgress(Math.round(percent));
          },
        });

        if (cancelled) {
          await viewer.dispose();
          return;
        }

        viewer.start();
        if (viewer.controls) {
          if (scene.camera.max_distance) {
            viewer.controls.maxDistance = scene.camera.max_distance;
          }
          viewer.controls.autoRotate = autoRotate;
          viewer.controls.autoRotateSpeed = 1.4;
          viewer.controls.enableDamping = true;
        }
        setLoading(false);
      } catch (err: any) {
        if (!cancelled) {
          setViewerError(err?.message || "Failed to load 3D Gaussian Splat.");
          setLoading(false);
        }
      }
    };

    void startViewer();

    return () => {
      cancelled = true;
      void disposeViewer();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scene?.id, scene?.status, scene?.ply_url, upAxisIdx, resetNonce, vrSession, fast]);

  const useFast = Boolean(fast && !vrSession && scene?.status === "completed" && scene?.ply_url);
  useEffect(() => {
    if (useFast) {
      setLoading(true);
      setLoadProgress(0);
      setViewerError(null);
    }
    setFastStats(null);
  }, [useFast, scene?.ply_url]);

  const cycleQuality = () => {
    const opts = qualityOptions();
    const next = opts[(opts.indexOf(quality) + 1) % opts.length];
    setPreferredQuality(next);
    setQuality(next);
  };

  // Leaving the scene (or unmounting) ends any VR session
  useEffect(() => {
    return () => {
      if (vrSession) void vrSession.end().catch(() => {});
    };
  }, [vrSession, scene?.id]);

  // Toggle auto-rotate live without reloading splat
  useEffect(() => {
    const viewer = viewerRef.current;
    if (viewer?.controls) {
      viewer.controls.autoRotate = autoRotate;
      viewer.controls.autoRotateSpeed = 1.4;
    }
  }, [autoRotate]);

  // Fullscreen state listener
  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  const toggleFullscreen = async () => {
    if (!wrapperRef.current) return;
    if (!document.fullscreenElement) {
      await wrapperRef.current.requestFullscreen();
    } else {
      await document.exitFullscreen();
    }
  };

  const formatCount = (n: number) =>
    n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n);

  const formatBytes = (bytes?: number | null) => {
    if (!bytes) return "";
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <div ref={wrapperRef} className="viewer-shell">
      <div ref={mountRef} className="viewer-canvas-mount" />
      {vrSession && scene?.status === "completed" && scene.ply_url && (
        // VR: the WebXR splat renderer (level of detail, controller movement, panel)
        <div className="viewer-canvas-mount fast-splat-mount">
          <VideoSplatPlayer
            key={scene.ply_url}
            scene={scene}
            photo
            xrSession={vrSession}
            quality={quality}
            up={(UP_AXIS_PRESETS[upAxisIdx]?.up ?? scene.camera.camera_up ?? [0, -1, 0]) as Vec3}
          />
        </div>
      )}
      {useFast && scene?.ply_url && (
        <div className="viewer-canvas-mount fast-splat-mount">
          <FastSplatView
            key={scene.ply_url}
            plyUrl={scene.ply_url}
            up={(UP_AXIS_PRESETS[upAxisIdx]?.up ?? scene.camera.camera_up ?? [0, -1, 0]) as Vec3}
            initialPosition={(scene.camera.initial_position ?? [0, 0, -0.5]) as Vec3}
            initialLookAt={(scene.camera.initial_look_at ?? [0, 0, 2.5]) as Vec3}
            maxDistance={scene.camera.max_distance}
            autoRotate={autoRotate}
            quality={quality}
            resetNonce={resetNonce}
            pivotMode={pivotMode}
            onPivot={() => setPivotMsg("Pivot moved. Orbit to check it, then save.")}
            handleRef={fastHandleRef}
            onProgress={setLoadProgress}
            onReady={() => setLoading(false)}
            onError={(msg) => {
              setViewerError(msg);
              setLoading(false);
            }}
            onStats={setFastStats}
          />
        </div>
      )}

      {/* Empty State */}
      {!scene && (
        <div className="viewer-overlay-center">
          <div className="empty-state-card">
            <Box size={40} className="accent-icon" />
            <h2>3D Gaussian Splat Viewport</h2>
            <p>
              Drop an image in the sidebar and click <strong>Generate 3D Splat</strong>,
              or import an existing <code>.ply</code> file to explore it in 3D.
            </p>
            <div className="controls-legend">
              <span><strong>Left Drag</strong> Orbit</span>
              <span><strong>Right Drag</strong> Pan</span>
              <span><strong>Scroll</strong> Zoom</span>
            </div>
          </div>
        </div>
      )}

      {/* Generating State with Progress Bar */}
      {scene && (scene.status === "queued" || scene.status === "running") && (
        <div className="viewer-overlay-center">
          <div className="empty-state-card">
            <Loader2 size={36} className="spin accent-icon" />
            <h2>
              {scene.status === "queued"
                ? "Queued for GPU..."
                : scene.stage || "Generating 3D Gaussian Splat..."}
            </h2>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{
                  width: `${Math.max(scene.status === "queued" ? 4 : 10, scene.progress ?? 10)}%`,
                }}
              />
            </div>
            <div className="progress-meta">
              <span>{scene.backend.toUpperCase()} · {scene.name}</span>
              <span>{scene.progress ?? 0}%</span>
            </div>
            <p style={{ marginTop: 10 }}>
              First run may download model weights to your persistent cache volume.
            </p>
            {onCancel && (
              <button
                type="button"
                className="secondary-btn"
                style={{ marginTop: 12 }}
                onClick={() => onCancel(scene.id)}
              >
                <Square size={13} />
                <span>Cancel Run</span>
              </button>
            )}
            <a
              className="text-link"
              style={{ marginTop: 10, display: "inline-block" }}
              href={sceneLogUrl(scene.id)}
              target="_blank"
              rel="noreferrer"
            >
              View log so far
            </a>
          </div>
        </div>
      )}

      {/* Failed State */}
      {scene && (scene.status === "failed" || scene.status === "cancelled") && (
        <div className="viewer-overlay-center">
          <div className={`empty-state-card ${scene.status === "failed" ? "error-card" : ""}`}>
            <h2>{scene.status === "failed" ? "Generation Failed" : "Run Cancelled"}</h2>
            {scene.status === "failed" && (
              <p className="error-pre">{scene.error || "Unknown error occurred."}</p>
            )}
            {onRetry && scene.image_url && (
              <button
                type="button"
                className="secondary-btn"
                style={{ marginTop: 12 }}
                onClick={() => onRetry(scene)}
              >
                <RotateCcw size={13} />
                <span>Retry with Different Settings</span>
              </button>
            )}
            <a
              className="secondary-btn"
              style={{ marginTop: 8 }}
              href={sceneDiagnosticsUrl(scene.id)}
              download
            >
              <FileText size={13} />
              <span>Download Logs</span>
            </a>
          </div>
        </div>
      )}

      {/* Loading PLY State */}
      {loading && scene?.status === "completed" && (
        <div className="viewer-loading-pill">
          <Loader2 size={16} className="spin" />
          <span>
            Loading 3D Splat{loadProgress > 0 ? ` (${loadProgress}%)` : "..."}
          </span>
        </div>
      )}

      {/* Viewer Error */}
      {viewerError && (
        <div className="viewer-overlay-center">
          <div className="empty-state-card error-card">
            <h2>Viewer Error</h2>
            <p className="error-pre">{viewerError}</p>
          </div>
        </div>
      )}

      {/* Top-Left Scene Info Badge */}
      {scene && scene.status === "completed" && (
        <div className="viewer-hud-top-left">
          {onClose && (
            <button className="hud-close" onClick={onClose} title="Close this splat (show nothing)">
              ×
            </button>
          )}
          <span className="hud-title">{scene.name}</span>
          <span className="hud-badge">{scene.backend}</span>
          {scene.ply_size_bytes && (
            <span className="hud-meta">{formatBytes(scene.ply_size_bytes)}</span>
          )}
          {scene.duration_seconds !== null && scene.duration_seconds !== undefined && (
            <span className="hud-meta">{scene.duration_seconds}s</span>
          )}
          <span className="hud-meta" title="Scene ID">ID {scene.id}</span>
          {useFast && fastStats && (
            <span
              className="hud-meta"
              title="Fast viewer: splats drawn now / in the scene. Far-away splats are thinned out and come back as you zoom in."
            >
              {formatCount(fastStats.drawn)} / {formatCount(fastStats.total)} splats
            </span>
          )}
        </div>
      )}

      {scene?.ply_url && (pivotMode || pivotMsg) && (
        <div className="pivot-bar">
          <span>
            {pivotMsg ??
              (fast
                ? "Tap the splat where it should orbit around (double-tap works any time)."
                : "Click the splat where it should orbit around.")}
          </span>
          {pivotMode && (
            <div className="pivot-actions">
              <button className="primary-btn" disabled={savingView} onClick={() => void saveView()}>
                Save as start view
              </button>
              {scene.camera_default && (
                <button className="secondary-btn" disabled={savingView} onClick={() => void resetView()}>
                  Original view
                </button>
              )}
              <button className="secondary-btn" onClick={() => { setPivotMode(false); setPivotMsg(null); }}>
                Done
              </button>
            </div>
          )}
        </div>
      )}

      {/* Top-Right Source Image / orbit video PiP */}
      {scene && (scene.orbit_url || scene.image_url) && showSourceImage && (
        <div className="source-pip">
          <div className="source-pip-header">
            <span>{scene.orbit_url ? "Orbit video" : "Source Image"}</span>
            <button
              className="icon-btn-xs"
              onClick={() => setShowSourceImage(false)}
              title="Hide preview"
            >
              ×
            </button>
          </div>
          {scene.orbit_url ? (
            <video
              src={scene.orbit_url}
              autoPlay
              loop
              muted
              playsInline
              style={{ width: "100%", maxHeight: 140, display: "block", objectFit: "cover" }}
            />
          ) : (
            <img src={scene.image_url!} alt={scene.name} />
          )}
        </div>
      )}

      {/* Bottom Floating Toolbar */}
      {scene && scene.status === "completed" && (
        <div className="viewer-toolbar">
          {scene.ply_url && (window as any).SplatterApp?.headset?.() && (
            <button
              className="toolbar-btn"
              onClick={() => openNative(scene, siblings, true)}
              title="Open in the app's native viewer in this window: GPU-sorted, full quality, smooth"
            >
              <Rocket size={15} />
              <span>Smooth</span>
            </button>
          )}
          {scene.ply_url && (window as any).SplatterApp?.nativeViewer?.() && (
            <button
              className="toolbar-btn active"
              onClick={() => openNative(scene, siblings)}
              title={
                (window as any).SplatterApp?.headset?.()
                  ? "View in VR (native, full quality): left stick move, right stick turn / up-down, triggers next / previous, grips grab / resize (sticks raise/lower while holding), right stick click on the floor, X your room on/off, A reset, B/Y exit, left stick click detail/smooth"
                  : "Open in the app's native viewer: GPU-sorted, full quality, smooth"
              }
            >
              {(window as any).SplatterApp?.headset?.() ? <Glasses size={15} /> : <Rocket size={15} />}
              <span>{(window as any).SplatterApp?.headset?.() ? "VR" : "Smooth"}</span>
            </button>
          )}
          <button
            className="toolbar-btn"
            onClick={() => setResetNonce((n) => n + 1)}
            title="Reset Camera"
          >
            <RotateCcw size={15} />
            <span>Reset</span>
          </button>

          {scene.ply_url && onSaveView && !vrSession && (
            <button
              className={`toolbar-btn ${pivotMode ? "active" : ""}`}
              onClick={() => {
                setPivotMode((v) => !v);
                setPivotMsg(null);
              }}
              title="Set the point the camera orbits around (and save the starting view)"
            >
              <Crosshair size={15} />
              <span>Pivot</span>
            </button>
          )}

          <button
            className={`toolbar-btn ${autoRotate ? "active" : ""}`}
            onClick={() => setAutoRotate((v) => !v)}
            title="Toggle Auto-Orbit"
          >
            <Orbit size={15} />
            <span>Auto-Orbit</span>
          </button>

          <button
            className={`toolbar-btn ${quality !== "full" ? "active" : ""}`}
            onClick={cycleQuality}
            title={
              {
                fast: "Fast: far-away splats are thinned out to stay smooth (phones). Also used in VR.",
                high: "High: every splat in view, drawn by splatteR's renderer. Also used in VR.",
                full: "Full: the GaussianSplats3D viewer (desktop).",
              }[quality] + " Click to switch."
            }
          >
            <Zap size={15} />
            <span>{{ fast: "Fast", high: "High", full: "Full" }[quality]}</span>
          </button>

          <button
            className="toolbar-btn"
            onClick={() => setUpAxisIdx((i) => (i + 1) % UP_AXIS_PRESETS.length)}
            title="Cycle World Up Axis"
          >
            <Compass size={15} />
            <span>{UP_AXIS_PRESETS[upAxisIdx].label.split(" ")[0]}</span>
          </button>

          {scene.image_url && (
            <button
              className={`toolbar-btn ${showSourceImage ? "active" : ""}`}
              onClick={() => setShowSourceImage((v) => !v)}
              title="Toggle Source Image Preview"
            >
              <ImageIcon size={15} />
              <span>Source</span>
            </button>
          )}

          {scene.ply_url && onEdit && (
            <button
              className="toolbar-btn"
              onClick={() => onEdit(scene)}
              title="Edit: erase background, clean up strays, add other splats into this scene"
            >
              <Eraser size={15} />
              <span>Edit</span>
            </button>
          )}

          {scene.ply_url && (
            <a
              className="toolbar-btn"
              href={scene.ply_url}
              download={`${scene.name}.ply`}
              title="Download .ply Gaussian Splat"
            >
              <Download size={15} />
              <span>.PLY</span>
            </a>
          )}

          {scene.colmap_url && (
            <a
              className="toolbar-btn"
              href={scene.colmap_url}
              download
              title="Download the frames + COLMAP cameras (+ masks) to train in another 3DGS tool, e.g. LichtFeld Studio"
            >
              <Boxes size={15} />
              <span>COLMAP</span>
            </a>
          )}

          <a
            className="toolbar-btn"
            href={sceneDiagnosticsUrl(scene.id)}
            download
            title="Download logs, debug renders and frames used (.zip)"
          >
            <FileText size={15} />
            <span>Logs</span>
          </a>

          {scene.params?.keep_intermediates === true && scene.status === "completed" && (
            <a
              className="toolbar-btn"
              href={sceneIntermediatesUrl(scene.id)}
              download
              title="SHARP's and FlashWorld's outputs before merging (.zip, ~250 MB), for replaying the merge"
            >
              <FileText size={15} />
              <span>Intermediates</span>
            </a>
          )}

          {scene.vlm_analysis && (
            <button
              className={`toolbar-btn ${showVlmInfo ? "active" : ""}`}
              onClick={() => setShowVlmInfo((v) => !v)}
              title="Toggle VLM Director Analysis"
            >
              <Sparkles size={15} />
              <span>VLM</span>
            </button>
          )}

          <button
            className={`toolbar-btn ${showShortcuts ? "active" : ""}`}
            onClick={() => setShowShortcuts((v) => !v)}
            title="Toggle Keyboard & Mouse Shortcuts"
          >
            <Keyboard size={15} />
            <span>Keys</span>
          </button>

          {scene.ply_url && !(window as any).SplatterApp?.headset?.() && (
            <button
              className={`toolbar-btn ${vrSession ? "active" : ""}`}
              onClick={() => void enterVr()}
              disabled={!vr.supported || Boolean(vrSession)}
              title={vr.supported ? "View in VR headset" : vr.reason || "VR unavailable"}
            >
              <Glasses size={15} />
              <span>VR</span>
            </button>
          )}

          <button
            className="toolbar-btn"
            onClick={() => void toggleFullscreen()}
            title="Toggle Fullscreen"
          >
            {isFullscreen ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
          </button>
        </div>
      )}

      {/* Toggleable VLM Director Analysis Overlay */}
      {showVlmInfo && scene?.vlm_analysis && (
        <div className="shortcuts-overlay" style={{ width: 380 }}>
          <div className="shortcuts-header">
            <span>VLM Director Analysis</span>
            <button
              className="icon-btn-xs"
              onClick={() => setShowVlmInfo(false)}
              title="Close VLM info"
            >
              ×
            </button>
          </div>
          <div className="vlm-readout">
            {scene.vlm_analysis.scene_type && (
              <div>
                <strong>Scene:</strong> {String(scene.vlm_analysis.scene_type)}
              </div>
            )}
            {Array.isArray(scene.vlm_analysis.extracted_overlays) &&
              scene.vlm_analysis.extracted_overlays.length > 0 && (
                <div>
                  <strong>Floated Overlays:</strong>{" "}
                  {scene.vlm_analysis.extracted_overlays.join(", ")} (
                  {scene.vlm_analysis.floating_overlay_splats ?? 0} splats)
                </div>
              )}
            {Array.isArray(scene.vlm_analysis.layers) &&
              scene.vlm_analysis.layers.length > 0 && (
                <div>
                  <strong>Depth Layers:</strong>{" "}
                  {scene.vlm_analysis.layers
                    .map((l: any) => `#${l.depth_rank} ${l.label}`)
                    .join(" → ")}
                </div>
              )}
            {typeof scene.vlm_analysis.critic_dropped_frames === "number" && (
              <div>
                <strong>Frame critic:</strong> filtered{" "}
                {scene.vlm_analysis.critic_dropped_frames} drifted frame(s)
              </div>
            )}
            {scene.vlm_analysis.notes && (
              <div style={{ color: "var(--text-2)" }}>
                {String(scene.vlm_analysis.notes)}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Toggleable Keyboard & Mouse Shortcuts Overlay */}
      {showShortcuts && (
        <div className="shortcuts-overlay">
          <div className="shortcuts-header">
            <span>Viewer Shortcuts</span>
            <button
              className="icon-btn-xs"
              onClick={() => setShowShortcuts(false)}
              title="Close shortcuts"
            >
              ×
            </button>
          </div>
          <div className="shortcuts-grid">
            <kbd>Left Drag</kbd><span>Orbit camera around scene</span>
            <kbd>Right Drag</kbd><span>Pan camera</span>
            <kbd>Scroll</kbd><span>Zoom in / out</span>
            <kbd>W / A / S / D</kbd><span>Move camera</span>
            <kbd>← / →</kbd><span>Roll camera left / right</span>
            <kbd>U</kbd><span>Show camera-up indicator</span>
            <kbd>I</kbd><span>Toggle viewer info panel</span>
            <kbd>C</kbd><span>Toggle center cursor</span>
            <kbd>O</kbd><span>Toggle orthographic camera</span>
            <kbd>P</kbd><span>Toggle point-cloud mode</span>
            <kbd>= / -</kbd><span>Increase / decrease splat scale</span>
          </div>
        </div>
      )}

      {/* Subtle Controls Hint */}
      {scene && scene.status === "completed" && (
        <div className="viewer-hint">
          Drag: Orbit · Right-Drag: Pan · Scroll: Zoom
        </div>
      )}
    </div>
  );
};
