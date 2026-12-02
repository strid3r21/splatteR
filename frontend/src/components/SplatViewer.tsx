import React, { useEffect, useRef, useState } from "react";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import {
  Box,
  Compass,
  Download,
  Eraser,
  FileText,
  Glasses,
  Image as ImageIcon,
  Keyboard,
  Loader2,
  Maximize2,
  Square,
  Minimize2,
  Orbit,
  RotateCcw,
  Sparkles,
} from "lucide-react";
import type { SceneRecord } from "../types";
import { requestVrSession, useVrSupport, vrPlacement, type Vec3 } from "../xr";
import { sceneDiagnosticsUrl, sceneLogUrl } from "../api";

interface SplatViewerProps {
  scene: SceneRecord | null;
  onCancel?: (sceneId: string) => void;
  onRetry?: (scene: SceneRecord) => void;
  /** open the splat editor (erase / combine) */
  onEdit?: (scene: SceneRecord) => void;
  /** unload the splat (show nothing) */
  onClose?: () => void;
  /** open the splat in phone Cardboard VR */
  onCardboard?: (scene: SceneRecord) => void;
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

export const SplatViewer: React.FC<SplatViewerProps> = ({ scene, onCancel, onRetry, onEdit, onClose, onCardboard }) => {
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
        const inVr = Boolean(vrSession);
        // In VR the headset owns the camera (+Y up, -Z forward), so instead of moving the
        // camera we place the scene: head at the scene camera, facing its look-at point.
        const placement = vrPlacement(initPos as Vec3, initLookAt as Vec3, upVec as Vec3);
        const viewer = new GaussianSplats3D.Viewer({
          rootElement: container,
          cameraUp: inVr ? [0, 1, 0] : upVec,
          initialCameraPosition: inVr ? [0, 0, 0] : initPos,
          initialCameraLookAt: inVr ? [0, 0, -1] : initLookAt,
          sharedMemoryForWorkers: sharedMem,
          gpuAcceleratedSort: false,
          integerBasedSort: true,
          useBuiltInControls: !inVr,
          dynamicScene: false,
          selfDrivenMode: true,
          ...(inVr ? { webXRMode: GaussianSplats3D.WebXRMode.VR } : {}),
        });

        if (cancelled) {
          await viewer.dispose();
          return;
        }
        viewerRef.current = viewer;

        await viewer.addSplatScene(scene.ply_url!, {
          splatAlphaRemovalThreshold: 5,
          showLoadingUI: false,
          progressiveLoad: !inVr,
          ...(inVr ? { position: placement.position, rotation: placement.quaternion } : {}),
          onProgress: (percent: number) => {
            if (!cancelled) setLoadProgress(Math.round(percent));
          },
        });

        if (cancelled) {
          await viewer.dispose();
          return;
        }

        if (inVr) {
          viewer.renderer.xr.setReferenceSpaceType("local");
          await viewer.renderer.xr.setSession(vrSession);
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
  }, [scene?.id, scene?.status, scene?.ply_url, upAxisIdx, resetNonce, vrSession]);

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

  const formatBytes = (bytes?: number | null) => {
    if (!bytes) return "";
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <div ref={wrapperRef} className="viewer-shell">
      <div ref={mountRef} className="viewer-canvas-mount" />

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
          <button
            className="toolbar-btn"
            onClick={() => setResetNonce((n) => n + 1)}
            title="Reset Camera"
          >
            <RotateCcw size={15} />
            <span>Reset</span>
          </button>

          <button
            className={`toolbar-btn ${autoRotate ? "active" : ""}`}
            onClick={() => setAutoRotate((v) => !v)}
            title="Toggle Auto-Orbit"
          >
            <Orbit size={15} />
            <span>Auto-Orbit</span>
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

          <a
            className="toolbar-btn"
            href={sceneDiagnosticsUrl(scene.id)}
            download
            title="Download logs, debug renders and frames used (.zip)"
          >
            <FileText size={15} />
            <span>Logs</span>
          </a>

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

          {scene.ply_url && (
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

          {scene.ply_url && onCardboard && (
            <button
              className="toolbar-btn"
              onClick={() => onCardboard(scene)}
              title="Cardboard VR: side-by-side view for a phone headset, steered by the phone's motion"
            >
              <Glasses size={15} />
              <span>Cardboard</span>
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
