// Side-by-side comparison of two splat scenes with linked cameras.
import React, { useEffect, useRef, useState } from "react";
import * as GaussianSplats3D from "@mkkellogg/gaussian-splats-3d";
import * as THREE from "three";
import { ArrowLeftRight, Link, Loader2, RotateCcw, Unlink, X } from "lucide-react";
import type { SceneRecord } from "../types";

interface CompareViewerProps {
  scenes: [SceneRecord, SceneRecord];
  onClose: () => void;
}

interface Pane {
  viewer: any;
  // Camera pose and orbit target right after loading: motion is mirrored relative to these
  startPos: THREE.Vector3;
  startQuat: THREE.Quaternion;
  startTarget: THREE.Vector3;
}

/**
 * Map the driver's camera onto the follower: orbit-target to orbit-target, the same
 * rotation relative to each start view, and zoom scaled by the ratio of start distances.
 * Two runs of the same photo with the same start view therefore match exactly, and
 * scenes in different frames (e.g. SEVA vs SHARP) still orbit their own subject.
 */
export function linkCamera(d: Pane, f: Pane, pos: THREE.Vector3, quat: THREE.Quaternion, target: THREE.Vector3) {
  const rot = f.startQuat.clone().multiply(d.startQuat.clone().invert());
  const dDist = d.startPos.distanceTo(d.startTarget);
  const scale = dDist > 1e-9 ? f.startPos.distanceTo(f.startTarget) / dDist : 1;
  const mapPoint = (p: THREE.Vector3) =>
    p.clone().sub(d.startTarget).applyQuaternion(rot).multiplyScalar(scale).add(f.startTarget);
  return { pos: mapPoint(pos), quat: rot.clone().multiply(quat), target: mapPoint(target) };
}

/** Human summary of the settings that distinguish two runs of the same photo. */
function describe(scene: SceneRecord): string {
  const p: Record<string, any> = scene.params ?? {};
  const bits: string[] = [];
  if (scene.backend === "sharp") {
    bits.push(p.extended_parallax ? `extended parallax (${p.parallax_strength ?? "standard"})` : "plain");
  } else if (scene.backend === "video_orbit") {
    if (p.orbit_frames) bits.push(`${p.orbit_frames} frames`);
    if (p.iterations) bits.push(`${p.iterations} iters`);
    if (p.train_res) bits.push(`${p.train_res}px`);
    bits.push(p.subject_only ? "subject only" : "full scene");
  } else if (scene.backend === "flashworld") {
    bits.push(`±${{ subtle: 15, standard: 25, wide: 35 }[p.parallax_strength as string] ?? 25}°`);
  } else if (scene.backend === "seva_orbit") {
    if (p.orbit_rings) bits.push(`${p.orbit_rings} rings × ${p.num_frames} views`);
    if (p.seva_steps) bits.push(`${p.seva_steps} steps`);
    if (p.iterations) bits.push(`${p.iterations} iters`);
    if (p.subject_only !== undefined) bits.push(p.subject_only ? "subject only" : "full scene");
  }
  if (scene.duration_seconds) bits.push(`${scene.duration_seconds}s`);
  return bits.join(" · ");
}

const ComparePane: React.FC<{
  scene: SceneRecord;
  side: "left" | "right";
  onReady: (pane: Pane | null) => void;
  onInteract: () => void;
}> = ({ scene, side, onReady, onInteract }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [progress, setProgress] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container || !scene.ply_url) return;
    let cancelled = false;
    let viewer: any = null;
    setLoading(true);
    setError(null);
    setProgress(0);

    const start = async () => {
      try {
        viewer = new GaussianSplats3D.Viewer({
          rootElement: container,
          cameraUp: scene.camera.camera_up ?? [0, -1, 0],
          initialCameraPosition: scene.camera.initial_position ?? [0, 0, -0.5],
          initialCameraLookAt: scene.camera.initial_look_at ?? [0, 0, 2.5],
          sharedMemoryForWorkers: typeof window !== "undefined" && Boolean(window.crossOriginIsolated),
          gpuAcceleratedSort: false,
          integerBasedSort: true,
          useBuiltInControls: true,
          dynamicScene: false,
          selfDrivenMode: true,
        });
        await viewer.addSplatScene(scene.ply_url!, {
          splatAlphaRemovalThreshold: 5,
          showLoadingUI: false,
          progressiveLoad: true,
          onProgress: (pct: number) => !cancelled && setProgress(Math.round(pct)),
        });
        if (cancelled) return;
        viewer.start();
        if (viewer.controls) {
          viewer.controls.enableDamping = true;
          if (scene.camera.max_distance) viewer.controls.maxDistance = scene.camera.max_distance;
        }
        setLoading(false);
        onReady({
          viewer,
          startPos: viewer.camera.position.clone(),
          startQuat: viewer.camera.quaternion.clone(),
          startTarget: viewer.controls?.target?.clone() ?? new THREE.Vector3(...(scene.camera.initial_look_at ?? [0, 0, 1])),
        });
      } catch (err: any) {
        if (!cancelled) {
          setError(err?.message || "Failed to load this splat.");
          setLoading(false);
        }
      }
    };
    void start();

    return () => {
      cancelled = true;
      onReady(null);
      if (viewer) void Promise.resolve(viewer.dispose()).catch(() => {});
      container.innerHTML = "";
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scene.id, scene.ply_url]);

  return (
    <div className={`compare-pane compare-${side}`}>
      <div
        ref={mountRef}
        className="viewer-canvas-mount"
        onPointerDownCapture={onInteract}
        onWheelCapture={onInteract}
        onTouchStartCapture={onInteract}
      />
      <div className="compare-label">
        <span className="hud-title">{scene.name}</span>
        <span className="hud-badge">{scene.backend}</span>
        <span className="hud-meta">{describe(scene)}</span>
      </div>
      {loading && !error && (
        <div className="viewer-loading-pill">
          <Loader2 size={16} className="spin" />
          <span>Loading{progress > 0 ? ` (${progress}%)` : "..."}</span>
        </div>
      )}
      {error && (
        <div className="viewer-overlay-center">
          <div className="empty-state-card error-card">
            <p className="error-pre">{error}</p>
          </div>
        </div>
      )}
    </div>
  );
};

export const CompareViewer: React.FC<CompareViewerProps> = ({ scenes, onClose }) => {
  const [order, setOrder] = useState<[SceneRecord, SceneRecord]>(scenes);
  const [linked, setLinked] = useState(true);
  const panes = useRef<[Pane | null, Pane | null]>([null, null]);
  const driver = useRef<0 | 1>(0);
  const linkedRef = useRef(linked);
  linkedRef.current = linked;

  useEffect(() => setOrder(scenes), [scenes[0].id, scenes[1].id]); // eslint-disable-line react-hooks/exhaustive-deps

  // Every frame, mirror the pane being driven (the one last clicked/scrolled) onto the other.
  useEffect(() => {
    let raf = 0;
    const tick = () => {
      raf = requestAnimationFrame(tick);
      const [a, b] = panes.current;
      if (!linkedRef.current || !a || !b) return;
      const d = driver.current === 0 ? a : b;
      const f = driver.current === 0 ? b : a;
      const dc = d.viewer.camera;
      const fc = f.viewer.camera;
      if (!dc || !fc) return;
      const dTarget = d.viewer.controls?.target ?? d.startTarget;
      const m = linkCamera(d, f, dc.position, dc.quaternion, dTarget);
      fc.position.copy(m.pos);
      fc.quaternion.copy(m.quat);
      if (f.viewer.controls) f.viewer.controls.target.copy(m.target);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  const resetBoth = () => {
    for (const p of panes.current) {
      if (!p) continue;
      const cam = p.viewer.camera;
      cam.position.copy(p.startPos);
      cam.quaternion.copy(p.startQuat);
      if (p.viewer.controls) p.viewer.controls.target.copy(p.startTarget);
    }
  };

  const setPane = (i: 0 | 1) => (p: Pane | null) => {
    panes.current[i] = p;
  };

  return (
    <div className="viewer-shell compare-shell">
      <div className="compare-panes">
        <ComparePane
          key={`left-${order[0].id}`}
          scene={order[0]}
          side="left"
          onReady={setPane(0)}
          onInteract={() => (driver.current = 0)}
        />
        <ComparePane
          key={`right-${order[1].id}`}
          scene={order[1]}
          side="right"
          onReady={setPane(1)}
          onInteract={() => (driver.current = 1)}
        />
      </div>
      <div className="viewer-toolbar">
        <button
          className={`toolbar-btn ${linked ? "active" : ""}`}
          onClick={() => setLinked((v) => !v)}
          title={linked ? "Cameras move together (click to move each side on its own)" : "Link the cameras again"}
        >
          {linked ? <Link size={15} /> : <Unlink size={15} />}
          <span>{linked ? "Linked" : "Unlinked"}</span>
        </button>
        <button className="toolbar-btn" onClick={resetBoth} title="Back to the starting view on both sides">
          <RotateCcw size={15} />
          <span>Reset</span>
        </button>
        <button
          className="toolbar-btn"
          onClick={() => {
            panes.current = [null, null];
            setOrder(([l, r]) => [r, l]);
          }}
          title="Swap sides"
        >
          <ArrowLeftRight size={15} />
          <span>Swap</span>
        </button>
        <button className="toolbar-btn" onClick={onClose} title="Leave compare mode">
          <X size={15} />
          <span>Close</span>
        </button>
      </div>
    </div>
  );
};
