import React from "react";
import {
  AlertTriangle,
  Ban,
  CheckCircle2,
  Clock,
  Columns2,
  Download,
  FileText,
  LayoutGrid,
  Loader2,
  RotateCcw,
  Square,
  Star,
  Trash2,
} from "lucide-react";
import type { SceneRecord } from "../types";
import { sceneDiagnosticsUrl } from "../api";

interface GalleryPanelProps {
  scenes: SceneRecord[];
  selectedSceneId: string | null;
  onSelect: (scene: SceneRecord) => void;
  onDelete: (sceneId: string) => void;
  onCancel: (sceneId: string) => void;
  onRetry: (scene: SceneRecord) => void;
  compareIds: string[];
  onToggleCompare: (scene: SceneRecord) => void;
  onOpenAll: () => void;
  onToggleFavorite: (scene: SceneRecord) => void;
}

const RECENT_COUNT = 5;

export const GalleryPanel: React.FC<GalleryPanelProps> = ({
  scenes,
  selectedSceneId,
  onSelect,
  onDelete,
  onCancel,
  onRetry,
  compareIds,
  onToggleCompare,
  onOpenAll,
  onToggleFavorite,
}) => {
  // Most recent runs, plus anything still queued/running so active jobs never vanish
  const recent = scenes.slice(0, RECENT_COUNT);
  const active = scenes
    .slice(RECENT_COUNT)
    .filter((s) => s.status === "queued" || s.status === "running" || s.id === selectedSceneId);
  const shown = [...recent, ...active];
  return (
    <div className="panel-section gallery-section">
      <div className="section-label gallery-label">
        <span>Recent</span>
        {compareIds.length === 1 && (
          <span className="compare-hint">Pick one more splat to compare</span>
        )}
        {scenes.length > 0 && (
          <button type="button" className="secondary-btn gallery-all-btn" onClick={onOpenAll} title="Open the full gallery">
            <LayoutGrid size={13} />
            <span>All ({scenes.length})</span>
          </button>
        )}
      </div>

      {scenes.length === 0 ? (
        <div className="gallery-empty">
          No scenes yet. Upload an image above to generate your first 3D Gaussian Splat.
        </div>
      ) : (
        <div className="gallery-list">
          {shown.map((scene) => {
            const active = scene.id === selectedSceneId;
            return (
              <div
                key={scene.id}
                data-scene-id={scene.id}
                className={`gallery-item ${active ? "active" : ""}`}
                onClick={() => onSelect(scene)}
              >
                <div className="gallery-thumb">
                  {scene.image_url ? (
                    <img src={scene.image_url} alt={scene.name} />
                  ) : (
                    <span className="ply-badge">.PLY</span>
                  )}
                </div>

                <div className="gallery-info">
                  <div className="gallery-name" title={`${scene.name} · ID ${scene.id}`}>
                    {scene.name}
                  </div>
                  <div className="gallery-sub">
                    <span className="mini-tag">{scene.backend}</span>
                    {scene.status === "completed" && (
                      <span className="status-ok">
                        <CheckCircle2 size={11} />
                        {scene.duration_seconds !== null && scene.duration_seconds !== undefined
                          ? `${scene.duration_seconds}s`
                          : "Done"}
                      </span>
                    )}
                    {scene.status === "running" && (
                      <span className="status-run">
                        <Loader2 size={11} className="spin" /> Running
                      </span>
                    )}
                    {scene.status === "queued" && (
                      <span className="status-run">
                        <Clock size={11} /> Queued
                      </span>
                    )}
                    {scene.status === "failed" && (
                      <span className="status-err" title={scene.error ?? undefined}>
                        <AlertTriangle size={11} /> Failed
                      </span>
                    )}
                    {scene.status === "cancelled" && (
                      <span className="status-cancel">
                        <Ban size={11} /> Cancelled
                      </span>
                    )}
                  </div>
                </div>

                <div
                  className="gallery-actions"
                  onClick={(e) => e.stopPropagation()}
                >
                  {(scene.status === "queued" || scene.status === "running") && (
                    <button
                      type="button"
                      className="icon-btn danger"
                      title="Cancel run"
                      onClick={() => onCancel(scene.id)}
                    >
                      <Square size={13} />
                    </button>
                  )}
                  {scene.image_url &&
                    scene.backend !== "imported" &&
                    scene.status !== "queued" &&
                    scene.status !== "running" && (
                      <button
                        type="button"
                        className="icon-btn"
                        title="Retry with different settings"
                        onClick={() => onRetry(scene)}
                      >
                        <RotateCcw size={14} />
                      </button>
                    )}
                  {scene.status === "completed" && scene.ply_url && (
                    <button
                      type="button"
                      className={`icon-btn ${compareIds.includes(scene.id) ? "active" : ""}`}
                      title={
                        compareIds.includes(scene.id)
                          ? "Remove from side-by-side compare"
                          : "Compare side by side (pick 2)"
                      }
                      onClick={() => onToggleCompare(scene)}
                    >
                      <Columns2 size={14} />
                    </button>
                  )}
                  <button
                    type="button"
                    className={`icon-btn fav-btn ${scene.favorite ? "on" : ""}`}
                    title={scene.favorite ? "Remove from favourites" : "Add to favourites"}
                    onClick={() => onToggleFavorite(scene)}
                  >
                    <Star size={14} fill={scene.favorite ? "currentColor" : "none"} />
                  </button>
                  <a
                    href={sceneDiagnosticsUrl(scene.id)}
                    download
                    className="icon-btn"
                    title="Download logs & diagnostics (.zip)"
                  >
                    <FileText size={14} />
                  </a>
                  {scene.ply_url && (
                    <a
                      href={scene.ply_url}
                      download={`${scene.name}.ply`}
                      className="icon-btn"
                      title="Download .ply"
                    >
                      <Download size={14} />
                    </a>
                  )}
                  <button
                    type="button"
                    className="icon-btn danger"
                    title="Delete scene"
                    onClick={() => onDelete(scene.id)}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
