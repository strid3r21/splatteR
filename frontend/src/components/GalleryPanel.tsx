import React from "react";
import { AlertTriangle, CheckCircle2, Clock, Download, Loader2, Trash2 } from "lucide-react";
import type { SceneRecord } from "../types";

interface GalleryPanelProps {
  scenes: SceneRecord[];
  selectedSceneId: string | null;
  onSelect: (scene: SceneRecord) => void;
  onDelete: (sceneId: string) => void;
}

export const GalleryPanel: React.FC<GalleryPanelProps> = ({
  scenes,
  selectedSceneId,
  onSelect,
  onDelete,
}) => {
  return (
    <div className="panel-section gallery-section">
      <div className="section-label">
        Gallery ({scenes.length})
      </div>

      {scenes.length === 0 ? (
        <div className="gallery-empty">
          No scenes yet. Upload an image above to generate your first 3D Gaussian Splat.
        </div>
      ) : (
        <div className="gallery-list">
          {scenes.map((scene) => {
            const active = scene.id === selectedSceneId;
            return (
              <div
                key={scene.id}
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
                  <div className="gallery-name" title={scene.name}>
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
                      <span className="status-err">
                        <AlertTriangle size={11} /> Failed
                      </span>
                    )}
                  </div>
                </div>

                <div
                  className="gallery-actions"
                  onClick={(e) => e.stopPropagation()}
                >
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
