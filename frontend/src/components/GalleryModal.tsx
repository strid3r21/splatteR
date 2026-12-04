// Full gallery: search, filter (type / method / status / favourites), sort, manage.
import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Ban,
  CheckCircle2,
  CheckSquare,
  Clock,
  Columns2,
  Download,
  FileText,
  Film,
  Image as ImageIcon,
  Images,
  Loader2,
  Pencil,
  RotateCcw,
  Search,
  Star,
  Trash2,
  X,
} from "lucide-react";
import type { BackendInfo, SceneRecord } from "../types";
import { sceneDiagnosticsUrl } from "../api";

type SortKey = "newest" | "oldest" | "name" | "duration" | "size";
type KindFilter = "all" | "image" | "video";
type StatusFilter = "all" | "completed" | "active" | "failed";

interface GalleryModalProps {
  scenes: SceneRecord[];
  backends: BackendInfo[];
  selectedSceneId: string | null;
  compareIds: string[];
  onClose: () => void;
  /** opened scene + the visible list (in its current filter / sort order) for next / previous */
  onOpen: (scene: SceneRecord, ids: string[]) => void;
  /** scroll this scene's card into view when the gallery opens */
  focusId?: string | null;
  onToggleCompare: (scene: SceneRecord) => void;
  onRetry: (scene: SceneRecord) => void;
  onDelete: (sceneIds: string[]) => Promise<void>;
  onUpdate: (sceneId: string, patch: { name?: string; favorite?: boolean }) => Promise<void>;
}

const formatBytes = (b?: number | null) =>
  !b ? "" : b < 1024 * 1024 ? `${(b / 1024).toFixed(0)} KB` : `${(b / (1024 * 1024)).toFixed(1)} MB`;

const formatDate = (iso: string) => {
  const d = new Date(iso);
  return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
};

const sizeOf = (s: SceneRecord) => s.ply_size_bytes ?? s.video_size_bytes ?? 0;

const STORAGE_KEY = "splatter.galleryView";

export const GalleryModal: React.FC<GalleryModalProps> = ({
  scenes,
  backends,
  selectedSceneId,
  compareIds,
  onClose,
  onOpen,
  onToggleCompare,
  onRetry,
  onDelete,
  onUpdate,
  focusId,
}) => {
  // Filters/sort are remembered per browser
  const saved = useMemo(() => {
    try {
      return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    } catch {
      return {};
    }
  }, []);
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState<KindFilter>(saved.kind ?? "all");
  const [method, setMethod] = useState<string>(saved.method ?? "all");
  const [status, setStatus] = useState<StatusFilter>(saved.status ?? "all");
  const [favOnly, setFavOnly] = useState<boolean>(saved.favOnly ?? false);
  const [sort, setSort] = useState<SortKey>(saved.sort ?? "newest");
  const [selecting, setSelecting] = useState(false);
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [renaming, setRenaming] = useState<string | null>(null);
  const [renameText, setRenameText] = useState("");
  const [busy, setBusy] = useState(false);
  const searchRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ kind, method, status, favOnly, sort }));
  }, [kind, method, status, favOnly, sort]);

  // Focus the search box once on open, and only with a mouse: on phones and Quest that
  // would pop the keyboard up (and this effect re-runs on every parent render).
  useEffect(() => {
    if (window.matchMedia?.("(pointer: fine)").matches && !window.matchMedia("(pointer: coarse)").matches) {
      searchRef.current?.focus();
    }
  }, []);
  // Coming back from a scene: show its card
  useEffect(() => {
    if (!focusId) return;
    const t = window.setTimeout(() => {
      const el = document.querySelector(`[data-gallery-id="${focusId}"]`);
      el?.scrollIntoView({ block: "center" });
      el?.classList.add("returned");
      window.setTimeout(() => el?.classList.remove("returned"), 1200);
    }, 30);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Tapping anything else (filters, sort, cards) puts the keyboard away
  const dropSearchFocus = (e: React.PointerEvent) => {
    if (e.target !== searchRef.current && document.activeElement === searchRef.current) searchRef.current?.blur();
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !renaming) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, renaming]);

  const RETIRED: Record<string, string> = {
    imported: "Imported .ply",
    composite: "Combined splat",
    seva_orbit: "SEVA 360° (retired)",
    flashworld: "FlashWorld 3D Scene (retired)",
    demo: "Quick Preview (retired)",
    trellis: "TRELLIS (retired)",
  };
  const methodName = (id: string) => backends.find((b) => b.id === id)?.name ?? RETIRED[id] ?? id;
  const methods = useMemo(() => [...new Set(scenes.map((s) => s.backend))].sort(), [scenes]);

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = scenes.filter((s) => {
      if (kind !== "all" && (s.kind ?? "image") !== kind) return false;
      if (method !== "all" && s.backend !== method) return false;
      if (favOnly && !s.favorite) return false;
      if (status === "completed" && s.status !== "completed") return false;
      if (status === "active" && s.status !== "queued" && s.status !== "running") return false;
      if (status === "failed" && s.status !== "failed" && s.status !== "cancelled") return false;
      if (q) {
        const hay = `${s.name} ${s.id} ${methodName(s.backend)} ${String(s.params?.prompt ?? "")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    const by: Record<SortKey, (a: SceneRecord, b: SceneRecord) => number> = {
      newest: (a, b) => b.created_at.localeCompare(a.created_at),
      oldest: (a, b) => a.created_at.localeCompare(b.created_at),
      name: (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" }),
      duration: (a, b) => (b.duration_seconds ?? -1) - (a.duration_seconds ?? -1),
      size: (a, b) => sizeOf(b) - sizeOf(a),
    };
    // favourites float to the top within any sort
    return list.sort((a, b) => Number(!!b.favorite) - Number(!!a.favorite) || by[sort](a, b));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scenes, query, kind, method, status, favOnly, sort, backends]);

  const togglePick = (id: string) =>
    setPicked((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const deletePicked = async () => {
    const ids = [...picked];
    if (!ids.length) return;
    if (!window.confirm(`Delete ${ids.length} scene${ids.length > 1 ? "s" : ""}? This cannot be undone.`)) return;
    setBusy(true);
    try {
      await onDelete(ids);
      setPicked(new Set());
      setSelecting(false);
    } finally {
      setBusy(false);
    }
  };

  const commitRename = async (id: string) => {
    const name = renameText.trim();
    setRenaming(null);
    if (name && name !== scenes.find((s) => s.id === id)?.name) await onUpdate(id, { name });
  };

  const statusBadge = (s: SceneRecord) => {
    switch (s.status) {
      case "completed":
        return (
          <span className="status-ok">
            <CheckCircle2 size={11} /> {s.duration_seconds != null ? `${Math.round(s.duration_seconds)}s` : "Done"}
          </span>
        );
      case "running":
        return (
          <span className="status-run">
            <Loader2 size={11} className="spin" /> {s.progress ?? 0}%
          </span>
        );
      case "queued":
        return (
          <span className="status-run">
            <Clock size={11} /> Queued
          </span>
        );
      case "failed":
        return (
          <span className="status-err" title={s.error ?? undefined}>
            <AlertTriangle size={11} /> Failed
          </span>
        );
      default:
        return (
          <span className="status-cancel">
            <Ban size={11} /> Cancelled
          </span>
        );
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-card gallery-modal"
        onClick={(e) => e.stopPropagation()}
        onPointerDownCapture={dropSearchFocus}
        role="dialog"
        aria-label="Gallery"
      >
        <div className="modal-header">
          <div className="modal-title">
            <Images size={16} className="accent-icon" />
            <span>Gallery</span>
            <span className="gm-count">
              {visible.length} of {scenes.length}
            </span>
          </div>
          <button className="icon-btn" onClick={onClose} title="Close (Esc)">
            <X size={16} />
          </button>
        </div>

        <div className="gm-toolbar">
          <div className="gm-search">
            <Search size={14} />
            <input
              ref={searchRef}
              type="search"
              placeholder="Search name, ID, method or prompt…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") (e.target as HTMLInputElement).blur();
              }}
              enterKeyHint="search"
            />
          </div>
          <div className="segmented gm-kind">
            {(
              [
                ["all", "All", null],
                ["image", "Photos", <ImageIcon size={13} key="i" />],
                ["video", "Videos", <Film size={13} key="v" />],
              ] as const
            ).map(([k, label, icon]) => (
              <button key={k} type="button" className={kind === k ? "active" : ""} onClick={() => setKind(k)}>
                {icon}
                {label}
              </button>
            ))}
          </div>
          <select value={method} onChange={(e) => setMethod(e.target.value)} title="Method">
            <option value="all">All methods</option>
            {methods.map((m) => (
              <option key={m} value={m}>
                {methodName(m)}
              </option>
            ))}
          </select>
          <select value={status} onChange={(e) => setStatus(e.target.value as StatusFilter)} title="Status">
            <option value="all">Any status</option>
            <option value="completed">Completed</option>
            <option value="active">Running / queued</option>
            <option value="failed">Failed / cancelled</option>
          </select>
          <select value={sort} onChange={(e) => setSort(e.target.value as SortKey)} title="Sort">
            <option value="newest">Newest first</option>
            <option value="oldest">Oldest first</option>
            <option value="name">Name A–Z</option>
            <option value="duration">Longest run</option>
            <option value="size">Largest file</option>
          </select>
          <button
            type="button"
            className={`secondary-btn ${favOnly ? "active" : ""}`}
            onClick={() => setFavOnly((v) => !v)}
            title="Show favourites only"
          >
            <Star size={13} fill={favOnly ? "currentColor" : "none"} />
            <span>Favourites</span>
          </button>
          <button
            type="button"
            className={`secondary-btn ${selecting ? "active" : ""}`}
            onClick={() => {
              setSelecting((v) => !v);
              setPicked(new Set());
            }}
            title="Select several scenes"
          >
            <CheckSquare size={13} />
            <span>Select</span>
          </button>
        </div>

        {selecting && (
          <div className="gm-bulkbar">
            <span>{picked.size} selected</span>
            <button type="button" className="secondary-btn" onClick={() => setPicked(new Set(visible.map((s) => s.id)))}>
              Select all shown
            </button>
            <button type="button" className="secondary-btn" onClick={() => setPicked(new Set())}>
              Clear
            </button>
            <button
              type="button"
              className="secondary-btn danger"
              disabled={!picked.size || busy}
              onClick={() => void deletePicked()}
            >
              <Trash2 size={13} />
              <span>Delete selected</span>
            </button>
          </div>
        )}

        {visible.length === 0 ? (
          <div className="gallery-empty">No scenes match these filters.</div>
        ) : (
          <div className="gm-grid">
            {visible.map((s) => {
              const isPicked = picked.has(s.id);
              const comparing = compareIds.includes(s.id);
              return (
                <div
                  key={s.id}
                  className={`gm-card ${s.id === selectedSceneId ? "active" : ""} ${isPicked ? "picked" : ""}`}
                  data-gallery-id={s.id}
                  onClick={() => (selecting ? togglePick(s.id) : onOpen(s, visible.map((v) => v.id)))}
                >
                  <div className="gm-thumb">
                    {s.image_url ? <img src={s.image_url} alt="" loading="lazy" /> : <span className="ply-badge">.PLY</span>}
                    <span className="gm-kind-badge">{(s.kind ?? "image") === "video" ? <Film size={12} /> : <ImageIcon size={12} />}</span>
                    {selecting && <input type="checkbox" className="gm-check" checked={isPicked} readOnly />}
                    <button
                      type="button"
                      className={`gm-star ${s.favorite ? "on" : ""}`}
                      title={s.favorite ? "Remove from favourites" : "Add to favourites"}
                      onClick={(e) => {
                        e.stopPropagation();
                        void onUpdate(s.id, { favorite: !s.favorite });
                      }}
                    >
                      <Star size={15} fill={s.favorite ? "currentColor" : "none"} />
                    </button>
                  </div>
                  <div className="gm-body">
                    {renaming === s.id ? (
                      <input
                        className="gm-rename"
                        autoFocus
                        value={renameText}
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) => setRenameText(e.target.value)}
                        onBlur={() => void commitRename(s.id)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") void commitRename(s.id);
                          if (e.key === "Escape") setRenaming(null);
                        }}
                      />
                    ) : (
                      <div className="gm-name" title={`${s.name} · ID ${s.id}`}>
                        {s.name}
                      </div>
                    )}
                    <div className="gm-meta">
                      <span className="mini-tag">{methodName(s.backend)}</span>
                      {statusBadge(s)}
                    </div>
                    <div className="gm-meta gm-sub">
                      <span>{formatDate(s.created_at)}</span>
                      {sizeOf(s) > 0 && <span>{formatBytes(sizeOf(s))}</span>}
                    </div>
                    {!selecting && (
                      <div className="gm-actions" onClick={(e) => e.stopPropagation()}>
                        <button
                          type="button"
                          className="icon-btn"
                          title="Rename"
                          onClick={() => {
                            setRenameText(s.name);
                            setRenaming(s.id);
                          }}
                        >
                          <Pencil size={13} />
                        </button>
                        {s.status === "completed" && s.ply_url && (
                          <button
                            type="button"
                            className={`icon-btn ${comparing ? "active" : ""}`}
                            title={comparing ? "Remove from compare" : "Compare side by side (pick 2)"}
                            onClick={() => onToggleCompare(s)}
                          >
                            <Columns2 size={13} />
                          </button>
                        )}
                        {s.image_url && s.backend !== "imported" && s.status !== "queued" && s.status !== "running" && (
                          <button type="button" className="icon-btn" title="Retry with different settings" onClick={() => onRetry(s)}>
                            <RotateCcw size={13} />
                          </button>
                        )}
                        <a className="icon-btn" href={sceneDiagnosticsUrl(s.id)} download title="Download logs & diagnostics">
                          <FileText size={13} />
                        </a>
                        {s.ply_url && (
                          <a className="icon-btn" href={s.ply_url} download={`${s.name}.ply`} title="Download .ply">
                            <Download size={13} />
                          </a>
                        )}
                        <button
                          type="button"
                          className="icon-btn danger"
                          title="Delete"
                          onClick={() => {
                            if (window.confirm(`Delete “${s.name}”? This cannot be undone.`)) void onDelete([s.id]);
                          }}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
