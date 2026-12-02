import React, { useEffect, useState } from "react";
import { ChevronRight, Film, Folder, HardDrive, Image as ImageIcon, Loader2, X } from "lucide-react";
import { listMedia, mediaThumbUrl, type MediaListing } from "../api";

export interface MediaPick {
  path: string;
  name: string;
  kind: "image" | "video";
  size: number;
}

interface Props {
  onClose: () => void;
  onPick: (pick: MediaPick) => void;
}

const fmtSize = (b: number) => (b > 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.round(b / 1e3)} KB`);

/** Browse the server's mounted media folder (read-only) and pick a photo or video. */
export const MediaBrowser: React.FC<Props> = ({ onClose, onPick }) => {
  const [path, setPath] = useState<string>(() => localStorage.getItem("splatter.mediaPath") ?? "");
  const [data, setData] = useState<MediaListing | null>(null);
  const [offset, setOffset] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [filter, setFilter] = useState<"all" | "image" | "video">("all");

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    listMedia(path, offset)
      .then((d) => {
        if (cancelled) return;
        setData(d);
        localStorage.setItem("splatter.mediaPath", d.path);
      })
      .catch((err) => {
        if (cancelled) return;
        if (path) setPath(""); // remembered folder gone: back to the top
        else setError(err?.message || "Could not open the media folder.");
      })
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [path, offset]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const go = (p: string) => {
    setOffset(0);
    setPath(p);
  };
  const crumbs = (data?.path ?? "").split("/").filter(Boolean);
  const files = (data?.files ?? []).filter((f) => filter === "all" || f.kind === filter);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="media-modal" onClick={(e) => e.stopPropagation()}>
        <div className="media-head">
          <HardDrive size={16} />
          <div className="media-crumbs">
            <button onClick={() => go("")}>Server folder</button>
            {crumbs.map((c, i) => (
              <React.Fragment key={i}>
                <ChevronRight size={12} />
                <button onClick={() => go(crumbs.slice(0, i + 1).join("/"))}>{c}</button>
              </React.Fragment>
            ))}
          </div>
          <div className="segmented media-filter">
            {(["all", "image", "video"] as const).map((f) => (
              <button key={f} type="button" className={filter === f ? "active" : ""} onClick={() => setFilter(f)}>
                {f === "all" ? "All" : f === "image" ? "Photos" : "Videos"}
              </button>
            ))}
          </div>
          <button className="icon-btn" onClick={onClose} title="Close">
            <X size={16} />
          </button>
        </div>

        {error && <div className="media-empty">{error}</div>}
        {loading && !data && (
          <div className="media-empty">
            <Loader2 size={18} className="spin" />
          </div>
        )}

        {data && (
          <div className="media-body">
            {data.dirs.length > 0 && (
              <div className="media-dirs">
                {data.dirs.map((d) => (
                  <button key={d} className="media-dir" onClick={() => go(data.path ? `${data.path}/${d}` : d)}>
                    <Folder size={15} />
                    <span>{d}</span>
                  </button>
                ))}
              </div>
            )}
            {files.length === 0 && data.dirs.length === 0 && (
              <div className="media-empty">No photos or videos here.</div>
            )}
            <div className="media-grid">
              {files.map((f) => {
                const rel = data.path ? `${data.path}/${f.name}` : f.name;
                return (
                  <button
                    key={f.name}
                    className="media-item"
                    title={`${f.name} · ${fmtSize(f.size)}`}
                    onClick={() => onPick({ path: rel, name: f.name, kind: f.kind, size: f.size })}
                  >
                    <img src={mediaThumbUrl(rel)} alt="" loading="lazy" />
                    <span className="media-kind">{f.kind === "video" ? <Film size={12} /> : <ImageIcon size={12} />}</span>
                    <span className="media-name">{f.name}</span>
                  </button>
                );
              })}
            </div>
            {data.total_files > data.offset + data.files.length || data.offset > 0 ? (
              <div className="media-pager">
                <button className="secondary-btn" disabled={data.offset === 0} onClick={() => setOffset(Math.max(0, data.offset - 300))}>
                  Newer
                </button>
                <span>
                  {data.offset + 1}–{data.offset + data.files.length} of {data.total_files}
                </span>
                <button
                  className="secondary-btn"
                  disabled={data.offset + data.files.length >= data.total_files}
                  onClick={() => setOffset(data.offset + 300)}
                >
                  Older
                </button>
              </div>
            ) : null}
          </div>
        )}
      </div>
    </div>
  );
};
