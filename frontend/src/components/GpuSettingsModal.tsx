import React, { useCallback, useEffect, useState } from "react";
import { Cpu, Plus, RefreshCw, Trash2, X } from "lucide-react";
import { adminAddNode, adminGpus, adminRemoveNode, adminSetDisabledGpus } from "../api";
import type { GpuAdminView, GpuInfo } from "../types";

/** Admin: which GPUs generation may use (this server's and remote GPU nodes'), and the nodes. */
export const GpuSettingsModal: React.FC<{ onClose: () => void; onChanged?: () => void }> = ({ onClose, onChanged }) => {
  const [view, setView] = useState<GpuAdminView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState("");
  const [url, setUrl] = useState("http://");
  const [token, setToken] = useState("");

  const load = useCallback(async () => {
    try {
      setView(await adminGpus());
    } catch (err: any) {
      setError(err?.message || "Couldn't load the GPUs.");
    }
  }, []);
  useEffect(() => {
    void load();
    const t = window.setInterval(() => void load(), 5000); // node online / offline
    return () => window.clearInterval(t);
  }, [load]);

  const apply = async (fn: () => Promise<GpuAdminView>, ok?: string) => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      setView(await fn());
      if (ok) setNotice(ok);
      onChanged?.();
    } catch (err: any) {
      setError(err?.message || "That didn't work.");
    } finally {
      setBusy(false);
    }
  };

  const toggle = (g: GpuInfo) => {
    if (!view) return;
    const disabled = view.slots.filter((s) => s.enabled === false).map((s) => s.id);
    const next = g.enabled === false ? disabled.filter((id) => id !== g.id) : [...disabled, g.id];
    void apply(() => adminSetDisabledGpus(next));
  };

  const groups: { title: string; node: string | null; slots: GpuInfo[] }[] = [];
  if (view) {
    const local = view.slots.filter((s) => !s.node);
    groups.push({ title: "This server", node: null, slots: local });
    for (const n of view.nodes) groups.push({ title: n.name, node: n.name, slots: view.slots.filter((s) => s.node === n.name) });
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div className="modal-title">
            <Cpu size={18} className="accent-icon" />
            <span>GPUs</span>
          </div>
          <button className="icon-btn" onClick={onClose} title="Close">
            <X size={18} />
          </button>
        </div>

        {error && <div className="login-error">{error}</div>}
        {notice && <div className="modal-notice">{notice}</div>}

        <p className="field-hint">
          Ticked GPUs can run generations. <strong>Auto</strong> (the default in the upload form) picks the
          least busy ticked GPU that has the VRAM the method recommends, preferring this server's.
        </p>

        {groups.map((grp) => {
          const node = grp.node ? view?.nodes.find((n) => n.name === grp.node) : null;
          return (
            <div key={grp.title} style={{ marginTop: 12 }}>
              <div className="section-label gpu-group-head">
                <span>
                  {grp.title}
                  {node && <span className="hud-meta"> · {node.url}</span>}
                </span>
                {node && (
                  <span className="gpu-node-actions">
                    <span className={`mini-tag ${node.online ? "ok" : "bad"}`}>{node.online ? "online" : "offline"}</span>
                    <button
                      className="icon-btn danger"
                      title={`Remove ${node.name}`}
                      disabled={busy}
                      onClick={() => void apply(() => adminRemoveNode(node.name), `Removed ${node.name}.`)}
                    >
                      <Trash2 size={14} />
                    </button>
                  </span>
                )}
              </div>
              {node && !node.online && node.error && <div className="field-hint">{node.error}</div>}
              {grp.slots.length === 0 && (
                <div className="field-hint">{grp.node ? "No GPUs reported (yet)." : "No NVIDIA GPU on the server."}</div>
              )}
              {grp.slots.map((g) => (
                <label key={g.id} className="check-row">
                  <input type="checkbox" checked={g.enabled !== false} disabled={busy} onChange={() => toggle(g)} />
                  <span>
                    GPU {g.index}: {g.name.replace(/^NVIDIA (GeForce )?/, "")} · {(g.total_vram_mb / 1024).toFixed(0)} GB
                  </span>
                </label>
              ))}
            </div>
          );
        })}

        <form
          className="modal-form"
          style={{ marginTop: 18 }}
          onSubmit={(e) => {
            e.preventDefault();
            void apply(async () => {
              const v = await adminAddNode(name.trim(), url.trim(), token);
              setName("");
              setUrl("http://");
              setToken("");
              return v;
            }, `Connected to ${name.trim().toLowerCase()}.`);
          }}
        >
          <div className="section-label">Add a GPU node</div>
          <p className="field-hint">
            Another machine running the splatteR image in node mode (<code>SPLATTER_ROLE=node</code>, see the README).
            Its jobs get the photo / video, run on its GPU and send the splat back.
          </p>
          <div className="field-row">
            <input type="text" placeholder="Name, e.g. desktop" value={name} onChange={(e) => setName(e.target.value)} required />
            <input type="text" placeholder="http://192.168.1.20:8790" value={url} onChange={(e) => setUrl(e.target.value)} required />
          </div>
          <div className="field-row">
            <input
              type="password"
              placeholder="Node token (SPLATTER_NODE_TOKEN)"
              value={token}
              onChange={(e) => setToken(e.target.value)}
              required
            />
            <button type="submit" className="secondary-btn" disabled={busy} style={{ whiteSpace: "nowrap" }}>
              {busy ? <RefreshCw size={14} className="spin" /> : <Plus size={14} />}
              <span>Connect</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
