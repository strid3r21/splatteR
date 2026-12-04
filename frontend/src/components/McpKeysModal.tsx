import React, { useEffect, useState } from "react";
import { Bot, Check, Copy, KeyRound, Loader2, Trash2, X } from "lucide-react";
import { createApiKey, listApiKeys, revokeApiKey, type ApiKeyInfo } from "../api";

/** Copy text, also on plain-HTTP LAN addresses where navigator.clipboard is missing. */
async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall through
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  const ok = document.execCommand("copy");
  ta.remove();
  return ok;
}

const CopyBlock: React.FC<{ label: string; text: string }> = ({ label, text }) => {
  const [copied, setCopied] = useState(false);
  return (
    <div className="field-group">
      <label>{label}</label>
      <div className="copy-block">
        <pre>{text}</pre>
        <button
          type="button"
          className="icon-btn"
          title="Copy"
          onClick={async () => {
            if (await copyText(text)) {
              setCopied(true);
              window.setTimeout(() => setCopied(false), 1500);
            }
          }}
        >
          {copied ? <Check size={14} /> : <Copy size={14} />}
        </button>
      </div>
    </div>
  );
};

const when = (iso: string | null) => (iso ? new Date(iso).toLocaleString() : "never");

/** Personal API keys for the MCP server: an agent using one acts as this user only. */
export const McpKeysModal: React.FC<{ username: string; onClose: () => void }> = ({ username, onClose }) => {
  const [keys, setKeys] = useState<ApiKeyInfo[]>([]);
  const [name, setName] = useState("");
  const [created, setCreated] = useState<ApiKeyInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const endpoint = `${window.location.origin}/mcp`;

  useEffect(() => {
    listApiKeys().then(setKeys).catch((e) => setError(e?.message || "Couldn't load your keys"));
  }, []);

  const create = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      const k = await createApiKey(name.trim() || "Agent");
      setCreated(k);
      setName("");
      setKeys(await listApiKeys());
    } catch (err: any) {
      setError(err?.message || "Couldn't create the key");
    } finally {
      setBusy(false);
    }
  };

  const revoke = async (k: ApiKeyInfo) => {
    if (!window.confirm(`Revoke "${k.name}"? Agents using it stop working at once.`)) return;
    try {
      await revokeApiKey(k.id);
      setKeys((prev) => prev.filter((x) => x.id !== k.id));
      if (created?.id === k.id) setCreated(null);
    } catch (err: any) {
      setError(err?.message || "Couldn't revoke the key");
    }
  };

  const token = created?.key ?? "spl_YOUR_KEY";
  const claudeCode = `claude mcp add --transport http splatter ${endpoint} --header "Authorization: Bearer ${token}"`;
  const json = JSON.stringify(
    { mcpServers: { splatter: { type: "http", url: endpoint, headers: { Authorization: `Bearer ${token}` } } } },
    null,
    2,
  );

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div className="modal-title">
            <Bot size={18} className="accent-icon" />
            <span>MCP server for AI agents</span>
          </div>
          <button className="icon-btn" onClick={onClose} title="Close">
            <X size={16} />
          </button>
        </div>
        <p className="field-hint" style={{ marginBottom: 12 }}>
          Connect an AI agent (Claude Code, Claude Desktop, any MCP client) to splatteR so it can turn images into splats
          for you. An agent using one of your keys acts as <b>{username}</b> only: its splats go to your gallery and no
          one else's, and it can only see your scenes.
        </p>
        {error && <div className="login-error">{error}</div>}

        <CopyBlock label="Server URL" text={endpoint} />

        <form className="modal-form" onSubmit={create}>
          <div className="section-label">New key</div>
          <div className="field-row">
            <input
              placeholder="Name, e.g. Claude Code on my laptop"
              value={name}
              maxLength={60}
              onChange={(e) => setName(e.target.value)}
            />
            <button type="submit" className="secondary-btn" style={{ whiteSpace: "nowrap" }} disabled={busy}>
              {busy ? <Loader2 size={14} className="spin" /> : <KeyRound size={14} />}
              <span>Create key</span>
            </button>
          </div>
        </form>

        {created?.key && (
          <div className="modal-notice" style={{ marginTop: 12 }}>
            Copy this key now. splatteR keeps only a hash, so it can't show it again.
          </div>
        )}
        {created?.key && <CopyBlock label={`Key "${created.name}"`} text={created.key} />}

        <div className="section-label" style={{ marginTop: 14 }}>
          Connect {created?.key ? "with the new key" : "(put your key in place of spl_YOUR_KEY)"}
        </div>
        <CopyBlock label="Claude Code" text={claudeCode} />
        <CopyBlock label="JSON config (Claude Desktop, Cursor and others)" text={json} />

        <div className="section-label" style={{ marginTop: 14 }}>
          Your keys
        </div>
        <div className="user-list">
          {keys.length === 0 && <p className="field-hint">No keys yet.</p>}
          {keys.map((k) => (
            <div key={k.id} className="user-row">
              <div className="user-row-info" style={{ flexWrap: "wrap" }}>
                <span className="user-row-name">{k.name}</span>
                <span className="mini-tag">{k.hint}</span>
                <span className="hud-meta">last used {when(k.last_used_at)}</span>
              </div>
              <div className="user-row-actions">
                <button className="icon-btn danger" title="Revoke" onClick={() => void revoke(k)}>
                  <Trash2 size={14} />
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
