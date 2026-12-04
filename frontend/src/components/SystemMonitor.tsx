// Live GPU / CPU / RAM / disk overlay (toggled from the top bar).
import React, { useEffect, useRef, useState } from "react";
import { Activity, X } from "lucide-react";

interface GpuJob {
  name: string;
  backend: string;
  stage: string;
  progress: number | null;
}

interface GpuStat {
  index: number;
  id?: string;
  node?: string | null;
  enabled?: boolean;
  name: string;
  util_pct: number;
  mem_used_mb: number;
  mem_total_mb: number;
  temp_c: number | null;
  power_w: number | null;
  power_limit_w: number | null;
  fan_pct: number | null;
  jobs: GpuJob[];
  queued: number;
}

interface Stats {
  gpus: GpuStat[];
  cpu: { pct: number; cores: number; load_avg: number[] | null };
  ram: {
    used_gb: number;
    total_gb: number;
    available_gb: number;
    zfs_arc_gb?: number;
    swap_used_gb: number;
    swap_total_gb: number;
  };
  container_mem: { used_gb: number; limit_gb: number | null } | null;
  disks: { label: string; path: string; free_gb: number; total_gb: number }[];
}

const POLL_MS = 1500;
const HISTORY = 80; // ~2 minutes of samples

const level = (pct: number) => (pct >= 90 ? "crit" : pct >= 70 ? "warn" : "ok");

const Bar: React.FC<{ label: string; pct: number; text: string; title?: string }> = ({ label, pct, text, title }) => (
  <div className="mon-row" title={title}>
    <span className="mon-label">{label}</span>
    <div className="mon-bar">
      <div className={`mon-fill ${level(pct)}`} style={{ width: `${Math.max(0, Math.min(100, pct))}%` }} />
    </div>
    <span className="mon-value">{text}</span>
  </div>
);

const Spark: React.FC<{ values: number[] }> = ({ values }) => {
  if (values.length < 2) return <div className="mon-spark" />;
  const pts = values
    .map((v, i) => `${(i / (HISTORY - 1)) * 100},${30 - (Math.max(0, Math.min(100, v)) / 100) * 30}`)
    .join(" ");
  return (
    <svg className="mon-spark" viewBox="0 0 100 30" preserveAspectRatio="none" aria-hidden>
      <polyline points={pts} fill="none" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
    </svg>
  );
};

const gb = (v: number) => (v >= 100 ? v.toFixed(0) : v.toFixed(1));

export const SystemMonitor: React.FC<{ onClose: () => void }> = ({ onClose }) => {
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);
  const history = useRef<Record<string, number[]>>({});

  useEffect(() => {
    let alive = true;
    let timer = 0;
    const push = (key: string, v: number) => {
      const h = (history.current[key] ??= []);
      h.push(v);
      if (h.length > HISTORY) h.shift();
    };
    const poll = async () => {
      if (document.visibilityState === "visible") {
        try {
          const res = await fetch("/api/system/stats");
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const s: Stats = await res.json();
          if (!alive) return;
          s.gpus.forEach((g) => push(`gpu:${g.id ?? g.index}`, g.util_pct));
          push("cpu", s.cpu.pct);
          setStats(s);
          setError(null);
        } catch (err: any) {
          if (alive) setError(err?.message || "Stats unavailable");
        }
      }
      if (alive) timer = window.setTimeout(poll, POLL_MS);
    };
    void poll();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, []);

  const ramPct = stats ? (stats.ram.used_gb / stats.ram.total_gb) * 100 : 0;
  const cm = stats?.container_mem;

  return (
    <div className="sys-monitor" role="status" aria-live="off">
      <div className="mon-head">
        <Activity size={14} />
        <span>System</span>
        <button className="icon-btn mon-close" onClick={onClose} title="Hide monitor">
          <X size={13} />
        </button>
      </div>
      {!stats && !error && <div className="mon-note">Loading…</div>}
      {error && <div className="mon-note">{error}</div>}
      {stats && (
        <>
          {stats.gpus.length === 0 && <div className="mon-note">No NVIDIA GPU visible</div>}
          {stats.gpus.map((g) => {
            const memPct = (g.mem_used_mb / Math.max(1, g.mem_total_mb)) * 100;
            const extras = [
              g.temp_c != null ? `${g.temp_c.toFixed(0)}°C` : null,
              g.power_w != null ? `${g.power_w.toFixed(0)}${g.power_limit_w ? `/${g.power_limit_w.toFixed(0)}` : ""} W` : null,
              g.fan_pct != null ? `fan ${g.fan_pct.toFixed(0)}%` : null,
            ].filter(Boolean);
            return (
              <div className="mon-section" key={g.id ?? g.index}>
                <div className="mon-title">
                  <span>
                    {g.node ? `${g.node} · ` : ""}GPU {g.index}
                    {g.enabled === false ? " (off)" : ""}
                  </span>
                  <span className="mon-sub">{g.name.replace(/^NVIDIA (GeForce )?/, "")}</span>
                </div>
                <Bar label="Load" pct={g.util_pct} text={`${g.util_pct.toFixed(0)}%`} />
                <Spark values={history.current[`gpu:${g.id ?? g.index}`] ?? []} />
                <Bar
                  label="VRAM"
                  pct={memPct}
                  text={`${gb(g.mem_used_mb / 1024)}/${gb(g.mem_total_mb / 1024)} GB`}
                />
                {extras.length > 0 && <div className="mon-meta">{extras.join(" · ")}</div>}
                {g.jobs.map((j, i) => (
                  <div className="mon-job" key={i} title={j.stage}>
                    {j.backend}: {j.name}
                    {j.progress != null ? ` · ${j.progress}%` : ""}
                  </div>
                ))}
                {g.queued > 0 && <div className="mon-meta">{g.queued} queued</div>}
              </div>
            );
          })}

          <div className="mon-section">
            <div className="mon-title">
              <span>CPU</span>
              <span className="mon-sub">
                {stats.cpu.cores} threads
                {stats.cpu.load_avg ? ` · load ${stats.cpu.load_avg[0].toFixed(1)}` : ""}
              </span>
            </div>
            <Bar label="Use" pct={stats.cpu.pct} text={`${stats.cpu.pct.toFixed(0)}%`} />
            <Spark values={history.current.cpu ?? []} />
          </div>

          <div className="mon-section">
            <div className="mon-title">
              <span>Memory</span>
            </div>
            <Bar
              label="RAM"
              pct={ramPct}
              text={`${gb(stats.ram.used_gb)}/${gb(stats.ram.total_gb)} GB`}
              title={
                `${gb(stats.ram.available_gb)} GB available on the host` +
                (stats.ram.zfs_arc_gb ? ` (incl. ${gb(stats.ram.zfs_arc_gb)} GB of reclaimable ZFS cache)` : "")
              }
            />
            {cm && cm.limit_gb != null && (
              <Bar
                label="Limit"
                pct={(cm.used_gb / cm.limit_gb) * 100}
                text={`${gb(cm.used_gb)}/${gb(cm.limit_gb)} GB`}
                title="This container's memory use against its --memory limit"
              />
            )}
            {stats.ram.swap_total_gb > 0 && (
              <Bar
                label="Swap"
                pct={(stats.ram.swap_used_gb / stats.ram.swap_total_gb) * 100}
                text={`${gb(stats.ram.swap_used_gb)}/${gb(stats.ram.swap_total_gb)} GB`}
              />
            )}
          </div>

          <div className="mon-section">
            <div className="mon-title">
              <span>Disk</span>
            </div>
            {stats.disks.map((d) => (
              <Bar
                key={d.label}
                label={d.label === "Model cache" ? "Cache" : "Scenes"}
                pct={((d.total_gb - d.free_gb) / Math.max(1, d.total_gb)) * 100}
                text={`${gb(d.free_gb)} GB free`}
                title={`${d.label} (${d.path}): ${gb(d.free_gb)} of ${gb(d.total_gb)} GB free`}
              />
            ))}
          </div>
        </>
      )}
    </div>
  );
};
