import React, { useEffect, useState } from "react";
import { Delete, Loader2, Lock, X } from "lucide-react";
import { setPin, verifyPin } from "../api";
import type { UserInfo } from "../types";

/** Full-screen PIN pad covering the app (big keys: fingers and Quest controllers). */
export const LockScreen: React.FC<{ username: string; onUnlock: () => void; onSignOut: () => void }> = ({
  username,
  onUnlock,
  onSignOut,
}) => {
  const [pin, setPinText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (value: string) => {
    if (value.length < 4 || busy) return;
    setBusy(true);
    try {
      const r = await verifyPin(value);
      if (r.result === "ok") onUnlock();
      else if (r.result === "signed-out") onSignOut();
      else {
        setError(r.message || "Wrong PIN");
        setPinText("");
      }
    } catch {
      setError("Can't reach the server");
    } finally {
      setBusy(false);
    }
  };

  const press = (d: string) => {
    if (busy) return;
    setError(null);
    setPinText((p) => (p.length < 8 ? p + d : p));
  };

  // a hardware / Bluetooth keyboard works too
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (/^\d$/.test(e.key)) press(e.key);
      else if (e.key === "Backspace") setPinText((p) => p.slice(0, -1));
      else if (e.key === "Enter") void submit(pin);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <div className="lock-screen" role="dialog" aria-label="splatteR is locked">
      <div className="lock-card">
        <Lock size={26} className="accent-icon" />
        <h2>Enter your PIN</h2>
        <p className="lock-user">{username}</p>
        <div className={`lock-dots ${error ? "shake" : ""}`} aria-live="polite">
          {Array.from({ length: Math.max(4, pin.length) }, (_, i) => (
            <span key={i} className={i < pin.length ? "on" : ""} />
          ))}
        </div>
        <div className="lock-error">{busy ? <Loader2 size={16} className="spin" /> : error}</div>
        <div className="lock-pad">
          {["1", "2", "3", "4", "5", "6", "7", "8", "9"].map((d) => (
            <button key={d} type="button" onClick={() => press(d)}>
              {d}
            </button>
          ))}
          <button type="button" className="lock-aux" onClick={() => setPinText((p) => p.slice(0, -1))} title="Delete">
            <Delete size={22} />
          </button>
          <button type="button" onClick={() => press("0")}>
            0
          </button>
          <button
            type="button"
            className="lock-aux lock-go"
            disabled={pin.length < 4 || busy}
            onClick={() => void submit(pin)}
          >
            OK
          </button>
        </div>
        <button type="button" className="text-link lock-signout" onClick={onSignOut}>
          Forgot it? Sign out and sign in with your password
        </button>
      </div>
    </div>
  );
};

/** Set, change or remove the PIN. */
export const PinSettingsModal: React.FC<{
  user: UserInfo;
  onClose: () => void;
  onChanged: (u: UserInfo) => void;
}> = ({ user, onClose, onChanged }) => {
  const [password, setPassword] = useState("");
  const [pin, setPinText] = useState("");
  const [pin2, setPin2] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const enabled = Boolean(user.pin_enabled);
  const digits = (v: string) => v.replace(/\D/g, "").slice(0, 8);

  const save = async (remove: boolean) => {
    setError(null);
    if (!remove) {
      if (pin.length < 4) return setError("The PIN must be 4 to 8 digits.");
      if (pin !== pin2) return setError("The two PINs don't match.");
    }
    setBusy(true);
    try {
      onChanged(await setPin(password, remove ? null : pin));
      onClose();
    } catch (e: any) {
      setError(e?.message || "Couldn't save the PIN");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <form
        className="modal-card"
        onClick={(e) => e.stopPropagation()}
        onSubmit={(e) => {
          e.preventDefault();
          void save(false);
        }}
      >
        <div className="modal-header">
          <div className="modal-title">
            <Lock size={16} className="accent-icon" />
            <span>App lock PIN</span>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} title="Close">
            <X size={16} />
          </button>
        </div>
        <p className="field-hint" style={{ marginBottom: 12 }}>
          On phones, the splatteR app and Quest, splatteR hides everything and asks for this PIN when it starts and
          whenever you switch away from it. The PIN belongs to your account ({user.username}), so it applies on all
          your devices. {enabled ? "A PIN is set." : "No PIN is set."}
        </p>
        {error && <div className="login-error">{error}</div>}
        <div className="field-group">
          <label htmlFor="pin-pass">Your password (to confirm)</label>
          <input
            id="pin-pass"
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </div>
        <div className="field-group">
          <label htmlFor="pin-new">{enabled ? "New PIN" : "PIN"} (4–8 digits)</label>
          <input
            id="pin-new"
            type="password"
            inputMode="numeric"
            autoComplete="off"
            value={pin}
            onChange={(e) => setPinText(digits(e.target.value))}
          />
        </div>
        <div className="field-group">
          <label htmlFor="pin-again">PIN again</label>
          <input
            id="pin-again"
            type="password"
            inputMode="numeric"
            autoComplete="off"
            value={pin2}
            onChange={(e) => setPin2(digits(e.target.value))}
          />
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button type="submit" className="primary-btn" style={{ flex: 1 }} disabled={busy || !password}>
            {busy ? <Loader2 size={16} className="spin" /> : <Lock size={16} />}
            <span>{enabled ? "Change PIN" : "Set PIN"}</span>
          </button>
          {enabled && (
            <button
              type="button"
              className="secondary-btn danger"
              disabled={busy || !password}
              onClick={() => void save(true)}
            >
              Remove PIN
            </button>
          )}
        </div>
      </form>
    </div>
  );
};
