import React, { useState } from "react";
import { Box, Loader2, LogIn } from "lucide-react";
import { login } from "../api";
import type { UserInfo } from "../types";

interface LoginScreenProps {
  onSuccess: (user: UserInfo) => void;
}

export const LoginScreen: React.FC<LoginScreenProps> = ({ onSuccess }) => {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const user = await login(username.trim(), password);
      onSuccess(user);
    } catch (err: any) {
      setError(err?.message || "Invalid username or password");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="login-shell">
      <form className="login-card" onSubmit={handleSubmit}>
        <div className="login-brand">
          <Box size={28} className="accent-icon" />
          <h1>splatteR</h1>
        </div>
        <p className="login-sub">Sign in to access your 3D Gaussian Splats</p>

        {error && <div className="login-error">{error}</div>}

        <div className="field-group">
          <label htmlFor="login-user">Username</label>
          <input
            id="login-user"
            type="text"
            autoComplete="username"
            autoFocus
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="admin"
            required
          />
        </div>

        <div className="field-group">
          <label htmlFor="login-pass">Password</label>
          <input
            id="login-pass"
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="••••••••"
            required
          />
        </div>

        <button
          type="submit"
          className="primary-btn"
          disabled={submitting || !username.trim() || !password}
        >
          {submitting ? (
            <>
              <Loader2 size={16} className="spin" />
              <span>Signing in...</span>
            </>
          ) : (
            <>
              <LogIn size={16} />
              <span>Sign In</span>
            </>
          )}
        </button>
        {(window as any).SplatterApp && (
          <button
            type="button"
            className="text-link"
            style={{ marginTop: 12, background: "none", border: "none", cursor: "pointer" }}
            onClick={() => (window as any).SplatterApp.changeServer()}
          >
            Connected to {(window as any).SplatterApp.server()} · change server
          </button>
        )}
      </form>
    </div>
  );
};
