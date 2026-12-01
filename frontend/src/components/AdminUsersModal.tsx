import React, { useCallback, useEffect, useState } from "react";
import { KeyRound, Shield, Trash2, UserPlus, X } from "lucide-react";
import {
  adminCreateUser,
  adminDeleteUser,
  adminListUsers,
  adminSetPassword,
} from "../api";
import type { UserInfo } from "../types";

interface AdminUsersModalProps {
  currentUsername: string;
  onClose: () => void;
}

export const AdminUsersModal: React.FC<AdminUsersModalProps> = ({
  currentUsername,
  onClose,
}) => {
  const [users, setUsers] = useState<UserInfo[]>([]);
  const [newUsername, setNewUsername] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [newRole, setNewRole] = useState<"user" | "admin">("user");
  const [resetTarget, setResetTarget] = useState<string | null>(null);
  const [resetPassword, setResetPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadUsers = useCallback(async () => {
    try {
      const list = await adminListUsers();
      setUsers(list);
    } catch (err: any) {
      setError(err?.message || "Failed to load users.");
    }
  }, []);

  useEffect(() => {
    void loadUsers();
  }, [loadUsers]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setNotice(null);
    try {
      await adminCreateUser(newUsername.trim(), newPassword, newRole);
      setNotice(`Created user '${newUsername.trim().toLowerCase()}'.`);
      setNewUsername("");
      setNewPassword("");
      setNewRole("user");
      await loadUsers();
    } catch (err: any) {
      setError(err?.message || "Failed to create user.");
    }
  };

  const handleResetPassword = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!resetTarget) return;
    setError(null);
    setNotice(null);
    try {
      await adminSetPassword(resetTarget, resetPassword);
      setNotice(`Updated password for '${resetTarget}'.`);
      setResetTarget(null);
      setResetPassword("");
    } catch (err: any) {
      setError(err?.message || "Failed to update password.");
    }
  };

  const handleDelete = async (username: string) => {
    setError(null);
    setNotice(null);
    try {
      await adminDeleteUser(username);
      setNotice(`Deleted user '${username}'.`);
      await loadUsers();
    } catch (err: any) {
      setError(err?.message || "Failed to delete user.");
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div className="modal-title">
            <Shield size={18} className="accent-icon" />
            <span>Manage Users</span>
          </div>
          <button className="icon-btn" onClick={onClose} title="Close">
            <X size={18} />
          </button>
        </div>

        {error && <div className="login-error">{error}</div>}
        {notice && <div className="modal-notice">{notice}</div>}

        <form className="modal-form" onSubmit={handleCreate}>
          <div className="section-label">Add New User</div>
          <div className="field-row">
            <input
              type="text"
              placeholder="Username"
              value={newUsername}
              onChange={(e) => setNewUsername(e.target.value)}
              required
            />
            <input
              type="password"
              placeholder="Password (min 4 chars)"
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              required
            />
            <select
              value={newRole}
              onChange={(e) => setNewRole(e.target.value as "user" | "admin")}
            >
              <option value="user">User</option>
              <option value="admin">Admin</option>
            </select>
            <button type="submit" className="secondary-btn" style={{ whiteSpace: "nowrap" }}>
              <UserPlus size={14} />
              <span>Add</span>
            </button>
          </div>
        </form>

        <div className="section-label" style={{ marginTop: 16 }}>
          Existing Users ({users.length})
        </div>
        <div className="user-list">
          {users.map((u) => (
            <div key={u.username} className="user-row">
              <div className="user-row-info">
                <span className="user-row-name">{u.username}</span>
                <span className="mini-tag">{u.role}</span>
                <span className="hud-meta">{u.scene_count} splats</span>
              </div>
              <div className="user-row-actions">
                <button
                  type="button"
                  className="icon-btn"
                  title="Set password"
                  onClick={() => {
                    setResetTarget(u.username);
                    setResetPassword("");
                  }}
                >
                  <KeyRound size={14} />
                </button>
                {u.username !== currentUsername && (
                  <button
                    type="button"
                    className="icon-btn danger"
                    title="Delete user"
                    onClick={() => void handleDelete(u.username)}
                  >
                    <Trash2 size={14} />
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>

        {resetTarget && (
          <form className="modal-form" style={{ marginTop: 14 }} onSubmit={handleResetPassword}>
            <div className="section-label">Set Password for {resetTarget}</div>
            <div className="field-row">
              <input
                type="password"
                placeholder="New password"
                value={resetPassword}
                onChange={(e) => setResetPassword(e.target.value)}
                required
                autoFocus
              />
              <button type="submit" className="secondary-btn">
                Save
              </button>
              <button
                type="button"
                className="secondary-btn"
                onClick={() => setResetTarget(null)}
              >
                Cancel
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
};
