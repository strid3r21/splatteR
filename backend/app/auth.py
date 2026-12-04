"""Multi-user authentication, scrypt password hashing, and signed session cookies."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .config import settings

COOKIE_NAME = "splatter_session"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 14  # 14 days


API_KEY_PREFIX = "spl_"


class ApiKey(BaseModel):
    """A personal API key (for the MCP server and scripts). Only a hash is stored."""

    id: str
    name: str
    hash: str  # sha256 of the secret part (the secret is 32 random bytes)
    created_at: datetime
    last_used_at: datetime | None = None


class PublicApiKey(BaseModel):
    id: str
    name: str
    created_at: datetime
    last_used_at: datetime | None = None
    hint: str  # "spl_ab12cd34_…" so the user can tell keys apart


class UserRecord(BaseModel):
    username: str
    role: Literal["admin", "user"] = "user"
    password_hash: str
    created_at: datetime
    # app lock PIN (phones / headsets ask for it whenever the app comes back)
    pin_hash: str | None = None
    api_keys: list[ApiKey] = []


class PublicUser(BaseModel):
    username: str
    role: Literal["admin", "user"]
    created_at: datetime
    scene_count: int = 0
    pin_enabled: bool = False


def _hash_password(password: str, salt_hex: str | None = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256$200000${salt.hex()}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iters_s, salt_hex, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iters = int(iters_s)
        salt = bytes.fromhex(salt_hex)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


class UserStore:
    """File-backed user store in DATA_DIR/users.json with signed session tokens."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self._data_dir = data_dir or settings.DATA_DIR
        self._users_path = self._data_dir / "users.json"
        # v2: the v1 secret was readable via a path-traversal bug in the SPA route, so it is
        # discarded (invalidating any cookie forged with it) and a fresh one generated.
        self._secret_path = self._data_dir / ".session_secret.v2"
        legacy_secret = self._data_dir / ".session_secret"
        self._lock = threading.Lock()
        self._data_dir.mkdir(parents=True, exist_ok=True)
        try:
            legacy_secret.unlink(missing_ok=True)
        except Exception:
            pass
        self._secret = self._load_or_create_secret()
        self._bootstrap_admin()

    def _load_or_create_secret(self) -> bytes:
        if settings.SESSION_SECRET:
            return settings.SESSION_SECRET.encode("utf-8")
        if self._secret_path.exists():
            raw = self._secret_path.read_text(encoding="utf-8").strip()
            if raw:
                return raw.encode("utf-8")
        secret = secrets.token_hex(32)
        self._secret_path.write_text(secret, encoding="utf-8")
        try:
            self._secret_path.chmod(0o600)
        except Exception:
            pass
        return secret.encode("utf-8")

    def _read_users(self) -> dict[str, UserRecord]:
        if not self._users_path.exists():
            return {}
        try:
            raw = json.loads(self._users_path.read_text(encoding="utf-8"))
            return {k: UserRecord.model_validate(v) for k, v in raw.items()}
        except Exception:
            return {}

    def _write_users(self, users: dict[str, UserRecord]) -> None:
        payload = {k: v.model_dump(mode="json") for k, v in users.items()}
        tmp = self._users_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self._users_path)

    def _bootstrap_admin(self) -> None:
        admin_user = settings.ADMIN_USER.strip().lower()
        admin_pass = settings.ADMIN_PASSWORD
        if not admin_user:
            return
        with self._lock:
            users = self._read_users()
            existing = users.get(admin_user)
            if existing is None:
                users[admin_user] = UserRecord(
                    username=admin_user,
                    role="admin",
                    password_hash=_hash_password(admin_pass),
                    created_at=datetime.now(timezone.utc),
                )
                self._write_users(users)
            elif settings.ADMIN_PASSWORD_EXPLICIT:
                # Sync admin password when explicitly provided via env/Unraid template
                if not _verify_password(admin_pass, existing.password_hash):
                    existing.password_hash = _hash_password(admin_pass)
                    existing.role = "admin"
                    users[admin_user] = existing
                    self._write_users(users)

    def authenticate(self, username: str, password: str) -> UserRecord | None:
        uname = username.strip().lower()
        users = self._read_users()
        rec = users.get(uname)
        if rec is None:
            return None
        if not _verify_password(password, rec.password_hash):
            return None
        return rec

    def get_user(self, username: str) -> UserRecord | None:
        return self._read_users().get(username.strip().lower())

    def list_users(self) -> list[UserRecord]:
        users = list(self._read_users().values())
        users.sort(key=lambda u: (0 if u.role == "admin" else 1, u.username))
        return users

    def create_user(
        self, username: str, password: str, role: Literal["admin", "user"] = "user"
    ) -> UserRecord:
        uname = username.strip().lower()
        if not uname or len(uname) < 2 or len(uname) > 32:
            raise ValueError("Username must be 2–32 characters.")
        if not all(c.isalnum() or c in ("_", "-", ".") for c in uname):
            raise ValueError("Username may only contain letters, numbers, _, -, and .")
        if len(password) < 4:
            raise ValueError("Password must be at least 4 characters.")

        with self._lock:
            users = self._read_users()
            if uname in users:
                raise ValueError(f"User '{uname}' already exists.")
            rec = UserRecord(
                username=uname,
                role=role,
                password_hash=_hash_password(password),
                created_at=datetime.now(timezone.utc),
            )
            users[uname] = rec
            self._write_users(users)
            return rec

    def set_password(self, username: str, new_password: str) -> UserRecord:
        uname = username.strip().lower()
        if len(new_password) < 4:
            raise ValueError("Password must be at least 4 characters.")
        with self._lock:
            users = self._read_users()
            rec = users.get(uname)
            if rec is None:
                raise ValueError(f"User '{uname}' not found.")
            rec.password_hash = _hash_password(new_password)
            rec.pin_hash = None  # a password reset is also the way out of a forgotten PIN
            users[uname] = rec
            self._write_users(users)
            return rec

    def set_pin(self, username: str, pin: str | None) -> UserRecord:
        """Set (4-8 digits) or remove (None) the user's app lock PIN."""
        uname = username.strip().lower()
        if pin is not None and not (pin.isdigit() and 4 <= len(pin) <= 8):
            raise ValueError("The PIN must be 4 to 8 digits.")
        with self._lock:
            users = self._read_users()
            rec = users.get(uname)
            if rec is None:
                raise ValueError(f"User '{uname}' not found.")
            rec.pin_hash = _hash_password(pin) if pin is not None else None
            users[uname] = rec
            self._write_users(users)
            return rec

    def verify_pin(self, username: str, pin: str) -> bool:
        rec = self.get_user(username)
        return bool(rec and rec.pin_hash and _verify_password(pin, rec.pin_hash))

    def delete_user(self, username: str) -> bool:
        uname = username.strip().lower()
        with self._lock:
            users = self._read_users()
            if uname not in users:
                return False
            del users[uname]
            self._write_users(users)
            return True

    # --- personal API keys: "spl_<id>_<secret>", acting as that user only ---

    MAX_API_KEYS = 20

    def create_api_key(self, username: str, name: str) -> tuple[ApiKey, str]:
        name = " ".join(name.split())[:60] or "API key"
        with self._lock:
            users = self._read_users()
            rec = users.get(username.strip().lower())
            if rec is None:
                raise ValueError("User not found.")
            if len(rec.api_keys) >= self.MAX_API_KEYS:
                raise ValueError(f"You already have {self.MAX_API_KEYS} keys; revoke one first.")
            key_id = secrets.token_hex(4)
            secret = secrets.token_urlsafe(32)
            key = ApiKey(
                id=key_id,
                name=name,
                hash=hashlib.sha256(secret.encode("utf-8")).hexdigest(),
                created_at=datetime.now(timezone.utc),
            )
            rec.api_keys.append(key)
            self._write_users(users)
            return key, f"{API_KEY_PREFIX}{key_id}_{secret}"

    def revoke_api_key(self, username: str, key_id: str) -> bool:
        with self._lock:
            users = self._read_users()
            rec = users.get(username.strip().lower())
            if rec is None:
                return False
            kept = [k for k in rec.api_keys if k.id != key_id]
            if len(kept) == len(rec.api_keys):
                return False
            rec.api_keys = kept
            self._write_users(users)
            return True

    def verify_api_key(self, token: str | None) -> UserRecord | None:
        """The user a key belongs to, or None. Records when it was last used."""
        if not token or not token.startswith(API_KEY_PREFIX):
            return None
        key_id, _, secret = token[len(API_KEY_PREFIX):].partition("_")
        if not key_id or not secret:
            return None
        digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()
        for rec in self._read_users().values():
            for key in rec.api_keys:
                if key.id == key_id and hmac.compare_digest(key.hash, digest):
                    now = datetime.now(timezone.utc)
                    if key.last_used_at is None or (now - key.last_used_at).total_seconds() > 600:
                        self._touch_api_key(rec.username, key_id, now)
                    return rec
        return None

    def _touch_api_key(self, username: str, key_id: str, when: datetime) -> None:
        with self._lock:
            users = self._read_users()
            rec = users.get(username)
            if rec is None:
                return
            for key in rec.api_keys:
                if key.id == key_id:
                    key.last_used_at = when
                    self._write_users(users)
                    return

    def sign(self, message: str) -> str:
        """Short HMAC for signed links (e.g. time-limited downloads for agents)."""
        return hmac.new(self._secret, message.encode("utf-8"), hashlib.sha256).hexdigest()[:32]

    def _password_tag(self, rec: UserRecord) -> str:
        """Binds sessions to the current password: changing it logs out old sessions."""
        return hmac.new(self._secret, rec.password_hash.encode("utf-8"), hashlib.sha256).hexdigest()[:16]

    def create_session_token(self, username: str) -> str:
        uname = username.strip().lower()
        rec = self.get_user(uname)
        tag = self._password_tag(rec) if rec else ""
        exp = int(time.time()) + SESSION_TTL_SECONDS
        payload = f"{uname}|{exp}|{tag}".encode("utf-8")
        sig = hmac.new(self._secret, payload, hashlib.sha256).digest()
        b_payload = base64.urlsafe_b64encode(payload).decode("ascii")
        b_sig = base64.urlsafe_b64encode(sig).decode("ascii")
        return f"{b_payload}.{b_sig}"

    def verify_session_token(self, token: str | None) -> UserRecord | None:
        if not token or "." not in token:
            return None
        try:
            b_payload, b_sig = token.split(".", 1)
            payload = base64.urlsafe_b64decode(b_payload.encode("ascii"))
            sig = base64.urlsafe_b64decode(b_sig.encode("ascii"))
            expected = hmac.new(self._secret, payload, hashlib.sha256).digest()
            if not hmac.compare_digest(sig, expected):
                return None
            username, exp_s, tag = payload.decode("utf-8").split("|", 2)
            if int(exp_s) < int(time.time()):
                return None
            rec = self.get_user(username)
            if rec is None or not hmac.compare_digest(tag, self._password_tag(rec)):
                return None
            return rec
        except Exception:
            return None
