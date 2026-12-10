"""Cuentas, propiedad de jugadores y cola de trabajos del modo escritura de la web.

Vive en `data/web.db`, separado de `shotlab.db`: aquella es un volcado que se reconstruye
desde las carpetas de sesión (`db sync`), mientras que esto es la única copia de quién es
dueño de qué. Tiene sus propias cuentas (usuario y contraseña con scrypt) y sesiones de
inicio de sesión, así que no depende de ningún proxy: funciona igual en local, en un
contenedor o detrás de Authelia.

Reglas de visibilidad:
- Cada jugador tiene un dueño; sus sesiones (y clips) son del dueño del jugador.
- Un usuario ve y gestiona solo sus jugadores; un admin, todos (también los creados con el CLI,
  que no tienen dueño hasta que un admin se lo asigna).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY COLLATE NOCASE,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user')),
    active INTEGER NOT NULL DEFAULT 1,
    password_hash TEXT,
    created_at TEXT NOT NULL,
    last_seen TEXT
);
CREATE TABLE IF NOT EXISTS logins (
    token_hash TEXT PRIMARY KEY,
    username TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS players (
    name TEXT PRIMARY KEY COLLATE NOCASE,
    owner TEXT REFERENCES users(username),
    height_cm REAL,
    hand TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    owner TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('analyze', 'reanalyze')),
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'done', 'error')),
    player TEXT,
    params TEXT NOT NULL DEFAULT '{}',
    video_path TEXT,
    video_name TEXT,
    session_dir TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, id);
"""

ROLES = ("admin", "user")
NAME_MAX = 60
USER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,39}$")
PASSWORD_MIN = 10
LOGIN_DAYS = 30
_SCRYPT = {"n": 2**14, "r": 8, "p": 1, "dklen": 32}


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(dk).decode()


def check_password(password: str, stored: str | None) -> bool:
    try:
        algo, salt, dk = (stored or "").split("$")
        if algo != "scrypt":
            return False
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), **_SCRYPT)
        return hmac.compare_digest(got, base64.b64decode(dk))
    except (ValueError, TypeError):
        return False


def validate_password(password: str) -> None:
    if not isinstance(password, str) or len(password) < PASSWORD_MIN:
        raise ValueError(f"La contraseña debe tener al menos {PASSWORD_MIN} caracteres")
    if len(password) > 200:
        raise ValueError("Contraseña demasiado larga")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# Hash fijo para comparar en tiempo parecido cuando el usuario no existe
_DUMMY = hash_password(secrets.token_urlsafe(12))


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Accounts:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.con() as c:
            c.executescript(SCHEMA)
            # Bases creadas con la versión anterior (usuarios de Authelia, sin contraseña)
            cols = {r["name"] for r in c.execute("PRAGMA table_info(users)")}
            if "password_hash" not in cols:
                c.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")
            # Trabajos que quedaron a medias por un reinicio: vuelven a la cola
            c.execute("UPDATE jobs SET status = 'queued', started_at = NULL WHERE status = 'running'")

    @contextmanager
    def con(self) -> Iterator[sqlite3.Connection]:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        try:
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            c.close()

    # ---- usuarios ---------------------------------------------------------------------

    def has_users(self) -> bool:
        with self.con() as c:
            return c.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None

    def create_user(self, username: str, password: str, role: str = "user") -> dict[str, Any]:
        username = (username or "").strip()
        if not USER_RE.match(username):
            raise ValueError("Usuario no válido: 2-40 caracteres (letras, números, punto, guion y guion bajo)")
        if role not in ROLES:
            raise ValueError("Papel no válido")
        validate_password(password)
        with self.con() as c:
            if c.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
                raise ValueError(f"Ya existe el usuario «{username}»")
            c.execute("INSERT INTO users(username, role, password_hash, created_at) VALUES (?, ?, ?, ?)",
                      (username, role, hash_password(password), now()))
        return self.user(username)

    def user(self, username: str) -> dict[str, Any] | None:
        with self.con() as c:
            r = c.execute("SELECT username, role, active, created_at, last_seen FROM users WHERE username = ?",
                          (username,)).fetchone()
        return dict(r) if r else None

    def users(self) -> list[dict[str, Any]]:
        with self.con() as c:
            return [dict(r) for r in c.execute(
                """SELECT u.username, u.role, u.active, u.created_at, u.last_seen,
                          (SELECT COUNT(*) FROM players p WHERE p.owner = u.username) AS players
                   FROM users u ORDER BY u.username""")]

    def update_user(self, username: str, role: str | None = None, active: bool | None = None,
                    password: str | None = None) -> dict[str, Any]:
        if role is not None and role not in ROLES:
            raise ValueError("Papel no válido")
        if password is not None:
            validate_password(password)
        with self.con() as c:
            u = c.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if u is None:
                raise KeyError(username)
            # Siempre debe quedar al menos un administrador activo
            demote = (role == "user" or active is False) and u["role"] == "admin" and u["active"]
            if demote and c.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND active = 1"
                                    ).fetchone()[0] <= 1:
                raise ValueError("Debe quedar al menos un administrador activo")
            if role is not None:
                c.execute("UPDATE users SET role = ? WHERE username = ?", (role, username))
            if active is not None:
                c.execute("UPDATE users SET active = ? WHERE username = ?", (int(bool(active)), username))
                if not active:
                    c.execute("DELETE FROM logins WHERE username = ?", (username,))
            if password is not None:
                c.execute("UPDATE users SET password_hash = ? WHERE username = ?", (hash_password(password), username))
                c.execute("DELETE FROM logins WHERE username = ?", (username,))  # cierra sus sesiones
        return self.user(username)

    def change_password(self, username: str, current: str, new: str) -> None:
        with self.con() as c:
            r = c.execute("SELECT password_hash FROM users WHERE username = ?", (username,)).fetchone()
        if r is None or not check_password(current or "", r["password_hash"]):
            raise ValueError("La contraseña actual no es correcta")
        self.update_user(username, password=new)

    # ---- inicio de sesión -------------------------------------------------------------

    def login(self, username: str, password: str) -> str | None:
        """Devuelve un token de sesión si usuario y contraseña son correctos y la cuenta está activa."""
        with self.con() as c:
            r = c.execute("SELECT username, password_hash, active FROM users WHERE username = ?",
                          ((username or "").strip(),)).fetchone()
        ok = check_password(password or "", r["password_hash"] if r else _DUMMY)
        if not (r and ok and r["active"]):
            return None
        token = secrets.token_urlsafe(32)
        exp = (datetime.now(timezone.utc) + timedelta(days=LOGIN_DAYS)).isoformat(timespec="seconds")
        with self.con() as c:
            c.execute("DELETE FROM logins WHERE expires_at < ?", (now(),))
            c.execute("INSERT INTO logins(token_hash, username, created_at, expires_at) VALUES (?, ?, ?, ?)",
                      (_token_hash(token), r["username"], now(), exp))
        return token

    def session_user(self, token: str | None) -> dict[str, Any] | None:
        if not token or len(token) > 100:
            return None
        with self.con() as c:
            r = c.execute(
                """SELECT u.username, u.role, u.active FROM logins l JOIN users u ON u.username = l.username
                   WHERE l.token_hash = ? AND l.expires_at > ?""", (_token_hash(token), now())).fetchone()
            if r is None or not r["active"]:
                return None
            c.execute("UPDATE users SET last_seen = ? WHERE username = ?", (now(), r["username"]))
        return dict(r)

    def logout(self, token: str | None) -> None:
        if token:
            with self.con() as c:
                c.execute("DELETE FROM logins WHERE token_hash = ?", (_token_hash(token),))

    # ---- jugadores ------------------------------------------------------------------

    def players(self) -> list[dict[str, Any]]:
        with self.con() as c:
            return [dict(r) for r in c.execute("SELECT * FROM players ORDER BY name")]

    def player(self, name: str) -> dict[str, Any] | None:
        with self.con() as c:
            r = c.execute("SELECT * FROM players WHERE name = ?", (name.strip(),)).fetchone()
            return dict(r) if r else None

    def owner_of(self, player_name: str | None) -> str | None:
        p = self.player(player_name or "") if player_name else None
        return p["owner"] if p else None

    def create_player(self, name: str, owner: str, height_cm: float | None = None,
                      hand: str | None = None) -> dict[str, Any]:
        name = clean_name(name)
        if hand not in (None, "", "auto", "right", "left"):
            raise ValueError("Mano no válida")
        if height_cm is not None and not 80 <= float(height_cm) <= 230:
            raise ValueError("La estatura debe estar entre 80 y 230 cm")
        with self.con() as c:
            if c.execute("SELECT 1 FROM players WHERE name = ?", (name,)).fetchone():
                raise ValueError(f"Ya existe un jugador llamado «{name}»")
            c.execute("INSERT INTO players(name, owner, height_cm, hand, created_at) VALUES (?, ?, ?, ?, ?)",
                      (name, owner, height_cm, hand or None, now()))
            return dict(c.execute("SELECT * FROM players WHERE name = ?", (name,)).fetchone())

    def update_player(self, name: str, **fields: Any) -> dict[str, Any]:
        allowed = {"owner", "height_cm", "hand"}
        with self.con() as c:
            if c.execute("SELECT 1 FROM players WHERE name = ?", (name,)).fetchone() is None:
                # Jugadores creados con el CLI: se registran al asignarles dueño
                c.execute("INSERT INTO players(name, created_at) VALUES (?, ?)", (clean_name(name), now()))
            for k, v in fields.items():
                if k in allowed:
                    c.execute(f"UPDATE players SET {k} = ? WHERE name = ?", (v, name))
            return dict(c.execute("SELECT * FROM players WHERE name = ?", (name,)).fetchone())

    # ---- trabajos -------------------------------------------------------------------

    def add_job(self, owner: str, kind: str, player: str | None, params: dict[str, Any],
                video_path: str | None = None, video_name: str | None = None,
                session_dir: str | None = None) -> int:
        with self.con() as c:
            cur = c.execute(
                """INSERT INTO jobs(owner, kind, player, params, video_path, video_name, session_dir, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (owner, kind, player, json.dumps(params), video_path, video_name, session_dir, now()))
            return int(cur.lastrowid)

    def job(self, job_id: int) -> dict[str, Any] | None:
        with self.con() as c:
            r = c.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _job(r) if r else None

    def jobs(self, owner: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self.con() as c:
            if owner is None:
                rows = c.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))
            else:
                rows = c.execute("SELECT * FROM jobs WHERE owner = ? ORDER BY id DESC LIMIT ?", (owner, limit))
            return [_job(r) for r in rows]

    def next_job(self) -> dict[str, Any] | None:
        """Toma el trabajo más antiguo de la cola y lo marca en curso (atómico)."""
        with self.con() as c:
            c.execute("BEGIN IMMEDIATE")
            r = c.execute("SELECT * FROM jobs WHERE status = 'queued' ORDER BY id LIMIT 1").fetchone()
            if r is None:
                return None
            c.execute("UPDATE jobs SET status = 'running', started_at = ? WHERE id = ?", (now(), r["id"]))
            return _job(r) | {"status": "running"}

    def finish_job(self, job_id: int, ok: bool, session_dir: str | None = None, error: str | None = None) -> None:
        with self.con() as c:
            c.execute("""UPDATE jobs SET status = ?, finished_at = ?, error = ?,
                         session_dir = COALESCE(?, session_dir) WHERE id = ?""",
                      ("done" if ok else "error", now(), error, session_dir, job_id))

    def jobs_for_session(self, session_dir: str) -> list[dict[str, Any]]:
        with self.con() as c:
            return [_job(r) for r in c.execute("SELECT * FROM jobs WHERE session_dir = ?", (session_dir,))]

    def has_pending(self, session_dir: str) -> bool:
        with self.con() as c:
            return c.execute("SELECT 1 FROM jobs WHERE session_dir = ? AND status IN ('queued', 'running')",
                             (session_dir,)).fetchone() is not None


def _job(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d["params"] = json.loads(d.get("params") or "{}")
    return d


def clean_name(name: str) -> str:
    name = " ".join((name or "").split())
    if not name:
        raise ValueError("Falta el nombre")
    if len(name) > NAME_MAX:
        raise ValueError(f"El nombre no puede pasar de {NAME_MAX} caracteres")
    if any(ch in name for ch in "/\\<>\"'`\x00"):
        raise ValueError("El nombre tiene caracteres no permitidos")
    return name
