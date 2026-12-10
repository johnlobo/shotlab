"""Cuentas, propiedad de jugadores y cola de trabajos del modo escritura de la web.

Vive en `data/web.db`, separado de `shotlab.db`: aquella es un volcado que se reconstruye
desde las carpetas de sesión (`db sync`), mientras que esto es la única copia de quién es
dueño de qué. La identidad de cada usuario la da Authelia (cabecera Remote-User) o la
autenticación básica; aquí solo se guarda su papel (admin/usuario) y si está activo.

Reglas de visibilidad:
- Cada jugador tiene un dueño; sus sesiones (y clips) son del dueño del jugador.
- Un usuario ve y gestiona solo sus jugadores; un admin, todos (también los creados con el CLI,
  que no tienen dueño hasta que un admin se lo asigna).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user')),
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_seen TEXT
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


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Accounts:
    def __init__(self, path: str | Path, admins: tuple[str, ...] = ()) -> None:
        self.path = Path(path)
        self.admins = tuple(a.strip() for a in admins if a and a.strip())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.con() as c:
            c.executescript(SCHEMA)
            # Trabajos que quedaron a medias por un reinicio: vuelven a la cola
            c.execute("UPDATE jobs SET status = 'queued', started_at = NULL WHERE status = 'running'")

    @contextmanager
    def con(self) -> Iterator[sqlite3.Connection]:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            c.close()

    # ---- usuarios -------------------------------------------------------------------

    def touch_user(self, username: str) -> dict[str, Any]:
        """Registra al usuario la primera vez que entra y devuelve su ficha.

        Los nombres de SHOTLAB_ADMINS son admin siempre (no se les puede quitar desde la web).
        """
        role = "admin" if username in self.admins else "user"
        with self.con() as c:
            c.execute("INSERT OR IGNORE INTO users(username, role, created_at) VALUES (?, ?, ?)",
                      (username, role, now()))
            if role == "admin":
                c.execute("UPDATE users SET role = 'admin', active = 1 WHERE username = ?", (username,))
            c.execute("UPDATE users SET last_seen = ? WHERE username = ?", (now(), username))
            return dict(c.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone())

    def users(self) -> list[dict[str, Any]]:
        with self.con() as c:
            rows = [dict(r) for r in c.execute(
                """SELECT u.*, (SELECT COUNT(*) FROM players p WHERE p.owner = u.username) AS players
                   FROM users u ORDER BY u.username""")]
        for r in rows:
            r["fixed_admin"] = r["username"] in self.admins
        return rows

    def update_user(self, username: str, role: str | None = None, active: bool | None = None) -> dict[str, Any]:
        if username in self.admins:
            raise ValueError("Este usuario es administrador por configuración (SHOTLAB_ADMINS)")
        if role is not None and role not in ROLES:
            raise ValueError("Papel no válido")
        with self.con() as c:
            u = c.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if u is None:
                raise KeyError(username)
            if role is not None:
                c.execute("UPDATE users SET role = ? WHERE username = ?", (role, username))
            if active is not None:
                c.execute("UPDATE users SET active = ? WHERE username = ?", (int(bool(active)), username))
            return dict(c.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone())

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
