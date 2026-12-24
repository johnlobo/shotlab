"""Almacenamiento en SQLite: jugadores, sesiones, tiros y métricas.

Principios:
- Es un VOLCADO al final del análisis: si falla, el análisis no se pierde (los
  ficheros de la sesión son la fuente de verdad).
- Se puede reconstruir entero desde `data/out` con `python -m shotlab db sync`.
- Métricas en formato largo (tiro, clave, valor, valoración): las de fases
  futuras (balón, aro, acierto) entran sin cambiar el esquema.
- La estatura se guarda en cada sesión (los niños crecen) y además como
  historial por jugador.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS players (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS player_heights (
    player_id INTEGER NOT NULL REFERENCES players(id) ON DELETE CASCADE,
    date TEXT NOT NULL,
    height_cm REAL NOT NULL,
    PRIMARY KEY (player_id, date)
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    player_id INTEGER NOT NULL REFERENCES players(id) ON DELETE CASCADE,
    session_dir TEXT NOT NULL UNIQUE,
    recorded_at TEXT,
    analyzed_at TEXT,
    video TEXT,
    camera TEXT,
    view TEXT,
    view_estimated TEXT,
    fps REAL,
    height_cm REAL,
    n_shots INTEGER,
    shotlab_version TEXT
);
CREATE TABLE IF NOT EXISTS shots (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    start_t REAL, load_end_t REAL, release_t REAL, end_t REAL,
    release_method TEXT,
    confidence REAL,
    included INTEGER NOT NULL DEFAULT 1,
    view_estimated TEXT,
    launch_angle_deg REAL,
    made INTEGER,
    UNIQUE (session_id, idx)
);
CREATE TABLE IF NOT EXISTS metrics (
    shot_id INTEGER NOT NULL REFERENCES shots(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value REAL,
    assessment TEXT,
    PRIMARY KEY (shot_id, key)
);
CREATE INDEX IF NOT EXISTS idx_sessions_player ON sessions(player_id, recorded_at);
CREATE INDEX IF NOT EXISTS idx_metrics_key ON metrics(key);
"""


@contextmanager
def connect(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        con.executescript(SCHEMA)
        _migrate(con)
        con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        yield con
        con.commit()
    except BaseException:
        con.rollback()
        raise
    finally:
        con.close()


@contextmanager
def connect_ro(db_path: str | Path) -> Iterator[sqlite3.Connection | None]:
    """Conexión de SOLO LECTURA (visor web): no crea ni migra nada.

    Funciona sobre un volumen montado en solo lectura. Si la base de datos no existe,
    devuelve None. Si el sistema de ficheros no permite ni el bloqueo de lectura, se
    abre como inmutable (sin bloqueos; vale porque cada consulta abre su conexión).
    """
    db_path = Path(db_path)
    if not db_path.is_file():
        yield None
        return
    uri = db_path.resolve().as_uri()
    try:
        con = sqlite3.connect(f"{uri}?mode=ro", uri=True)
        con.execute("SELECT 1 FROM sqlite_master LIMIT 1")
    except sqlite3.OperationalError:
        con = sqlite3.connect(f"{uri}?immutable=1", uri=True)
    con.row_factory = sqlite3.Row
    try:
        yield con
    finally:
        con.close()


def _has_column(con: sqlite3.Connection, table: str, col: str) -> bool:
    return any(r["name"] == col for r in con.execute(f"PRAGMA table_info({table})"))


def _migrate(con: sqlite3.Connection) -> None:
    """Añade columnas nuevas a bases de datos creadas con versiones anteriores."""
    cols = {r["name"] for r in con.execute("PRAGMA table_info(sessions)")}
    for col, typ in (("sync_group", "TEXT"), ("sync_offset_s", "REAL")):
        if col not in cols:
            con.execute(f"ALTER TABLE sessions ADD COLUMN {col} {typ}")


def is_group(report: dict[str, Any]) -> bool:
    """Sesiones cuyos tiros ya cuentan en otra, para no duplicarlos en el historial.

    - Vídeo partido en clips: cuentan sus clips.
    - Varias cámaras sincronizadas: cuenta el grupo (`counts`), no cada cámara (`sync.counted`).
      Si no se pudieron sincronizar, el grupo no cuenta y cada cámara va por su lado.
    """
    s = report.get("session") or {}
    if s.get("type") == "multi":
        return not s.get("counts")
    return bool(s.get("clips")) or bool((s.get("sync") or {}).get("counted"))


def delete_session(db_path: str | Path, session_dir: str) -> None:
    with connect(db_path) as con:
        con.execute("DELETE FROM sessions WHERE session_dir = ?", (session_dir,))
        con.execute("DELETE FROM players WHERE id NOT IN (SELECT DISTINCT player_id FROM sessions)")


def _player_id(con: sqlite3.Connection, name: str) -> int:
    con.execute("INSERT OR IGNORE INTO players(name) VALUES (?)", (name.strip(),))
    return int(con.execute("SELECT id FROM players WHERE name = ?", (name.strip(),)).fetchone()["id"])


def save_session(con: sqlite3.Connection, session_dir: str, report: dict[str, Any]) -> int:
    """Inserta o reemplaza una sesión (por nombre de carpeta) con sus tiros y métricas."""
    s = report.get("session") or {}
    if is_group(report):
        raise ValueError("los grupos y los vídeos partidos en clips no se guardan como sesión (sus tiros están en "
                         "las sesiones hijas)")
    pid = _player_id(con, s.get("player") or "?")
    height = s.get("player_height_cm")
    recorded = s.get("recorded_at")
    if height and recorded:
        con.execute("INSERT OR REPLACE INTO player_heights(player_id, date, height_cm) VALUES (?, ?, ?)",
                    (pid, recorded[:10], float(height)))
    con.execute("DELETE FROM sessions WHERE session_dir = ?", (session_dir,))  # cascada a tiros y métricas
    cur = con.execute(
        """INSERT INTO sessions(player_id, session_dir, recorded_at, analyzed_at, video, camera, view,
                                view_estimated, fps, height_cm, n_shots, shotlab_version, sync_group, sync_offset_s)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (pid, session_dir, recorded, s.get("analyzed_at"), s.get("video"), s.get("camera"), s.get("view"),
         (report.get("view_estimate") or {}).get("view"), s.get("fps"), height, s.get("n_shots"),
         s.get("shotlab_version"), (s.get("sync") or {}).get("group"), (s.get("sync") or {}).get("offset_s")),
    )
    sid = int(cur.lastrowid)
    for sh in report.get("shots", []):
        c = con.execute(
            """INSERT INTO shots(session_id, idx, start_t, load_end_t, release_t, end_t, release_method,
                                 confidence, included, view_estimated, launch_angle_deg, made)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (sid, sh.get("index"), (sh.get("start") or {}).get("t"), (sh.get("load_end") or {}).get("t"),
             (sh.get("release") or {}).get("t"), (sh.get("end") or {}).get("t"),
             (sh.get("release") or {}).get("method"), sh.get("confidence"), int(bool(sh.get("included", True))),
             (sh.get("view_estimate") or {}).get("view"), sh.get("launch_angle_deg"),
             None if sh.get("made") is None else int(bool(sh.get("made")))),
        )
        shot_id = int(c.lastrowid)
        assess = sh.get("assessment") or {}
        rows = [(shot_id, k, None if v is None else float(v), assess.get(k))
                for k, v in (sh.get("metrics") or {}).items() if v is None or isinstance(v, (int, float))]
        con.executemany("INSERT INTO metrics(shot_id, key, value, assessment) VALUES (?, ?, ?, ?)", rows)
    return sid


def save_session_dir(db_path: str | Path, sdir: str | Path) -> int:
    sdir = Path(sdir)
    report = json.loads((sdir / "report.json").read_text(encoding="utf-8"))
    with connect(db_path) as con:
        return save_session(con, sdir.name, report)


def sync(db_path: str | Path, results_dir: str | Path) -> dict[str, int]:
    """Reconstruye la base de datos a partir de las sesiones de `results_dir`.

    Importa todas las sesiones con report.json y borra de la base de datos las que
    ya no tienen carpeta.
    """
    results_dir = Path(results_dir)
    dirs = sorted(d for d in results_dir.iterdir() if (d / "report.json").is_file()) if results_dir.is_dir() else []
    reports = {d.name: json.loads((d / "report.json").read_text(encoding="utf-8")) for d in dirs}
    reports = {k: v for k, v in reports.items() if not is_group(v)}
    names = set(reports)
    imported = 0
    with connect(db_path) as con:
        for name, rep in reports.items():
            save_session(con, name, rep)
            imported += 1
        stale = [r["session_dir"] for r in con.execute("SELECT session_dir FROM sessions")
                 if r["session_dir"] not in names]
        for name in stale:
            con.execute("DELETE FROM sessions WHERE session_dir = ?", (name,))
        con.execute("DELETE FROM players WHERE id NOT IN (SELECT DISTINCT player_id FROM sessions)")
    return {"importadas": imported, "eliminadas": len(stale)}


def history(db_path: str | Path, player: str | int, keys: list[str] | None = None) -> list[dict[str, Any]]:
    """Media, desviación y nº de tiros válidos por sesión y métrica, en orden cronológico.

    Solo cuenta los tiros incluidos (confianza suficiente) y valores medidos.
    """
    q = """
        SELECT se.session_dir, se.recorded_at, se.view_estimated, se.fps, se.height_cm,
               m.key, COUNT(m.value) AS n, AVG(m.value) AS mean,
               AVG(m.value * m.value) AS mean_sq,
               SUM(CASE WHEN m.assessment = 'approx' THEN 1 ELSE 0 END) AS n_approx
        FROM sessions se
        JOIN players p ON p.id = se.player_id
        JOIN shots sh ON sh.session_id = se.id AND sh.included = 1
        JOIN metrics m ON m.shot_id = sh.id AND m.value IS NOT NULL
        WHERE (p.name = ? OR p.id = ?) {key_filter}
        GROUP BY se.id, m.key
        ORDER BY se.recorded_at, se.session_dir, m.key
    """
    params: list[Any] = [player, player if isinstance(player, int) else -1]
    key_filter = ""
    if keys:
        key_filter = f"AND m.key IN ({','.join('?' * len(keys))})"
        params += keys
    with connect_ro(db_path) as con:
        if con is None:
            return []
        rows = [dict(r) for r in con.execute(q.format(key_filter=key_filter), params)]
    for r in rows:
        n = r["n"]
        var = (r.pop("mean_sq") - r["mean"] ** 2) * n / (n - 1) if n >= 2 else None
        r["sd"] = None if var is None else max(var, 0.0) ** 0.5
    return rows


def players(db_path: str | Path) -> list[dict[str, Any]]:
    with connect_ro(db_path) as con:
        if con is None:
            return []
        return [dict(r) for r in con.execute(
            """SELECT p.id, p.name, COUNT(DISTINCT se.id) AS sessions, COUNT(sh.id) AS shots,
                      MIN(se.recorded_at) AS first, MAX(se.recorded_at) AS last,
                      (SELECT height_cm FROM player_heights h WHERE h.player_id = p.id
                       ORDER BY date DESC LIMIT 1) AS last_height_cm
               FROM players p LEFT JOIN sessions se ON se.player_id = p.id
               LEFT JOIN shots sh ON sh.session_id = se.id AND sh.included = 1
               GROUP BY p.id ORDER BY p.name""")]


# ---------------------------------------------------------------------------------------
# Consultas de la web (fase 4): todas de solo lectura
# ---------------------------------------------------------------------------------------


def player_profile(db_path: str | Path, player_id: int) -> dict[str, Any] | None:
    """Perfil de un jugador: datos, estatura por fecha, sesiones y aciertos."""
    with connect_ro(db_path) as con:
        if con is None:
            return None
        p = con.execute("SELECT id, name, created_at FROM players WHERE id = ?", (player_id,)).fetchone()
        if p is None:
            return None
        has_sync = _has_column(con, "sessions", "sync_group")
        sessions = [dict(r) for r in con.execute(
            f"""SELECT se.session_dir, se.recorded_at, se.video, se.camera, se.view_estimated, se.fps,
                       se.height_cm, se.n_shots, {'se.sync_group' if has_sync else 'NULL'} AS sync_group,
                       SUM(CASE WHEN sh.included = 1 THEN 1 ELSE 0 END) AS shots_ok,
                       SUM(CASE WHEN sh.included = 1 AND sh.made IS NOT NULL THEN 1 ELSE 0 END) AS made_known,
                       SUM(CASE WHEN sh.included = 1 AND sh.made = 1 THEN 1 ELSE 0 END) AS made
                FROM sessions se LEFT JOIN shots sh ON sh.session_id = se.id
                WHERE se.player_id = ?
                GROUP BY se.id ORDER BY se.recorded_at, se.session_dir""", (player_id,))]
        heights = [dict(r) for r in con.execute(
            "SELECT date, height_cm FROM player_heights WHERE player_id = ? ORDER BY date", (player_id,))]
    tot_ok = sum(s["shots_ok"] or 0 for s in sessions)
    known = sum(s["made_known"] or 0 for s in sessions)
    made = sum(s["made"] or 0 for s in sessions)
    return {
        "id": p["id"], "name": p["name"], "sessions": sessions, "heights": heights,
        "totals": {"sessions": len(sessions), "shots": tot_ok, "made": made, "made_known": known,
                   "first": sessions[0]["recorded_at"] if sessions else None,
                   "last": sessions[-1]["recorded_at"] if sessions else None},
    }


def player_shot_values(db_path: str | Path, player_id: int, keys: list[str]) -> list[dict[str, Any]]:
    """Valor de cada tiro válido y medido, por sesión (para dibujar los tiros sobre la evolución)."""
    if not keys:
        return []
    with connect_ro(db_path) as con:
        if con is None:
            return []
        q = f"""SELECT se.session_dir, se.recorded_at, sh.idx, m.key, m.value, m.assessment
                FROM sessions se JOIN shots sh ON sh.session_id = se.id AND sh.included = 1
                JOIN metrics m ON m.shot_id = sh.id AND m.value IS NOT NULL
                WHERE se.player_id = ? AND m.key IN ({','.join('?' * len(keys))})
                ORDER BY se.recorded_at, se.session_dir, sh.idx"""
        return [dict(r) for r in con.execute(q, [player_id, *keys])]


def player_metric_history(db_path: str | Path, player: str, keys: list[str], before: str | None,
                          exclude_session: str | None, last_sessions: int = 6) -> list[dict[str, Any]]:
    """Valores por tiro de sesiones ANTERIORES de un jugador (línea base del coach, fase 5).

    Solo tiros incluidos y con valor. Devuelve dicts con session_dir, recorded_at, key, value, made.
    """
    if not keys:
        return []
    with connect_ro(db_path) as con:
        if con is None:
            return []
        sess = [r["id"] for r in con.execute(
            """SELECT se.id FROM sessions se JOIN players p ON p.id = se.player_id
               WHERE p.name = ? AND se.session_dir != ? AND (? IS NULL OR se.recorded_at < ?)
               ORDER BY se.recorded_at DESC LIMIT ?""",
            (player, exclude_session or "", before, before, last_sessions))]
        if not sess:
            return []
        q = f"""SELECT se.session_dir, se.recorded_at, m.key, m.value, sh.made
                FROM sessions se JOIN shots sh ON sh.session_id = se.id AND sh.included = 1
                JOIN metrics m ON m.shot_id = sh.id AND m.value IS NOT NULL
                WHERE se.id IN ({','.join('?' * len(sess))}) AND m.key IN ({','.join('?' * len(keys))})"""
        return [dict(r) for r in con.execute(q, [*sess, *keys])]
