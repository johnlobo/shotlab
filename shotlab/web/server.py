"""Visor web de SOLO LECTURA de los resultados (`python -m shotlab serve`).

Seguridad:
- Escucha en 127.0.0.1 por defecto. Para exponerlo (`--host 0.0.0.0`) exige
  usuario y contraseña en SHOTLAB_USER y SHOTLAB_PASSWORD (autenticación básica;
  ponlo detrás de HTTPS).
- Solo sirve una lista cerrada de ficheros de cada sesión (vídeo, JSON, PNG),
  con nombres validados y comprobando que la ruta real queda dentro de --dir
  (también contra enlaces simbólicos).
- No tiene ninguna ruta que escriba o borre.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials

STATIC = Path(__file__).parent / "static"
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}$")
VIDEO_FILES = ("combined.mp4", "overlay.mp4", "normalized.mp4")
JSON_FILES = ("report.json", "analysis.json", "session.json", "sync.json")
MEDIA_TYPES = {".mp4": "video/mp4", ".png": "image/png", ".json": "application/json"}
STATIC_FILES = {"app.js": "text/javascript", "charts.js": "text/javascript", "app.css": "text/css"}

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "X-Robots-Tag": "noindex, nofollow",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self'; media-src 'self'; style-src 'self'; "
        "script-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
    ),
}


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="No encontrado")


def is_loopback(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _with_explain(defs):
    from shotlab.report import EXPLAIN

    if not defs:
        return defs
    return [dict(d, explain=d.get("explain") or EXPLAIN.get(d.get("key"), "")) for d in defs]


def create_app(results_dir: Path, user: str | None = None, password: str | None = None,
               db_path: Path | None = None) -> FastAPI:
    root = Path(results_dir).resolve()
    # Por defecto la base de datos está junto a la carpeta de resultados (data/shotlab.db)
    db = Path(db_path) if db_path is not None else root.parent / "shotlab.db"
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, title="ShotLab")
    basic = HTTPBasic(auto_error=False, realm="ShotLab")
    auth_enabled = bool(user and password)

    def check_auth(creds: HTTPBasicCredentials | None = Depends(basic)) -> None:
        if not auth_enabled:
            return
        ok = (
            creds is not None
            and secrets.compare_digest(creds.username.encode(), str(user).encode())
            and secrets.compare_digest(creds.password.encode(), str(password).encode())
        )
        if not ok:
            raise HTTPException(status_code=401, detail="Autenticación requerida",
                                headers={"WWW-Authenticate": 'Basic realm="ShotLab"'})

    @app.middleware("http")
    async def headers(request: Request, call_next):
        resp: Response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            resp.headers.setdefault(k, v)
        resp.headers.setdefault("Cache-Control", "private, no-store")
        return resp

    def session_dir(sid: str) -> Path:
        if not SAFE_NAME.match(sid):
            raise _not_found()
        d = (root / sid).resolve()
        if d.parent != root or not d.is_dir():
            raise _not_found()
        return d

    def safe_file(base: Path, *parts: str) -> Path:
        for p in parts:
            if not SAFE_NAME.match(p):
                raise _not_found()
        f = base.joinpath(*parts).resolve()
        if not f.is_relative_to(root) or not f.is_relative_to(base) or not f.is_file():
            raise _not_found()
        return f

    def has_file(base: Path, *parts: str) -> bool:
        try:
            safe_file(base, *parts)
            return True
        except HTTPException:
            return False

    def read_json(base: Path, name: str) -> dict[str, Any] | None:
        """Lee un JSON de la sesión solo si su ruta real está dentro de --dir."""
        try:
            data = json.loads(safe_file(base, name).read_text(encoding="utf-8"))
        except (HTTPException, OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    @app.get("/", response_class=HTMLResponse, dependencies=[Depends(check_auth)])
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    @app.get("/static/{name}", dependencies=[Depends(check_auth)])
    def static(name: str) -> FileResponse:
        if name not in STATIC_FILES:
            raise _not_found()
        return FileResponse(STATIC / name, media_type=STATIC_FILES[name])

    @app.get("/api/sessions", dependencies=[Depends(check_auth)])
    def sessions() -> JSONResponse:
        items = []
        if root.is_dir():
            for d in root.iterdir():
                if not d.is_dir() or not SAFE_NAME.match(d.name):
                    continue
                if not d.resolve().parent == root:
                    continue
                s = read_json(d, "session.json")
                if s is None:
                    continue
                items.append({
                    "id": d.name,
                    "player": s.get("player"),
                    "recorded_at": s.get("recorded_at"),
                    "video": s.get("video"),
                    "n_shots": s.get("n_shots"),
                    "camera": s.get("camera"),
                    "view": s.get("view"),
                    "has_overlay": has_file(d, "overlay.mp4") or has_file(d, "combined.mp4"),
                    "type": s.get("type", "single"),
                    "n_cameras": len(s.get("sessions") or []) or 1,
                    "group": (s.get("sync") or {}).get("group"),
                    "parent": s.get("parent"),
                    "n_clips": len(s.get("clips") or []),
                    "has_report": has_file(d, "report.json"),
                })
        items.sort(key=lambda x: x.get("recorded_at") or "", reverse=True)
        return JSONResponse(items)

    @app.get("/api/sessions/{sid}", dependencies=[Depends(check_auth)])
    def session(sid: str) -> JSONResponse:
        d = session_dir(sid)
        data = None
        kind = None
        for name in ("report.json", "analysis.json"):
            data = read_json(d, name)
            if data is not None:
                kind = name
                break
        video = next((v for v in VIDEO_FILES if has_file(d, v)), None)
        plots_dir = d / "plots"
        plots = []
        if plots_dir.is_dir() and plots_dir.resolve().is_relative_to(d):
            plots = sorted(p.name for p in plots_dir.iterdir()
                           if p.suffix == ".png" and SAFE_NAME.match(p.name) and has_file(d, "plots", p.name))
        data = data or {}
        return JSONResponse({
            "id": sid,
            "session": read_json(d, "session.json") or data.get("session"),
            "source": kind,
            "video": f"/media/{sid}/{video}" if video else None,
            "video_kind": video,
            "hand": data.get("hand"),
            "warnings": data.get("warnings", []),
            "shots": [
                {
                    "index": s.get("index"),
                    "start_t": (s.get("start") or {}).get("t"),
                    "release_t": (s.get("release") or {}).get("t"),
                    "release_method": (s.get("release") or {}).get("method"),
                    "confidence": s.get("confidence"),
                    "warnings": s.get("warnings", []),
                    "metrics": s.get("metrics", {}),
                    "assessment": s.get("assessment", {}),
                    "included": s.get("included", True),
                    "made": s.get("made"),
                    "made_source": s.get("made_source"),
                    "made_reason": (s.get("ball") or {}).get("result_reason"),
                    "metrics_source": s.get("metrics_source"),
                    "cameras": s.get("cameras"),
                    "phases": s.get("phases", {}),
                }
                for s in data.get("shots", [])
            ],
            "consistency": data.get("consistency"),
            "observations": data.get("observations", []),
            "focus": data.get("focus"),
            "baskets": data.get("baskets") or [],
            "sync": read_json(d, "sync.json"),
            "metric_defs": _with_explain(data.get("metric_defs")),
            "view_estimate": data.get("view_estimate"),
            "plots": [f"/media/{sid}/plots/{p}" for p in plots],
        })

    # ---- Fase 4: jugadores, historial y evolución (solo lectura sobre shotlab.db) ----

    @app.get("/api/players", dependencies=[Depends(check_auth)])
    def api_players() -> JSONResponse:
        from shotlab.storage import players as list_players

        return JSONResponse({"db": db.is_file(), "players": list_players(db)})

    @app.get("/api/players/{pid}", dependencies=[Depends(check_auth)])
    def api_player(pid: str) -> JSONResponse:
        if not pid.isdigit() or len(pid) > 9:
            raise _not_found()
        player_id = int(pid)
        from shotlab.config import Config
        from shotlab.report import EXPLAIN, METRICS, _ref
        from shotlab.storage import history, player_profile, player_shot_values

        prof = player_profile(db, player_id)
        if prof is None:
            raise _not_found()
        rc = Config().reference
        keys = [m.key for m in METRICS]
        hist = history(db, player_id, keys)
        # Solo las sesiones cuya carpeta existe se enlazan desde la web
        for s in prof["sessions"]:
            s["available"] = bool(SAFE_NAME.match(s["session_dir"] or "")) and (root / s["session_dir"]).is_dir()
        # Fase 5: ¿mejoró el fallo prioritario de la sesión anterior? (focus en el report.json de cada sesión)
        from shotlab.coach import priority_trend
        from shotlab.faults import FAULTS

        coach_keys = sorted({sig.key for f in FAULTS for sig in f.signals} - set(keys))
        coach_hist = history(db, player_id, coach_keys)
        sess_focus = []
        for s in prof["sessions"]:
            rep = read_json(root / s["session_dir"], "report.json") if s["available"] else None
            sess_focus.append({"session_dir": s["session_dir"], "recorded_at": s["recorded_at"] or "",
                               "focus": (rep or {}).get("focus")})
        trend = priority_trend(sess_focus, hist + coach_hist)
        if trend:
            trend["explain"] = EXPLAIN.get(trend["signal"], "")
        trend_points = []
        if trend:
            trend_points = [h for h in hist + coach_hist if h["key"] == trend["signal"]]
        return JSONResponse({
            "focus_trend": trend,
            "focus_trend_history": trend_points,
            **prof,
            "metrics": [{"key": m.key, "label": m.label, "unit": m.unit, "nd": m.nd,
                         "reference": _ref(rc, m.ref_field), "sd_thresholds": _ref(rc, m.sd_field),
                         "explain": EXPLAIN.get(m.key, "")}
                        for m in METRICS],
            "explain": {k: EXPLAIN[k] for k in ("height_cm", "made_pct")},
            "history": hist,
            "shots": player_shot_values(db, player_id, keys),
        })

    def _serve(f: Path) -> FileResponse:
        mt = MEDIA_TYPES.get(f.suffix.lower())
        if mt is None:
            raise _not_found()
        return FileResponse(f, media_type=mt, headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/media/{sid}/{name}", dependencies=[Depends(check_auth)])
    def media(sid: str, name: str) -> FileResponse:
        if name not in VIDEO_FILES + JSON_FILES:
            raise _not_found()
        d = session_dir(sid)
        return _serve(safe_file(d, name))

    @app.get("/media/{sid}/plots/{name}", dependencies=[Depends(check_auth)])
    def plot(sid: str, name: str) -> FileResponse:
        if not name.endswith(".png"):
            raise _not_found()
        d = session_dir(sid)
        return _serve(safe_file(d, "plots", name))

    return app


def run_server(results_dir: Path, host: str = "127.0.0.1", port: int = 8080, db_path: Path | None = None) -> None:
    import uvicorn

    user = os.environ.get("SHOTLAB_USER") or None
    password = os.environ.get("SHOTLAB_PASSWORD") or None
    if bool(user) != bool(password):
        sys.exit("Define las dos variables SHOTLAB_USER y SHOTLAB_PASSWORD (o ninguna).")
    # Detrás de un proxy que ya autentica (Caddy + Authelia en el despliegue) no hace falta
    # una segunda contraseña: hay que pedirlo de forma explícita.
    behind_proxy = os.environ.get("SHOTLAB_TRUSTED_PROXY") == "1"
    if not is_loopback(host) and not (user and password) and not behind_proxy:
        sys.exit(
            f"Negado: --host {host} expone el visor fuera de este servidor. Define SHOTLAB_USER y "
            "SHOTLAB_PASSWORD para activar la autenticación (y ponlo detrás de HTTPS), usa un túnel SSH "
            "o, si un proxy ya autentica delante, SHOTLAB_TRUSTED_PROXY=1."
        )
    if password and len(password) < 12:
        sys.exit("SHOTLAB_PASSWORD debe tener al menos 12 caracteres.")
    if not Path(results_dir).is_dir():
        sys.exit(f"No existe la carpeta {results_dir}")
    app = create_app(results_dir, user, password, db_path)
    auth = ("con autenticación básica" if user
            else "autenticación delegada en el proxy" if behind_proxy and not is_loopback(host)
            else "sin autenticación (solo local)")
    print(f"ShotLab visor en http://{host}:{port}/ · {auth} · sirviendo {Path(results_dir).resolve()}",
          file=sys.stderr)
    uvicorn.run(app, host=host, port=port, log_level="warning", server_header=False,
                proxy_headers=True, forwarded_allow_ips="127.0.0.1")
