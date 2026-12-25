"""Visor web de los resultados (`python -m shotlab serve`), de solo lectura salvo con --write.

Seguridad:
- Escucha en 127.0.0.1 por defecto. Para exponerlo (`--host 0.0.0.0`) exige
  usuario y contraseña en SHOTLAB_USER y SHOTLAB_PASSWORD (autenticación básica;
  ponlo detrás de HTTPS).
- Solo sirve una lista cerrada de ficheros de cada sesión (vídeo, JSON, PNG),
  con nombres validados y comprobando que la ruta real queda dentro de --dir
  (también contra enlaces simbólicos).
- Sin --write no tiene ninguna ruta que escriba o borre.
- Con --write (SHOTLAB_WRITE=1): cuentas propias (data/web.db, contraseña con scrypt y cookie
  de sesión HttpOnly/SameSite=Strict). Cada usuario crea sus jugadores, sube vídeos, reprocesa y
  borra SUS sesiones; los admin ven y gestionan todo, incluidos los usuarios. Las rutas que
  escriben exigen la cabecera X-ShotLab (contra CSRF) y origen propio. Los vídeos se reciben en
  streaming con tamaño máximo y extensión de vídeo, y se analizan en un proceso aparte.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import secrets
import sys
from contextlib import asynccontextmanager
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
COOKIE = "shotlab_session"
VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp")
UPLOAD_ID = re.compile(r"^[0-9a-f]{32}$")
VIEW_CAMERA = {"side": "lateral", "front": "frontal", "back": "trasera"}
MAX_CAMERAS = 4
STATIC_FILES = {"app.js": "text/javascript", "studio.js": "text/javascript", "charts.js": "text/javascript", "app.css": "text/css",
                "icon.svg": "image/svg+xml", "apple-touch-icon.png": "image/png", "favicon.ico": "image/x-icon"}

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
               db_path: Path | None = None, write: bool = False, start_worker: bool = True,
               max_upload_mb: int = 4096, work_dir: Path | None = None,
               cookie_secure: bool | None = None) -> FastAPI:
    root = Path(results_dir).resolve()
    data_dir = root.parent
    # Por defecto la base de datos está junto a la carpeta de resultados (data/shotlab.db)
    db = Path(db_path) if db_path is not None else data_dir / "shotlab.db"
    accounts = worker = None
    uploads = data_dir / "uploads"
    if write:
        from shotlab.web.accounts import Accounts
        from shotlab.web.worker import Worker

        accounts = Accounts(data_dir / "web.db")
        worker = Worker(accounts, work_dir or data_dir.parent, root, data_dir / "jobs")

    @asynccontextmanager
    async def lifespan(_app):
        if worker is not None and start_worker:
            worker.start()
        yield
        if worker is not None:
            worker.stop()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, title="ShotLab", lifespan=lifespan)
    app.state.accounts, app.state.worker = accounts, worker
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

    def identity(request: Request, creds: HTTPBasicCredentials | None = Depends(basic)) -> dict[str, Any]:
        """Quién hace la petición. Sin modo escritura, todos ven todo (como siempre).

        En modo escritura la identidad es la de la cuenta local (cookie de sesión); la autenticación
        básica o el proxy, si los hay, solo son una barrera más por fuera.
        """
        check_auth(creds)
        if not write:
            return {"username": None, "role": "admin", "write": False}
        u = accounts.session_user(request.cookies.get(COOKIE))
        if u is None:
            raise HTTPException(status_code=401, detail="Inicia sesión")
        return {"username": u["username"], "role": u["role"], "write": True}

    def is_admin(u: dict[str, Any]) -> bool:
        return u.get("role") == "admin"

    def can_see(u: dict[str, Any], player: str | None) -> bool:
        if is_admin(u):
            return True
        return bool(player) and accounts is not None and accounts.owner_of(player) == u["username"]

    def require_admin(u: dict[str, Any]) -> None:
        if not is_admin(u):
            raise HTTPException(status_code=403, detail="Solo para administradores")

    def same_origin(request: Request) -> None:
        """Contra CSRF: cabecera propia (obliga a preflight) y, si llega Origin, debe ser este host."""
        if request.headers.get("x-shotlab") != "1":
            raise HTTPException(status_code=403, detail="Petición no permitida")
        if request.headers.get("sec-fetch-site") not in (None, "same-origin", "none"):
            raise HTTPException(status_code=403, detail="Petición de otro origen")
        origin = request.headers.get("origin")
        if origin:
            from urllib.parse import urlsplit

            host = request.headers.get("x-forwarded-host") or request.headers.get("host") or ""
            if urlsplit(origin).netloc.lower() != host.lower():
                raise HTTPException(status_code=403, detail="Petición de otro origen")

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

    @app.get("/favicon.ico", dependencies=[Depends(check_auth)])
    def favicon() -> FileResponse:
        return static("favicon.ico")

    def session_player(d: Path) -> str | None:
        s = read_json(d, "session.json")
        return (s or {}).get("player")

    def visible_dir(sid: str, u: dict[str, Any]) -> Path:
        d = session_dir(sid)
        if not can_see(u, session_player(d)):
            raise _not_found()
        return d

    @app.get("/api/me")
    def me(request: Request, creds: HTTPBasicCredentials | None = Depends(basic)) -> JSONResponse:
        check_auth(creds)
        if not write:
            return JSONResponse({"username": None, "role": "admin", "write": False, "logged_in": True})
        u = accounts.session_user(request.cookies.get(COOKIE))
        if u is None:
            return JSONResponse({"write": True, "logged_in": False, "has_users": accounts.has_users()})
        return JSONResponse({"username": u["username"], "role": u["role"], "write": True, "logged_in": True,
                             "max_upload_mb": max_upload_mb, "max_cameras": MAX_CAMERAS})

    @app.get("/api/sessions")
    def sessions(u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        items = []
        if root.is_dir():
            for d in root.iterdir():
                if not d.is_dir() or not SAFE_NAME.match(d.name):
                    continue
                if not d.resolve().parent == root:
                    continue
                s = read_json(d, "session.json")
                if s is None or not can_see(u, s.get("player")):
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
                    "synced": s.get("synced"),
                    "group": (s.get("sync") or {}).get("group"),
                    "parent": s.get("parent"),
                    "n_clips": len(s.get("clips") or s.get("group_clips") or []),
                    "has_report": has_file(d, "report.json"),
                })
        items.sort(key=lambda x: x.get("recorded_at") or "", reverse=True)
        return JSONResponse(items)

    @app.get("/api/sessions/{sid}")
    def session(sid: str, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        d = visible_dir(sid, u)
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
            "can_edit": bool(u["write"]),
            "busy": bool(accounts and accounts.has_pending(sid)),
        })

    # ---- Fase 4: jugadores, historial y evolución (solo lectura sobre shotlab.db) ----

    @app.get("/api/players")
    def api_players(u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        from shotlab.storage import players as list_players

        items = [p for p in list_players(db) if can_see(u, p["name"])]
        if accounts is not None:
            reg = {p["name"].lower(): p for p in accounts.players()}
            for p in items:
                r = reg.pop(p["name"].lower(), None)
                p["owner"] = r["owner"] if r else None
                p["height_cm"] = r["height_cm"] if r else None
                p["hand"] = r["hand"] if r else None
            # Jugadores dados de alta en la web que aún no tienen sesiones analizadas
            items += [{"id": None, "name": r["name"], "sessions": 0, "shots": 0, "first": None, "last": None,
                       "last_height_cm": r["height_cm"], "owner": r["owner"], "height_cm": r["height_cm"],
                       "hand": r["hand"]} for r in reg.values() if can_see(u, r["name"])]
            items.sort(key=lambda p: p["name"].lower())
        return JSONResponse({"db": db.is_file(), "players": items})

    @app.get("/api/players/{pid}")
    def api_player(pid: str, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        if not pid.isdigit() or len(pid) > 9:
            raise _not_found()
        player_id = int(pid)
        from shotlab.config import Config
        from shotlab.report import EXPLAIN, METRICS, _ref
        from shotlab.storage import history, player_profile, player_shot_values

        prof = player_profile(db, player_id)
        if prof is None or not can_see(u, prof["name"]):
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

    @app.get("/media/{sid}/{name}")
    def media(sid: str, name: str, u: dict[str, Any] = Depends(identity)) -> FileResponse:
        if name not in VIDEO_FILES + JSON_FILES:
            raise _not_found()
        d = visible_dir(sid, u)
        return _serve(safe_file(d, name))

    @app.get("/media/{sid}/plots/{name}")
    def plot(sid: str, name: str, u: dict[str, Any] = Depends(identity)) -> FileResponse:
        if not name.endswith(".png"):
            raise _not_found()
        d = visible_dir(sid, u)
        return _serve(safe_file(d, "plots", name))

    @app.get("/media/{sid}/clips/{name}")
    def group_clip(sid: str, name: str, u: dict[str, Any] = Depends(identity)) -> FileResponse:
        if not re.fullmatch(r"tiro_\d{2,3}\.mp4", name):
            raise _not_found()
        return _serve(safe_file(visible_dir(sid, u), "clips", name))

    if write:
        _write_routes(app, root, db, uploads, accounts, worker, identity, same_origin, can_see, require_admin,
                      visible_dir, session_player, max_upload_mb, check_auth, basic, cookie_secure, read_json, has_file)
    return app


def _write_routes(app, root, db, uploads, accounts, worker, identity, same_origin, can_see, require_admin,
                  visible_dir, session_player, max_upload_mb, check_auth, basic, cookie_secure, read_json, has_file) -> None:
    """Rutas del modo escritura (--write): jugadores, subida de vídeos, trabajos, borrado y usuarios."""
    import shutil
    import time
    import uuid

    from shotlab.web.accounts import clean_name
    from shotlab.web.worker import remove_tree

    guard = [Depends(same_origin)]

    async def body_json(request: Request) -> dict[str, Any]:
        # Se corta en cuanto pasa del límite: /api/login no exige sesión y no debe poder
        # llenar la memoria con un cuerpo enorme (el proxy admite subidas de varios GB).
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > 10_000:
            raise HTTPException(status_code=413, detail="Petición demasiado grande")
        raw = b""
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > 10_000:
                raise HTTPException(status_code=413, detail="Petición demasiado grande")
        try:
            data = json.loads(raw or b"{}")
        except ValueError:
            raise HTTPException(status_code=400, detail="JSON no válido") from None
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="JSON no válido")
        return data

    def bad(msg: str, code: int = 400) -> HTTPException:
        return HTTPException(status_code=code, detail=msg)

    def opt_height(v: Any) -> float | None:
        if v in (None, ""):
            return None
        try:
            h = float(v)
        except (TypeError, ValueError):
            raise bad("Estatura no válida") from None
        if not 80 <= h <= 230:
            raise bad("La estatura debe estar entre 80 y 230 cm")
        return h

    def own_player(u: dict[str, Any], name: str) -> dict[str, Any]:
        p = accounts.player(name)
        if p is None:
            # Jugador creado con el CLI (sin ficha en la web): solo un admin puede usarlo
            if u["role"] == "admin":
                return {"name": clean_name(name), "owner": None, "height_cm": None, "hand": None}
            raise bad("Jugador no encontrado", 404)
        if not can_see(u, p["name"]):
            raise bad("Jugador no encontrado", 404)
        return p

    # ---- jugadores ----

    @app.post("/api/players", dependencies=guard)
    async def create_player(request: Request, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        d = await body_json(request)
        from shotlab.storage import players as db_players

        try:
            name = clean_name(d.get("name") or "")
            if any(p["name"].lower() == name.lower() for p in db_players(db)) and accounts.player(name) is None:
                raise ValueError(f"Ya existe un jugador llamado «{name}» (creado con el CLI); pide a un "
                                 "administrador que te lo asigne")
            p = accounts.create_player(name, u["username"], opt_height(d.get("height_cm")), d.get("hand"))
        except ValueError as e:
            raise bad(str(e)) from None
        return JSONResponse(p, status_code=201)

    @app.patch("/api/players/by-name/{name}", dependencies=guard)
    async def update_player(name: str, request: Request, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        d = await body_json(request)
        own_player(u, name)
        fields: dict[str, Any] = {}
        if "height_cm" in d:
            fields["height_cm"] = opt_height(d["height_cm"])
        if "hand" in d:
            if d["hand"] not in (None, "", "auto", "right", "left"):
                raise bad("Mano no válida")
            fields["hand"] = d["hand"] or None
        if "owner" in d:
            require_admin(u)
            if d["owner"] and d["owner"] not in {x["username"] for x in accounts.users()}:
                raise bad("Ese usuario no existe (tiene que haber entrado al menos una vez)")
            fields["owner"] = d["owner"] or None
        return JSONResponse(accounts.update_player(name, **fields))

    # ---- nueva sesión: primero se sube cada vídeo (en streaming) y después se crea la sesión ----
    #
    # Un vídeo subido y aún sin sesión lleva al lado un `pending.json` con su dueño. Crear la sesión
    # lo consume; los que nadie usa se borran pasado un día.

    def pending_uploads_cleanup(max_age_s: float = 24 * 3600) -> None:
        if not uploads.is_dir():
            return
        for meta in uploads.glob("*/pending.json"):
            try:
                if UPLOAD_ID.match(meta.parent.name) and time.time() - meta.stat().st_mtime > max_age_s:
                    shutil.rmtree(meta.parent, ignore_errors=True)
            except OSError:
                continue

    @app.post("/api/uploads", dependencies=guard)
    async def upload(request: Request, filename: str, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        base = Path(filename).name
        ext = Path(base).suffix.lower()
        if ext not in VIDEO_EXTS:
            raise bad(f"Formato no admitido ({', '.join(VIDEO_EXTS)})")
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base).stem).strip("._-")[:80] or "video"
        limit = max_upload_mb * 1024 * 1024
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            raise bad(f"El vídeo supera el máximo de {max_upload_mb} MB", 413)
        pending_uploads_cleanup()
        folder = uploads / uuid.uuid4().hex
        folder.mkdir(parents=True)
        dest = folder / f"{stem}{ext}"
        size = 0
        try:
            with open(dest, "wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        raise bad(f"El vídeo supera el máximo de {max_upload_mb} MB", 413)
                    f.write(chunk)
            if size == 0:
                raise bad("El vídeo está vacío")
            (folder / "pending.json").write_text(json.dumps(
                {"owner": u["username"], "file": dest.name, "name": base[:120]}), encoding="utf-8")
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return JSONResponse({"upload": folder.name, "size": size}, status_code=201)

    def pending_upload(uid: Any, u: dict[str, Any]) -> dict[str, Any]:
        gone = bad("Falta alguno de los vídeos: vuelve a subirlo", 410)
        if not isinstance(uid, str) or not UPLOAD_ID.match(uid):
            raise gone
        try:
            meta = json.loads((uploads / uid / "pending.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise gone from None
        if meta["owner"] != u["username"]:
            raise gone
        return meta

    @app.post("/api/sessions", dependencies=guard)
    async def create_session(request: Request, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        """Una sesión con uno o varios vídeos ya subidos. Varios = cámaras que grabaron a la vez."""
        d = await body_json(request)
        p = own_player(u, str(d.get("player") or ""))
        hand = d.get("hand") or "auto"
        if hand not in ("auto", "right", "left"):
            raise bad("Mano no válida")
        h = opt_height(d.get("height_cm")) or p.get("height_cm")
        items = d.get("videos")
        if not isinstance(items, list) or not items or not all(isinstance(v, dict) for v in items):
            raise bad("Elige al menos un vídeo")
        if len(items) > MAX_CAMERAS:
            raise bad(f"Como máximo {MAX_CAMERAS} vídeos por sesión")
        if any(v.get("view") not in VIEW_CAMERA for v in items):
            raise bad("Indica si cada vídeo es lateral, frontal o trasero")
        if len({str(v.get("upload")) for v in items}) != len(items):
            raise bad("Hay un vídeo repetido")
        metas = [(v, pending_upload(v.get("upload"), u)) for v in items]
        # La lateral va primero: es la referencia de la sincronización y la que mejor mide el tiro
        metas.sort(key=lambda vm: vm[0]["view"] != "side")
        videos, seen = [], {}
        for v, meta in metas:
            cam = VIEW_CAMERA[v["view"]]
            seen[cam] = seen.get(cam, 0) + 1
            videos.append({"path": str(uploads / v["upload"] / meta["file"]), "name": meta["name"],
                           "view": v["view"], "camera": cam if seen[cam] == 1 else f"{cam}{seen[cam]}"})
        params = {"view": videos[0]["view"], "hand": hand if hand != "auto" else (p.get("hand") or "auto"),
                  "height_cm": h, "camera": videos[0]["camera"], "no_clips": not d.get("clips", True),
                  "videos": videos}
        for v in items:
            (uploads / v["upload"] / "pending.json").unlink()
        jid = accounts.add_job(u["username"], "analyze", p["name"], params, video_path=videos[0]["path"],
                               video_name=" + ".join(v["name"] for v in videos)[:300])
        worker.notify()
        return JSONResponse({"job": jid}, status_code=201)

    # ---- trabajos ----

    def job_view(j: dict[str, Any], log: bool = False) -> dict[str, Any]:
        out = {k: j[k] for k in ("id", "owner", "kind", "status", "player", "video_name", "session_dir", "error",
                                 "created_at", "started_at", "finished_at")}
        out["params"] = {k: v for k, v in j["params"].items() if k in ("view", "hand", "height_cm", "camera",
                                                                          "no_clips")}
        out["params"]["videos"] = [{k: v[k] for k in ("name", "view", "camera")}
                                   for v in j["params"].get("videos") or []]
        out["session_available"] = bool(j["session_dir"] and SAFE_NAME.match(j["session_dir"])
                                        and (root / j["session_dir"] / "session.json").is_file())
        if log:
            out["log"] = worker.tail(j["id"])
        return out

    @app.get("/api/jobs")
    def jobs(u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        rows = accounts.jobs(None if u["role"] == "admin" else u["username"])
        return JSONResponse([job_view(j) for j in rows])

    @app.get("/api/jobs/{jid}")
    def job(jid: int, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        j = accounts.job(jid)
        if j is None or (u["role"] != "admin" and j["owner"] != u["username"]):
            raise _not_found()
        return JSONResponse(job_view(j, log=True))

    # ---- reprocesar y borrar sesiones ----

    def editable(sid: str, u: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        d = visible_dir(sid, u)
        if u["role"] != "admin" and accounts.owner_of(session_player(d)) != u["username"]:
            raise _not_found()
        ses = json.loads((d / "session.json").read_text(encoding="utf-8"))
        return d, ses

    def number_rows(rows: Any, width: int, what: str) -> list[list[float]]:
        """Lista de filas de `width` números finitos y razonables."""
        ok = isinstance(rows, list) and len(rows) <= 60 and all(
            isinstance(r, list) and len(r) == width
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 100_000 for v in r)
            for r in rows)
        if not ok:
            raise bad(f"{what} no válido")
        return [[float(v) for v in r] for r in rows]

    @app.post("/api/sessions/{sid}/corrections", dependencies=guard)
    async def corrections(sid: str, request: Request, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        """Mano de tiro, aro y resultado indicados a mano; se guardan al reprocesar la sesión."""
        body = await body_json(request)
        cams = reprocessable(sid, u)[1]
        params: dict[str, Any] = {}
        if body.get("hand"):
            if body["hand"] not in ("right", "left"):
                raise bad("Mano no válida")
            params["hand"] = body["hand"]
        if body.get("hoops") is not None:
            if not isinstance(body["hoops"], dict) or not set(body["hoops"]) <= set(cams):
                raise bad("Aro no válido")
            params["hoops"] = {c: number_rows(r, 4, "Aro") for c, r in body["hoops"].items()}
            if any(r[3] <= 0 for rows in params["hoops"].values() for r in rows):
                raise bad("Aro no válido")
        if body.get("made") is not None:
            params["made"] = number_rows(body["made"], 2, "Resultado")
            if any(m not in (0, 1) for _, m in params["made"]):
                raise bad("Resultado no válido")
            params["made_session"] = cams[0]
        if not params:
            raise bad("No hay nada que corregir")
        return add_reprocess(sid, u, params)

    @app.post("/api/sessions/{sid}/reprocess", dependencies=guard)
    def reprocess(sid: str, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        reprocessable(sid, u)
        return add_reprocess(sid, u, {})

    def reprocessable(sid: str, u: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """La sesión y sus cámaras (la primera es la referencia), si se puede reprocesar."""
        _, ses = editable(sid, u)
        group = (ses.get("sync") or {}).get("group")
        if group and (root / str(group)).is_dir():
            raise bad("Este vídeo forma parte de una sesión de varias cámaras: no se reprocesa por separado")
        if ses.get("parent"):
            raise bad("Este clip se reprocesa con el vídeo completo al que pertenece")
        cams = ses.get("sessions") or [] if ses.get("type") == "multi" else [sid]
        if not cams or not all(isinstance(c, str) and has_file(root / c, "keypoints_raw.parquet") for c in cams):
            raise bad("A esta sesión le faltan los datos de pose: no se puede reprocesar")
        if accounts.has_pending(sid):
            raise bad("Ya hay un trabajo pendiente para esta sesión", 409)
        return ses, cams

    def add_reprocess(sid: str, u: dict[str, Any], params: dict[str, Any]) -> JSONResponse:
        ses = json.loads((root / sid / "session.json").read_text(encoding="utf-8"))
        jid = accounts.add_job(u["username"], "reanalyze", ses.get("player"), params, session_dir=sid)
        worker.notify()
        return JSONResponse({"job": jid}, status_code=201)

    @app.delete("/api/sessions/{sid}", dependencies=guard)
    def delete(sid: str, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        from shotlab.storage import delete_session

        d, ses = editable(sid, u)
        if ses.get("parent"):
            raise bad("Este clip forma parte de un vídeo completo: borra el vídeo completo")
        group = (ses.get("sync") or {}).get("group")
        if group and (root / str(group)).is_dir():
            raise bad("Este vídeo forma parte de una sesión de varias cámaras: borra la sesión completa")
        names = [sid]
        if ses.get("type") == "multi":
            # Solo las cámaras que de verdad son de este grupo
            for c in ses.get("sessions") or []:
                cam = read_json(root / c, "session.json") if isinstance(c, str) and SAFE_NAME.match(c) else None
                if cam and (cam.get("sync") or {}).get("group") == sid:
                    names += [c, *(cam.get("clips") or [])]
        names += ses.get("clips") or []
        names = [n for n in names if isinstance(n, str) and SAFE_NAME.match(n)]
        cur = accounts.job(worker.current) if worker.current else None
        if any(accounts.has_pending(n) for n in names) or (
                cur and cur["kind"] == "analyze" and (cur["player"] or "").lower() == (ses.get("player") or "").lower()):
            raise bad("Hay un análisis en curso de esta sesión; espera a que termine", 409)
        removed = []
        for n in names:
            p = root / n
            if p.is_dir() and not p.is_symlink():
                remove_tree(p, root)
                removed.append(n)
            if db.is_file():
                delete_session(db, n)
        # Los vídeos subidos (si vinieron de la web) también se borran
        for j in accounts.jobs_for_session(sid):
            for vp in {j.get("video_path"), *(v["path"] for v in j["params"].get("videos") or [])} - {None}:
                folder = Path(vp).parent
                if folder.parent.resolve() == uploads.resolve() and folder.is_dir() and not folder.is_symlink():
                    shutil.rmtree(folder, ignore_errors=True)
        return JSONResponse({"deleted": removed})

    # ---- inicio de sesión ----

    failures: dict[str, list[float]] = {}

    def throttled(key: str) -> bool:
        recent = [t for t in failures.get(key, []) if time.monotonic() - t < 600]
        failures[key] = recent
        return len(recent) >= 8

    @app.post("/api/login", dependencies=guard)
    async def login(request: Request, creds: HTTPBasicCredentials | None = Depends(basic)) -> JSONResponse:
        check_auth(creds)
        d = await body_json(request)
        name = str(d.get("username") or "").strip().lower()[:60]
        ip = request.client.host if request.client else "?"
        if throttled("u:" + name) or throttled("ip:" + ip):
            raise bad("Demasiados intentos fallidos; espera unos minutos", 429)
        token = accounts.login(name, str(d.get("password") or ""))
        if token is None:
            failures.setdefault("u:" + name, []).append(time.monotonic())
            failures.setdefault("ip:" + ip, []).append(time.monotonic())
            raise bad("Usuario o contraseña incorrectos", 401)
        failures.pop("u:" + name, None)
        secure = cookie_secure if cookie_secure is not None else (
            request.headers.get("x-forwarded-proto", request.url.scheme) == "https")
        resp = JSONResponse({"ok": True})
        resp.set_cookie(COOKIE, token, max_age=30 * 86400, httponly=True, samesite="strict", secure=secure, path="/")
        return resp

    @app.post("/api/logout", dependencies=guard)
    def logout(request: Request) -> JSONResponse:
        accounts.logout(request.cookies.get(COOKIE))
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(COOKIE, path="/")
        return resp

    @app.post("/api/me/password", dependencies=guard)
    async def change_password(request: Request, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        d = await body_json(request)
        try:
            accounts.change_password(u["username"], str(d.get("current") or ""), str(d.get("new") or ""))
        except ValueError as e:
            raise bad(str(e)) from None
        return JSONResponse({"ok": True, "relogin": True})

    # ---- usuarios (admin) ----

    @app.get("/api/users")
    def users(u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        require_admin(u)
        return JSONResponse(accounts.users())

    @app.post("/api/users", dependencies=guard)
    async def create_user(request: Request, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        require_admin(u)
        d = await body_json(request)
        try:
            r = accounts.create_user(str(d.get("username") or ""), str(d.get("password") or ""),
                                     str(d.get("role") or "user"))
        except ValueError as e:
            raise bad(str(e)) from None
        return JSONResponse(r, status_code=201)

    @app.patch("/api/users/{username}", dependencies=guard)
    async def update_user(username: str, request: Request, u: dict[str, Any] = Depends(identity)) -> JSONResponse:
        require_admin(u)
        d = await body_json(request)
        if username.lower() == u["username"].lower() and ("role" in d or "active" in d):
            raise bad("No puedes cambiar tu propio papel ni desactivarte")
        try:
            r = accounts.update_user(username, role=d.get("role"),
                                     active=None if "active" not in d else bool(d["active"]),
                                     password=d.get("password") or None)
        except KeyError:
            raise _not_found() from None
        except ValueError as e:
            raise bad(str(e)) from None
        return JSONResponse(r)


def run_server(results_dir: Path, host: str = "127.0.0.1", port: int = 8080, db_path: Path | None = None,
               write: bool = False) -> None:
    import uvicorn

    user = os.environ.get("SHOTLAB_USER") or None
    password = os.environ.get("SHOTLAB_PASSWORD") or None
    if bool(user) != bool(password):
        sys.exit("Define las dos variables SHOTLAB_USER y SHOTLAB_PASSWORD (o ninguna).")
    # Detrás de un proxy que ya autentica (Caddy + Authelia en el despliegue) no hace falta
    # una segunda contraseña: hay que pedirlo de forma explícita.
    behind_proxy = os.environ.get("SHOTLAB_TRUSTED_PROXY") == "1"
    write = write or os.environ.get("SHOTLAB_WRITE") == "1"
    # En modo escritura todo (salvo la página de entrada) exige iniciar sesión con una cuenta local
    if not is_loopback(host) and not (user and password) and not behind_proxy and not write:
        sys.exit(
            f"Negado: --host {host} expone el visor fuera de este servidor. Define SHOTLAB_USER y "
            "SHOTLAB_PASSWORD para activar la autenticación (y ponlo detrás de HTTPS), usa un túnel SSH, "
            "si un proxy ya autentica delante, SHOTLAB_TRUSTED_PROXY=1, o usa --write (cuentas propias)."
        )
    if password and len(password) < 12:
        sys.exit("SHOTLAB_PASSWORD debe tener al menos 12 caracteres.")
    if not Path(results_dir).is_dir():
        sys.exit(f"No existe la carpeta {results_dir}")
    max_mb = int(os.environ.get("SHOTLAB_MAX_UPLOAD_MB") or 4096)
    secure_env = os.environ.get("SHOTLAB_COOKIE_SECURE")
    app = create_app(results_dir, user, password, db_path, write=write, max_upload_mb=max_mb,
                     cookie_secure=None if secure_env is None else secure_env == "1")
    if write:
        from shotlab.web.accounts import Accounts

        if not Accounts(Path(results_dir).resolve().parent / "web.db").has_users():
            print("Aún no hay usuarios: crea el primer administrador con\n"
                  "  python -m shotlab user add <nombre> --admin", file=sys.stderr)
    auth = ("cuentas propias (web.db)" + (" + autenticación básica" if user else "") if write
            else "con autenticación básica" if user
            else "autenticación delegada en el proxy" if behind_proxy and not is_loopback(host)
            else "sin autenticación (solo local)")
    print(f"ShotLab visor en http://{host}:{port}/ · {auth} · {'ESCRITURA (sesiones, subidas, cola)' if write else 'solo lectura'} · sirviendo {Path(results_dir).resolve()}",
          file=sys.stderr)
    uvicorn.run(app, host=host, port=port, log_level="warning", server_header=False,
                proxy_headers=True, forwarded_allow_ips="127.0.0.1")
