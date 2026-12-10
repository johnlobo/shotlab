"""Modo escritura de la web: usuarios, jugadores, subidas, trabajos, borrado y permisos."""

import json
import sys

import pytest
from fastapi.testclient import TestClient

from shotlab.web.server import create_app

H = {"X-ShotLab": "1"}


def _session(root, name, player, **extra):
    d = root / name
    d.mkdir(parents=True)
    ses = {"player": player, "recorded_at": "2026-12-08T10:00:00", "video": "v.mp4", "n_shots": 1, **extra}
    (d / "session.json").write_text(json.dumps(ses))
    (d / "analysis.json").write_text(json.dumps({"shots": []}))
    (d / "normalized.mp4").write_bytes(b"x" * 100)
    (d / "keypoints_raw.parquet").write_bytes(b"x")
    return d


@pytest.fixture
def env(tmp_path):
    data = tmp_path / "data"
    root = data / "out"
    root.mkdir(parents=True)
    app = create_app(root, write=True, trusted_proxy=True, admins=("papa",), start_worker=False, max_upload_mb=1)
    c = TestClient(app)

    def as_(user):
        return {"Remote-User": user, **H}

    return c, app, root, data, as_


def test_identity_required_and_me(env):
    c, app, root, data, as_ = env
    assert c.get("/api/sessions").status_code == 401  # sin Remote-User
    r = c.get("/api/me", headers=as_("papa")).json()
    assert r["role"] == "admin" and r["write"] is True
    assert c.get("/api/me", headers=as_("ana")).json()["role"] == "user"


def test_players_and_visibility(env):
    c, app, root, data, as_ = env
    assert c.post("/api/players", json={"name": "Pablo", "height_cm": 140}, headers=as_("ana")).status_code == 201
    assert c.post("/api/players", json={"name": "pablo"}, headers=as_("luis")).status_code == 400  # duplicado
    assert c.post("/api/players", json={"name": "Hugo"}, headers=as_("luis")).status_code == 201
    _session(root, "pablo_1", "Pablo")
    _session(root, "hugo_1", "Hugo")
    _session(root, "cli_1", "SinDueño")
    ids = lambda u: sorted(s["id"] for s in c.get("/api/sessions", headers=as_(u)).json())  # noqa: E731
    assert ids("ana") == ["pablo_1"]
    assert ids("luis") == ["hugo_1"]
    assert ids("papa") == ["cli_1", "hugo_1", "pablo_1"]
    assert c.get("/api/sessions/hugo_1", headers=as_("ana")).status_code == 404
    assert c.get("/media/hugo_1/normalized.mp4", headers=as_("ana")).status_code == 404
    assert c.get("/media/pablo_1/normalized.mp4", headers=as_("ana")).status_code == 200
    names = [p["name"] for p in c.get("/api/players", headers=as_("ana")).json()["players"]]
    assert names == ["Pablo"]
    # El admin asigna un jugador del CLI a un usuario
    r = c.patch("/api/players/by-name/SinDueño", json={"owner": "luis"}, headers=as_("papa"))
    assert r.status_code == 200
    assert ids("luis") == ["cli_1", "hugo_1"]
    assert c.patch("/api/players/by-name/Hugo", json={"owner": "ana"}, headers=as_("luis")).status_code == 403


def test_csrf_guard(env):
    c, app, root, data, as_ = env
    r = c.post("/api/players", json={"name": "X"}, headers={"Remote-User": "ana"})
    assert r.status_code == 403  # sin X-ShotLab
    r = c.post("/api/players", json={"name": "X"}, headers={**as_("ana"), "Origin": "https://malo.example"})
    assert r.status_code == 403
    r = c.post("/api/players", json={"name": "X"}, headers={**as_("ana"), "Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403


def test_upload_creates_job_and_limits(env):
    c, app, root, data, as_ = env
    c.post("/api/players", json={"name": "Pablo", "height_cm": 140, "hand": "right"}, headers=as_("ana"))
    url = "/api/uploads?player=Pablo&filename=../../IMG 1.MOV&view=side"
    r = c.post(url, content=b"\x00" * 1000, headers=as_("ana"))
    assert r.status_code == 201, r.text
    job = app.state.accounts.job(r.json()["job"])
    assert job["status"] == "queued" and job["player"] == "Pablo"
    assert job["params"]["height_cm"] == 140 and job["params"]["hand"] == "right"
    vp = job["video_path"]
    assert vp.endswith("/IMG_1.mov") and (data / "uploads") in __import__("pathlib").Path(vp).parents
    # Otro usuario no puede subir para Pablo, ni ver su trabajo
    assert c.post(url, content=b"x", headers=as_("luis")).status_code == 404
    assert c.get(f"/api/jobs/{job['id']}", headers=as_("luis")).status_code == 404
    assert [j["id"] for j in c.get("/api/jobs", headers=as_("ana")).json()] == [job["id"]]
    # Extensión y tamaño
    assert c.post("/api/uploads?player=Pablo&filename=a.exe", content=b"x", headers=as_("ana")).status_code == 400
    big = b"x" * (1024 * 1024 + 10)
    assert c.post("/api/uploads?player=Pablo&filename=a.mp4", content=big, headers=as_("ana")).status_code == 413
    assert len(list((data / "uploads").iterdir())) == 1  # la subida rechazada no deja restos


def test_worker_runs_job(env, tmp_path):
    c, app, root, data, as_ = env
    c.post("/api/players", json={"name": "Pablo"}, headers=as_("ana"))
    jid = c.post("/api/uploads?player=Pablo&filename=a.mp4", content=b"x", headers=as_("ana")).json()["job"]
    w = app.state.worker
    # Un «análisis» falso: crea la carpeta de sesión y anuncia el resultado como el CLI
    fake = tmp_path / "fake.py"
    fake.write_text(
        "import json, pathlib, sys\n"
        f"d = pathlib.Path({str(root)!r}) / 'pablo_web'\n"
        "d.mkdir()\n"
        "(d / 'session.json').write_text(json.dumps({'player': 'Pablo'}))\n"
        "print('1/6 Normalizando…')\n"
        "print('Resultados en: ' + str(d))\n")
    w.command = lambda job: [sys.executable, str(fake)]
    job = app.state.accounts.next_job()
    w.run_job(job)
    j = c.get(f"/api/jobs/{jid}", headers=as_("ana")).json()
    assert j["status"] == "done", (j["error"], j["log"])
    assert j["session_dir"] == "pablo_web" and j["session_available"]
    assert "Normalizando" in j["log"]
    assert data.as_posix() not in j["log"]  # el registro no enseña rutas del servidor
    # Un fallo queda como error con su motivo
    jid2 = c.post("/api/uploads?player=Pablo&filename=b.mp4", content=b"x", headers=as_("ana")).json()["job"]
    w.command = lambda job: [sys.executable, "-c", "import sys; print('Error: vídeo ilegible'); sys.exit(2)"]
    w.run_job(app.state.accounts.next_job())
    j2 = c.get(f"/api/jobs/{jid2}", headers=as_("ana")).json()
    assert j2["status"] == "error" and "ilegible" in j2["error"]


def test_delete_and_reprocess(env):
    c, app, root, data, as_ = env
    c.post("/api/players", json={"name": "Pablo"}, headers=as_("ana"))
    _session(root, "pablo_full", "Pablo", clips=["pablo_full_tiro01"])
    _session(root, "pablo_full_tiro01", "Pablo", parent="pablo_full")
    # Un clip no se borra suelto
    assert c.delete("/api/sessions/pablo_full_tiro01", headers=as_("ana")).status_code == 400
    # Otro usuario no puede
    assert c.delete("/api/sessions/pablo_full", headers=as_("luis")).status_code == 404
    r = c.post("/api/sessions/pablo_full/reprocess", headers=as_("ana"))
    assert r.status_code == 201
    assert c.post("/api/sessions/pablo_full/reprocess", headers=as_("ana")).status_code == 409
    assert c.delete("/api/sessions/pablo_full", headers=as_("ana")).status_code == 409  # trabajo pendiente
    app.state.accounts.finish_job(r.json()["job"], True)
    r = c.delete("/api/sessions/pablo_full", headers=as_("ana"))
    assert r.status_code == 200 and sorted(r.json()["deleted"]) == ["pablo_full", "pablo_full_tiro01"]
    assert not (root / "pablo_full").exists() and not (root / "pablo_full_tiro01").exists()


def test_user_admin(env):
    c, app, root, data, as_ = env
    c.get("/api/me", headers=as_("ana"))
    assert c.get("/api/users", headers=as_("ana")).status_code == 403
    users = {u["username"]: u for u in c.get("/api/users", headers=as_("papa")).json()}
    assert users["papa"]["fixed_admin"] and users["ana"]["role"] == "user"
    assert c.patch("/api/users/ana", json={"active": False}, headers=as_("papa")).status_code == 200
    assert c.get("/api/me", headers=as_("ana")).status_code == 403
    assert c.patch("/api/users/papa", json={"role": "user"}, headers=as_("papa")).status_code == 400


def test_read_only_mode_has_no_write_routes(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    c = TestClient(create_app(root))
    assert c.get("/api/me").json()["write"] is False
    assert c.post("/api/players", json={"name": "X"}, headers=H).status_code in (404, 405)
    assert c.post("/api/uploads?player=X&filename=a.mp4", content=b"x", headers=H).status_code in (404, 405)
    assert not (tmp_path / "web.db").exists()
