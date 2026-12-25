"""Modo escritura de la web: usuarios, jugadores, subidas, trabajos, borrado y permisos."""

import json
import sys
from pathlib import Path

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


PW = "contraseña-larga"


@pytest.fixture
def env(tmp_path):
    data = tmp_path / "data"
    root = data / "out"
    root.mkdir(parents=True)
    app = create_app(root, write=True, start_worker=False, max_upload_mb=1)
    acc = app.state.accounts
    acc.create_user("papa", PW, "admin")
    for u in ("ana", "luis"):
        acc.create_user(u, PW)
    clients = {}

    def client(user):
        if user not in clients:
            c = TestClient(app)
            assert c.post("/api/login", json={"username": user, "password": PW}, headers=H).status_code == 200
            clients[user] = c
        return clients[user]

    return client, app, root, data


def test_login_logout_and_me(env):
    client, app, root, data = env
    anon = TestClient(app)
    assert anon.get("/").status_code == 200  # la página de entrada se sirve sin sesión
    assert anon.get("/api/me").json()["logged_in"] is False
    assert anon.get("/api/sessions").status_code == 401
    assert anon.post("/api/login", json={"username": "ana", "password": "mala-contraseña"}, headers=H).status_code == 401
    assert anon.post("/api/login", json={"username": "nadie", "password": PW}, headers=H).status_code == 401
    r = anon.post("/api/login", json={"username": "Ana", "password": PW}, headers=H)
    assert r.status_code == 200
    ck = r.headers["set-cookie"].lower()
    assert "httponly" in ck and "samesite=strict" in ck
    me = anon.get("/api/me").json()
    assert me["logged_in"] and me["username"] == "ana" and me["role"] == "user"
    assert client("papa").get("/api/me").json()["role"] == "admin"
    anon.post("/api/logout", headers=H)
    assert anon.get("/api/sessions").status_code == 401


def test_login_throttling(env):
    client, app, root, data = env
    c = TestClient(app)
    for _ in range(8):
        c.post("/api/login", json={"username": "luis", "password": "x" * 12}, headers=H)
    assert c.post("/api/login", json={"username": "luis", "password": PW}, headers=H).status_code == 429


def test_password_change_and_reset(env):
    client, app, root, data = env
    c = client("ana")
    assert c.post("/api/me/password", json={"current": "mala", "new": "otra-contraseña"}, headers=H).status_code == 400
    assert c.post("/api/me/password", json={"current": PW, "new": "corta"}, headers=H).status_code == 400
    assert c.post("/api/me/password", json={"current": PW, "new": "otra-contraseña"}, headers=H).status_code == 200
    assert c.get("/api/me").json()["logged_in"] is False  # cambia la contraseña: se cierran sus sesiones
    c2 = TestClient(app)
    assert c2.post("/api/login", json={"username": "ana", "password": "otra-contraseña"}, headers=H).status_code == 200
    # El admin restablece la contraseña de otro
    assert client("papa").patch("/api/users/ana", json={"password": "nueva-contraseña"}, headers=H).status_code == 200
    assert c2.get("/api/me").json()["logged_in"] is False


def test_players_and_visibility(env):
    client, app, root, data = env
    ana, luis, papa = client("ana"), client("luis"), client("papa")
    assert ana.post("/api/players", json={"name": "Pablo", "height_cm": 140}, headers=H).status_code == 201
    assert luis.post("/api/players", json={"name": "pablo"}, headers=H).status_code == 400  # duplicado
    assert luis.post("/api/players", json={"name": "Hugo"}, headers=H).status_code == 201
    _session(root, "pablo_1", "Pablo")
    _session(root, "hugo_1", "Hugo")
    _session(root, "cli_1", "SinDueño")
    ids = lambda c: sorted(s["id"] for s in c.get("/api/sessions").json())  # noqa: E731
    assert ids(ana) == ["pablo_1"]
    assert ids(luis) == ["hugo_1"]
    assert ids(papa) == ["cli_1", "hugo_1", "pablo_1"]
    assert ana.get("/api/sessions/hugo_1").status_code == 404
    assert ana.get("/media/hugo_1/normalized.mp4").status_code == 404
    assert ana.get("/media/pablo_1/normalized.mp4").status_code == 200
    assert [p["name"] for p in ana.get("/api/players").json()["players"]] == ["Pablo"]
    # El admin asigna un jugador del CLI a un usuario
    assert papa.patch("/api/players/by-name/SinDueño", json={"owner": "luis"}, headers=H).status_code == 200
    assert ids(luis) == ["cli_1", "hugo_1"]
    assert luis.patch("/api/players/by-name/Hugo", json={"owner": "ana"}, headers=H).status_code == 403


def test_csrf_guard(env):
    client, app, root, data = env
    ana = client("ana")
    assert ana.post("/api/players", json={"name": "X"}).status_code == 403  # sin X-ShotLab
    r = ana.post("/api/players", json={"name": "X"}, headers={**H, "Origin": "https://malo.example"})
    assert r.status_code == 403
    r = ana.post("/api/players", json={"name": "X"}, headers={**H, "Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    # Tampoco se puede iniciar sesión desde otro origen
    anon = TestClient(app)
    r = anon.post("/api/login", json={"username": "ana", "password": PW}, headers={**H, "Origin": "https://malo.example"})
    assert r.status_code == 403


def _upload(c, name="a.mp4", content=b"x"):
    r = c.post("/api/uploads", params={"filename": name}, content=content, headers=H)
    assert r.status_code == 201, r.text
    return r.json()["upload"]


def _new_session(c, player, *views, **extra):
    vids = [{"upload": _upload(c, f"{v}.mp4"), "view": v} for v in views]
    return c.post("/api/sessions", json={"player": player, "videos": vids, **extra}, headers=H)


def test_upload_creates_job_and_limits(env):
    client, app, root, data = env
    ana, luis = client("ana"), client("luis")
    ana.post("/api/players", json={"name": "Pablo", "height_cm": 140, "hand": "right"}, headers=H)
    up = _upload(ana, "../../IMG 1.MOV", b"\x00" * 1000)
    assert app.state.accounts.jobs() == []  # subir no analiza nada hasta crear la sesión
    body = {"player": "Pablo", "videos": [{"upload": up, "view": "side"}]}
    # Otro usuario no puede usar ni a Pablo ni el vídeo de Ana
    luis.post("/api/players", json={"name": "Hugo"}, headers=H)
    assert luis.post("/api/sessions", json=body, headers=H).status_code == 404
    assert luis.post("/api/sessions", json={**body, "player": "Hugo"}, headers=H).status_code == 410
    r = ana.post("/api/sessions", json=body, headers=H)
    assert r.status_code == 201, r.text
    job = app.state.accounts.job(r.json()["job"])
    assert job["status"] == "queued" and job["player"] == "Pablo"
    assert job["params"]["height_cm"] == 140 and job["params"]["hand"] == "right"
    vp = Path(job["video_path"])
    assert vp.name == "IMG_1.mov" and (data / "uploads") in vp.parents
    assert ana.post("/api/sessions", json=body, headers=H).status_code == 410  # ya consumido
    assert luis.get(f"/api/jobs/{job['id']}").status_code == 404
    assert [j["id"] for j in ana.get("/api/jobs").json()] == [job["id"]]
    assert "uploads" not in ana.get(f"/api/jobs/{job['id']}").text  # sin rutas del servidor
    # Extensión y tamaño
    assert ana.post("/api/uploads?filename=a.exe", content=b"x", headers=H).status_code == 400
    big = b"x" * (1024 * 1024 + 10)
    assert ana.post("/api/uploads?filename=a.mp4", content=big, headers=H).status_code == 413
    assert len(list((data / "uploads").iterdir())) == 1  # la subida rechazada no deja restos


def test_session_with_several_cameras(env):
    client, app, root, data = env
    ana = client("ana")
    ana.post("/api/players", json={"name": "Pablo"}, headers=H)
    r = _new_session(ana, "Pablo", "back", "side", "back", height_cm=150)
    assert r.status_code == 201, r.text
    job = app.state.accounts.job(r.json()["job"])
    # La lateral pasa a ser la primera (referencia) y los nombres no se repiten
    assert [(v["view"], v["camera"]) for v in job["params"]["videos"]] == [
        ("side", "lateral"), ("back", "trasera"), ("back", "trasera2")]
    cmd = app.state.worker.command(job)
    assert cmd[3] == "analyze-multi" and [Path(c).name for c in cmd[4:7]] == ["side.mp4", "back.mp4", "back.mp4"]
    assert [cmd[i + 1] for i, c in enumerate(cmd) if c == "--view"] == ["side", "back", "back"]
    # Con un solo vídeo, el análisis de siempre con su vista
    job1 = app.state.accounts.job(_new_session(ana, "Pablo", "back").json()["job"])
    cmd1 = app.state.worker.command(job1)
    assert cmd1[3] == "analyze" and cmd1[cmd1.index("--view") + 1] == "back"


def test_session_input_is_validated(env):
    client, app, root, data = env
    ana = client("ana")
    ana.post("/api/players", json={"name": "Pablo"}, headers=H)
    up = _upload(ana)
    post = lambda videos: ana.post("/api/sessions", json={"player": "Pablo", "videos": videos}, headers=H)  # noqa: E731
    assert post([]).status_code == 400
    assert post("x").status_code == 400
    assert post([{"upload": up}]).status_code == 400  # falta la vista
    assert post([{"upload": up, "view": "top"}]).status_code == 400
    assert post([{"upload": up, "view": "side"}] * 2).status_code == 400  # repetido
    assert post([{"upload": "../../out", "view": "side"}]).status_code == 410
    assert _new_session(ana, "Pablo", *["side"] * 5).status_code == 400
    assert app.state.accounts.jobs() == []
    assert post([{"upload": up, "view": "side"}]).status_code == 201  # los errores no gastan el vídeo


def test_abandoned_uploads_are_removed(env):
    import os

    client, app, root, data = env
    ana = client("ana")
    old, recent = _upload(ana), _upload(ana)
    os.utime(data / "uploads" / old / "pending.json", (0, 0))
    _upload(ana)
    left = {p.name for p in (data / "uploads").iterdir()}
    assert old not in left and recent in left and len(left) == 2


def test_group_clips_and_reprocess(env):
    client, app, root, data = env
    ana, luis = client("ana"), client("luis")
    ana.post("/api/players", json={"name": "Pablo"}, headers=H)
    g = _session(root, "g1", "Pablo", type="multi", sessions=["cam_a", "cam_b"])
    (g / "keypoints_raw.parquet").unlink()  # un grupo no tiene pose propia
    (g / "clips").mkdir()
    (g / "clips" / "tiro_01.mp4").write_bytes(b"x" * 50)
    for c in ("cam_a", "cam_b"):
        _session(root, c, "Pablo", sync={"group": "g1"})
    assert ana.get("/media/g1/clips/tiro_01.mp4").status_code == 200
    assert luis.get("/media/g1/clips/tiro_01.mp4").status_code == 404
    assert ana.get("/media/g1/clips/otro.mp4").status_code == 404
    r = ana.post("/api/sessions/g1/reprocess", headers=H)
    assert r.status_code == 201
    calls = []
    w = app.state.worker
    w._run = lambda cmd, log, append=False, timeout_s=None: (calls.append((cmd[3], Path(cmd[4]).name)), (0, ""))[1]
    w.run_job(app.state.accounts.next_job())
    assert calls == [("reanalyze", "cam_a"), ("reanalyze", "cam_b"), ("regroup", "g1")]


def test_delete_group_removes_its_cameras(env):
    client, app, root, data = env
    ana = client("ana")
    ana.post("/api/players", json={"name": "Pablo"}, headers=H)
    jid = _new_session(ana, "Pablo", "side", "back").json()["job"]
    _session(root, "g1", "Pablo", type="multi", sessions=["cam_a", "cam_b", "otra"])
    for c in ("cam_a", "cam_b"):
        _session(root, c, "Pablo", sync={"group": "g1"})
    _session(root, "otra", "Pablo")  # la nombra el grupo, pero no es suya
    app.state.accounts.next_job()
    app.state.accounts.finish_job(jid, True, session_dir="g1")
    assert ana.delete("/api/sessions/cam_a", headers=H).status_code == 400  # una cámara no se borra suelta
    assert ana.post("/api/sessions/cam_a/reprocess", headers=H).status_code == 400
    r = ana.delete("/api/sessions/g1", headers=H)
    assert r.status_code == 200 and sorted(r.json()["deleted"]) == ["cam_a", "cam_b", "g1"]
    assert (root / "otra").is_dir()
    assert list((data / "uploads").iterdir()) == []  # y los dos vídeos subidos


def test_worker_runs_job(env, tmp_path):
    client, app, root, data = env
    ana = client("ana")
    ana.post("/api/players", json={"name": "Pablo"}, headers=H)
    jid = _new_session(ana, "Pablo", "side").json()["job"]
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
    w.run_job(app.state.accounts.next_job())
    j = ana.get(f"/api/jobs/{jid}").json()
    assert j["status"] == "done", (j["error"], j["log"])
    assert j["session_dir"] == "pablo_web" and j["session_available"]
    assert "Normalizando" in j["log"]
    assert data.as_posix() not in j["log"]  # el registro no enseña rutas del servidor
    # Un fallo queda como error con su motivo
    jid2 = _new_session(ana, "Pablo", "side").json()["job"]
    w.command = lambda job: [sys.executable, "-c", "import sys; print('Error: vídeo ilegible'); sys.exit(2)"]
    w.run_job(app.state.accounts.next_job())
    j2 = ana.get(f"/api/jobs/{jid2}").json()
    assert j2["status"] == "error" and "ilegible" in j2["error"]


def test_worker_reports_group_and_notes(env):
    client, app, root, data = env
    ana = client("ana")
    ana.post("/api/players", json={"name": "Pablo"}, headers=H)
    jid = _new_session(ana, "Pablo", "side", "back").json()["job"]
    _session(root, "g1", "Pablo", type="multi")
    out = f"⚠ Sin sincronizar: trasera\nGrupo en: {root / 'g1'}"
    app.state.worker.command = lambda job: [sys.executable, "-c", f"print({out!r})"]
    app.state.worker.run_job(app.state.accounts.next_job())
    j = ana.get(f"/api/jobs/{jid}").json()
    assert j["status"] == "done" and j["session_dir"] == "g1" and j["error"] == "Sin sincronizar: trasera"


def test_delete_and_reprocess(env):
    client, app, root, data = env
    ana, luis = client("ana"), client("luis")
    ana.post("/api/players", json={"name": "Pablo"}, headers=H)
    _session(root, "pablo_full", "Pablo", clips=["pablo_full_tiro01"])
    _session(root, "pablo_full_tiro01", "Pablo", parent="pablo_full")
    assert ana.delete("/api/sessions/pablo_full_tiro01", headers=H).status_code == 400  # un clip no va suelto
    assert luis.delete("/api/sessions/pablo_full", headers=H).status_code == 404
    r = ana.post("/api/sessions/pablo_full/reprocess", headers=H)
    assert r.status_code == 201
    assert ana.post("/api/sessions/pablo_full/reprocess", headers=H).status_code == 409
    assert ana.delete("/api/sessions/pablo_full", headers=H).status_code == 409  # trabajo pendiente
    app.state.accounts.finish_job(r.json()["job"], True)
    r = ana.delete("/api/sessions/pablo_full", headers=H)
    assert r.status_code == 200 and sorted(r.json()["deleted"]) == ["pablo_full", "pablo_full_tiro01"]
    assert not (root / "pablo_full").exists() and not (root / "pablo_full_tiro01").exists()


def test_user_admin(env):
    client, app, root, data = env
    ana, papa = client("ana"), client("papa")
    assert ana.get("/api/users").status_code == 403
    assert ana.post("/api/users", json={"username": "x1", "password": PW}, headers=H).status_code == 403
    r = papa.post("/api/users", json={"username": "pablo", "password": PW, "role": "user"}, headers=H)
    assert r.status_code == 201
    assert papa.post("/api/users", json={"username": "pablo", "password": PW}, headers=H).status_code == 400
    assert papa.post("/api/users", json={"username": "x2", "password": "corta"}, headers=H).status_code == 400
    users = {u["username"]: u for u in papa.get("/api/users").json()}
    assert set(users) == {"ana", "luis", "papa", "pablo"} and "password_hash" not in users["ana"]
    assert papa.patch("/api/users/ana", json={"active": False}, headers=H).status_code == 200
    assert ana.get("/api/sessions").status_code == 401  # desactivado: fuera
    assert papa.patch("/api/users/papa", json={"role": "user"}, headers=H).status_code == 400
    # Siempre queda al menos un admin activo
    with pytest.raises(ValueError):
        app.state.accounts.update_user("papa", role="user")


def test_read_only_mode_has_no_write_routes(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    c = TestClient(create_app(root))
    assert c.get("/api/me").json()["write"] is False
    assert c.post("/api/players", json={"name": "X"}, headers=H).status_code in (404, 405)
    assert c.post("/api/uploads?player=X&filename=a.mp4", content=b"x", headers=H).status_code in (404, 405)
    assert not (tmp_path / "web.db").exists()


def test_json_body_is_limited_before_reading_it_all(env):
    """El cuerpo de las rutas JSON (login incluido, sin sesión) se corta a 10 KB."""
    client, *_ = env
    c = TestClient(env[1])
    big = b'{"username": "' + b"a" * 20_000 + b'"}'
    r = c.post("/api/login", content=big, headers={**H, "Content-Type": "application/json"})
    assert r.status_code == 413
    # Sin Content-Length (cuerpo en trozos) también se corta
    def gen():
        for _ in range(20):
            yield b"a" * 1000
    r = c.post("/api/login", content=gen(), headers={**H, "Content-Type": "application/json"})
    assert r.status_code == 413


def test_corrections_reach_the_reanalysis(env):
    client, app, root, data = env
    ana, luis = client("ana"), client("luis")
    ana.post("/api/players", json={"name": "Pablo"}, headers=H)
    _session(root, "g1", "Pablo", type="multi", sessions=["cam_a", "cam_b"])
    for c in ("cam_a", "cam_b"):
        _session(root, c, "Pablo", sync={"group": "g1"})
    url = "/api/sessions/g1/corrections"
    good = {"hand": "right", "hoops": {"cam_b": [[5.0, 300, 210, 60]]}, "made": [[4.5, 1], [9.0, 0]]}
    assert luis.post(url, json=good, headers=H).status_code == 404
    assert ana.post(url, json=good).status_code == 403  # sin cabecera contra CSRF
    for wrong in ({}, {"hand": "x"}, {"hoops": {"otra": []}}, {"hoops": {"cam_a": [[1, 2, 3]]}},
                  {"hoops": {"cam_a": [[1, 2, 3, 0]]}}, {"hoops": {"cam_a": [[1, 2, 3, "4;rm"]]}}, {"made": [[1, 2]]}):
        assert ana.post(url, json=wrong, headers=H).status_code == 400, wrong
    assert ana.post("/api/sessions/cam_a/corrections", json={"hand": "left"}, headers=H).status_code == 400
    assert ana.post(url, json=good, headers=H).status_code == 201
    assert ana.post(url, json=good, headers=H).status_code == 409
    calls = []
    w = app.state.worker
    w._run = lambda cmd, log, append=False, timeout_s=None: (calls.append((cmd[3], Path(cmd[4]).name, cmd[5:])), (0, ""))[1]
    w.run_job(app.state.accounts.next_job())
    assert calls == [
        ("reanalyze", "cam_a", ["--hand", "right", "--set", "ball.made_marks=4.500,1.000,9.000,0.000"]),
        ("reanalyze", "cam_b", ["--hand", "right", "--set", "ball.hoop_marks=5.000,300.000,210.000,60.000"]),
        ("regroup", "g1", [])]


def test_corrections_in_clips_use_the_clip_clock(env):
    client, app, root, data = env
    ana = client("ana")
    ana.post("/api/players", json={"name": "Pablo"}, headers=H)
    _session(root, "full", "Pablo", clips=["full_tiro01"])
    _session(root, "full_tiro01", "Pablo", parent="full", clip_start_s=10.0)
    ana.post("/api/sessions/full/corrections", json={"hoops": {"full": [[12.0, 300, 210, 60]]}, "made": []}, headers=H)
    calls = []
    w = app.state.worker
    w._run = lambda cmd, log, append=False, timeout_s=None: (calls.append(cmd[5:]), (0, ""))[1]
    w.run_job(app.state.accounts.next_job())
    assert calls[1] == ["--set", "ball.hoop_marks=2.000,300.000,210.000,60.000", "--set", "ball.made_marks="]
