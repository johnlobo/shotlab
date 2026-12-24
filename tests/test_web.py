import json
import os

import pytest
from fastapi.testclient import TestClient

from shotlab.web.server import create_app, is_loopback


@pytest.fixture
def results(tmp_path):
    root = tmp_path / "out"
    s = root / "ana_2026-12-08_100000_img-1"
    (s / "plots").mkdir(parents=True)
    (s / "session.json").write_text(json.dumps({"player": "Ana", "recorded_at": "2026-12-08T10:00:00",
                                                "video": "IMG_1.MOV", "n_shots": 1, "fps": 60}))
    (s / "analysis.json").write_text(json.dumps({"warnings": [], "shots": [
        {"index": 1, "start": {"t": 1.0}, "release": {"t": 1.7, "method": "x"}, "confidence": 0.9,
         "metrics": {"elbow_at_release_deg": 171.0}}]}))
    (s / "normalized.mp4").write_bytes(bytes(range(256)) * 40)
    (s / "plots" / "angles.png").write_bytes(b"\x89PNG fake")
    (s / "keypoints_raw.parquet").write_bytes(b"no se sirve")
    (tmp_path / "secret.json").write_text('{"secreto": true}')
    # Enlace simbólico que apunta fuera de --dir
    os.symlink(tmp_path / "secret.json", s / "report.json")
    os.symlink(tmp_path, root / "escape")
    return root, s.name


def test_valid_session_ok(results):
    root, sid = results
    c = TestClient(create_app(root))
    assert c.get("/").status_code == 200
    r = c.get("/api/sessions")
    assert r.status_code == 200 and [x["id"] for x in r.json()] == [sid]
    r = c.get(f"/api/sessions/{sid}")
    assert r.status_code == 200
    d = r.json()
    assert d["video"] == f"/media/{sid}/normalized.mp4"
    assert d["shots"][0]["metrics"]["elbow_at_release_deg"] == 171.0
    assert d["source"] == "analysis.json"  # el report.json que escapa de --dir se ignora al servir
    assert c.get(f"/media/{sid}/normalized.mp4").status_code == 200
    assert c.get(f"/media/{sid}/plots/angles.png").status_code == 200
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in r.headers["content-security-policy"]


def test_video_supports_range(results):
    root, sid = results
    c = TestClient(create_app(root))
    r = c.get(f"/media/{sid}/normalized.mp4", headers={"Range": "bytes=10-19"})
    assert r.status_code == 206
    assert r.content == bytes(range(10, 20))
    assert r.headers["content-range"].startswith("bytes 10-19/")


@pytest.mark.parametrize("path", [
    "/api/sessions/..",
    "/api/sessions/escape",
    "/api/sessions/%2e%2e",
    "/media/..%2F..%2Fsecret.json/normalized.mp4",
    "/media/{sid}/..%2F..%2Fsecret.json",
    "/media/{sid}/report.json",  # enlace simbólico hacia fuera
    "/media/{sid}/keypoints_raw.parquet",  # fichero no permitido
    "/media/{sid}/plots/..%2F..%2F..%2Fsecret.png",
    "/media/escape/session.json",
    "/media/{sid}/%2Fetc%2Fpasswd",
    "/static/..%2Fserver.py",
    "/static/server.py",
])
def test_paths_outside_dir_are_404(results, path):
    root, sid = results
    c = TestClient(create_app(root))
    r = c.get(path.format(sid=sid))
    assert r.status_code == 404, path
    assert b"secreto" not in r.content


def test_basic_auth(results):
    root, sid = results
    c = TestClient(create_app(root, user="papa", password="una-clave-larga"))
    assert c.get(f"/api/sessions/{sid}").status_code == 401
    assert c.get(f"/media/{sid}/normalized.mp4").status_code == 401
    assert c.get(f"/api/sessions/{sid}", auth=("papa", "mala")).status_code == 401
    assert c.get(f"/api/sessions/{sid}", auth=("papa", "una-clave-larga")).status_code == 200


def test_loopback_detection():
    assert is_loopback("127.0.0.1") and is_loopback("::1") and is_loopback("localhost")
    assert not is_loopback("0.0.0.0") and not is_loopback("192.168.1.10")


def test_exposed_host_requires_auth_unless_trusted_proxy(tmp_path, monkeypatch):
    import uvicorn

    from shotlab.web import server

    monkeypatch.delenv("SHOTLAB_USER", raising=False)
    monkeypatch.delenv("SHOTLAB_PASSWORD", raising=False)
    monkeypatch.delenv("SHOTLAB_TRUSTED_PROXY", raising=False)
    started = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: started.append(1))

    with pytest.raises(SystemExit):
        server.run_server(tmp_path, host="0.0.0.0", port=8090)
    assert not started

    monkeypatch.setenv("SHOTLAB_TRUSTED_PROXY", "1")
    server.run_server(tmp_path, host="0.0.0.0", port=8090)
    assert started


# ---- Fase 4: jugadores, historial y evolución (solo lectura sobre shotlab.db) ----


def _player_db(root):
    from shotlab.storage import connect, save_session

    db = root.parent / "shotlab.db"
    with connect(db) as con:
        for k, (date, h) in enumerate((("2026-09-01T18:00:00", 140), ("2026-10-01T18:00:00", 142))):
            save_session(con, f"ana_s{k}", {
                "session": {"player": "Ana", "recorded_at": date, "player_height_cm": h, "fps": 60, "n_shots": 2},
                "view_estimate": {"view": "side"},
                "shots": [{"index": i + 1, "release": {"t": i}, "confidence": 1.0, "included": True,
                           "made": i == 0, "metrics": {"elbow_at_release_deg": 170.0 + k + i}} for i in range(2)]})
    return db


def test_players_api_reads_db_without_writing(results):
    import hashlib
    import os
    import stat

    root, sid = results
    db = _player_db(root)
    (root / "ana_s0").mkdir()  # solo esta sesión tiene carpeta: la otra no se enlaza
    digest = hashlib.sha256(db.read_bytes()).hexdigest()
    # Como en el contenedor: base de datos y carpeta en solo lectura
    os.chmod(db, stat.S_IRUSR | stat.S_IRGRP)
    os.chmod(db.parent, stat.S_IRUSR | stat.S_IXUSR)
    try:
        c = TestClient(create_app(root))
        r = c.get("/api/players")
        assert r.status_code == 200 and r.json()["db"] is True
        p = r.json()["players"][0]
        assert p["name"] == "Ana" and p["sessions"] == 2 and p["shots"] == 4
        d = c.get(f"/api/players/{p['id']}").json()
        assert d["totals"]["made"] == 2 and d["totals"]["made_known"] == 4
        assert [h["height_cm"] for h in d["heights"]] == [140, 142]
        assert [s["available"] for s in d["sessions"]] == [True, False]
        el = [h for h in d["history"] if h["key"] == "elbow_at_release_deg"]
        assert [round(h["mean"], 1) for h in el] == [170.5, 171.5]
        assert len([s for s in d["shots"] if s["key"] == "elbow_at_release_deg"]) == 4
        assert any(m["key"] == "elbow_at_release_deg" and m["reference"] for m in d["metrics"])
    finally:
        os.chmod(db.parent, stat.S_IRWXU)
        os.chmod(db, stat.S_IRUSR | stat.S_IWUSR)
    assert hashlib.sha256(db.read_bytes()).hexdigest() == digest  # nada se ha escrito


@pytest.mark.parametrize("path", ["/api/players/999", "/api/players/abc", "/api/players/1%3Bdrop",
                                  "/api/players/-1", "/api/players/" + "9" * 12])
def test_players_api_bad_ids_are_404(results, path):
    root, _ = results
    _player_db(root)
    assert TestClient(create_app(root)).get(path).status_code == 404


def test_players_api_without_db_and_no_write_routes(results):
    root, sid = results
    c = TestClient(create_app(root))
    r = c.get("/api/players")
    assert r.status_code == 200 and r.json() == {"db": False, "players": []}
    assert not (root.parent / "shotlab.db").exists()  # el visor no crea la base de datos
    for method in ("post", "put", "delete", "patch"):
        assert getattr(c, method)("/api/players").status_code == 405
        assert getattr(c, method)(f"/api/sessions/{sid}").status_code == 405
    assert c.get("/static/charts.js").status_code == 200


def test_session_api_passes_focus(results):
    root, sid = results
    d = root / sid
    rep = {"session": {"player": "Ana"}, "shots": [], "observations": [],
           "focus": {"status": "con_prioridades", "priorities": [
               {"fault_id": "timing_potencia", "name": "X", "drills": [
                   {"id": "a", "name": "Ej", "source_url": "https://example.org/p/1"}]}]}}
    (d / "report.json").unlink()  # el fixture lo dejaba como enlace simbólico hacia fuera
    (d / "report.json").write_text(json.dumps(rep))
    r = TestClient(create_app(root)).get(f"/api/sessions/{sid}").json()
    assert r["focus"]["priorities"][0]["fault_id"] == "timing_potencia"
    assert r["focus"]["priorities"][0]["drills"][0]["source_url"] == "https://example.org/p/1"


def test_player_api_includes_focus_trend(results):
    from shotlab.storage import connect, save_session

    root, _ = results
    db = root.parent / "shotlab.db"
    k = "coach_wrist_rise_lag_s"
    with connect(db) as con:
        for i, (date, lag, det) in enumerate((("2026-09-01T18:00:00", 0.30, True), ("2026-10-01T18:00:00", 0.05, False))):
            name = f"pablo_s{i}"
            focus = {"priorities": [{"fault_id": "timing_potencia", "orientative": False, "evidence": []}] if i == 0 else [],
                     "checked": [{"fault_id": "timing_potencia", "status": "detectado" if det else "no_detectado"}]}
            rep = {"session": {"player": "Pablo", "recorded_at": date, "fps": 60, "n_shots": 3},
                   "shots": [{"index": j + 1, "release": {"t": j}, "confidence": 1.0, "included": True,
                              "metrics": {k: lag}} for j in range(3)], "focus": focus}
            save_session(con, name, rep)
            (root / name).mkdir()
            (root / name / "report.json").write_text(json.dumps(rep))
    c = TestClient(create_app(root))
    pid = c.get("/api/players").json()["players"][0]["id"]
    d = c.get(f"/api/players/{pid}").json()
    assert d["focus_trend"]["status"] == "mejorado" and d["focus_trend"]["fault_id"] == "timing_potencia"
    assert len(d["focus_trend_history"]) == 2


def test_icons_are_served_and_linked(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    c = TestClient(create_app(root))
    page = c.get("/").text
    for url, kind in (("/favicon.ico", "image/x-icon"), ("/static/icon.svg", "image/svg+xml"),
                      ("/static/apple-touch-icon.png", "image/png")):
        assert f'href="{url}"' in page
        r = c.get(url)
        assert r.status_code == 200 and r.headers["content-type"].startswith(kind)
