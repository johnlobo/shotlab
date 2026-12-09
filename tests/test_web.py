import json
import os

import pytest
from fastapi.testclient import TestClient

from shotlab.web.server import create_app, is_loopback


@pytest.fixture
def results(tmp_path):
    root = tmp_path / "out"
    s = root / "hugo_2026-12-08_100000_img-1"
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
