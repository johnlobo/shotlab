import json
import shutil
import subprocess

import numpy as np
import pytest
from scipy.io import wavfile

from shotlab.config import Config, SyncConfig
from shotlab.sync import (
    audio_offset,
    create_group,
    match_releases,
    refine_with_releases,
    releases_only_offset,
)

SR = 48000


def _burst(rng, dur=0.04, tau=0.008, amp=0.8):
    t = np.arange(int(dur * SR)) / SR
    return amp * rng.normal(0, 1, t.size) * np.exp(-t / tau)


def make_audio(path, events, duration=12.0, gain=1.0, noise=0.01, seed=0, extra=()):
    """Audio con ruido de fondo, un zumbido grave y ataques (palmada, botes) en `events` (s)."""
    rng = np.random.default_rng(seed)
    n = int(duration * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, noise, n) + 0.05 * np.sin(2 * np.pi * 50 * t)
    for k, (te, amp) in enumerate(list(events) + list(extra)):
        b = _burst(rng, amp=amp)
        i = int(te * SR)
        if 0 <= i < n - b.size:
            x[i:i + b.size] += b
    x *= gain
    wavfile.write(str(path), SR, (np.clip(x, -1, 1) * 32000).astype(np.int16))


EVENTS_REF = [(1.5, 0.9), (4.2, 0.3), (6.8, 0.35), (9.1, 0.3)]  # palmada + botes


@pytest.mark.parametrize("offset", [0.8373, -2.4111, 0.0])
def test_audio_offset_recovers_shift(tmp_path, offset):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    make_audio(a, EVENTS_REF, seed=1)
    # En la cámara B cada evento ocurre en t_B = t_ref - offset; otro micrófono: menos ganancia, más ruido
    make_audio(b, [(t - offset, amp) for t, amp in EVENTS_REF], gain=0.4, noise=0.02, seed=2,
               extra=[(5.5, 0.5)])  # ruido que solo oye la cámara B
    r = audio_offset(a, b, SyncConfig())
    assert r.offset_s == pytest.approx(offset, abs=0.002)
    assert r.confidence >= 1.5
    assert r.window == "palmada"


def _whistle(dur=0.6, f=3100.0, trill=35.0):
    """Silbato: tono agudo con trino (la bola interior), con ataque rápido y nivel sostenido."""
    t = np.arange(int(dur * SR)) / SR
    env = np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.05)
    return env * np.sin(2 * np.pi * f * t + 6 * np.sin(2 * np.pi * trill * t)) \
        * (0.75 + 0.25 * np.sin(2 * np.pi * trill * t))


def _whistle_audio(path, at, gain, noise, seed, sound=None):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, noise, int(25 * SR))
    w = gain * (_whistle() if sound is None else sound)
    i = int(at * SR)
    x[i:i + w.size] += w
    wavfile.write(str(path), SR, (np.clip(x, -1, 1) * 32000).astype(np.int16))


def test_different_sounds_are_not_synced(tmp_path):
    """Un pitido distinto en cada vídeo: mejor no sincronizar que inventarse un desfase."""
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    _whistle_audio(a, 10.0, 0.7, 0.01, 1)
    _whistle_audio(b, 6.0, 0.4, 0.02, 2, _whistle(f=2300.0, trill=22.0))
    assert audio_offset(a, b, SyncConfig()).confidence < 1.5


@pytest.mark.parametrize("offset", [3.217, -7.904])
def test_audio_offset_with_whistle(tmp_path, offset):
    """Un solo toque de silbato, sin palmada, con otro nivel y otro ruido en cada cámara."""
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    _whistle_audio(a, 10.0, 0.7, 0.01, 1)
    _whistle_audio(b, 10.0 - offset, 0.15, 0.02, 2)
    r = audio_offset(a, b, SyncConfig())
    assert r.window == "sostenido" and r.similarity >= 0.85
    assert r.confidence >= 1.5
    assert r.offset_s == pytest.approx(offset, abs=0.01)


def test_audio_without_shared_events_has_low_confidence(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    make_audio(a, [], seed=1)
    make_audio(b, [], seed=2)
    r = audio_offset(a, b, SyncConfig())
    assert r.confidence < 1.5


def test_release_refinement_and_release_only():
    cfg = SyncConfig()
    ref = [3.0, 7.5, 12.1, 16.4]
    true_off = 1.2
    lag = 0.045  # retraso audio-vídeo distinto en el otro móvil
    cam = [t - true_off for t in ref]
    new, pairs, warn = refine_with_releases(ref, cam, true_off + lag, cfg)
    assert warn is None and len(pairs) == 4
    assert new == pytest.approx(true_off, abs=1e-9)
    # Corrección excesiva: se mantiene el audio y se avisa
    _, _, warn = refine_with_releases(ref, cam, true_off + 0.2, SyncConfig(max_release_correction_s=0.12,
                                                                           release_tolerance_s=0.3))
    assert warn
    # Sin audio: solo releases (con un tiro de más en cada cámara)
    off, n = releases_only_offset(ref + [20.0], cam + [1.0], cfg)
    assert n == 4 and off == pytest.approx(true_off, abs=1e-9)
    assert match_releases(ref, cam, true_off, 0.1)[0][:2] == (0, 0)


# ------------------------------------------------------------------------------------------


def _fake_session(root, name, camera, view, releases, audio_events, seed, elbow, made=None, fps=30, dur=10.0):
    d = root / name
    d.mkdir(parents=True)
    make_audio(d / "audio.wav", audio_events, duration=dur, seed=seed)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size=320x568:rate={fps}:duration={dur}", "-i", str(d / "audio.wav"),
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                    str(d / "normalized.mp4")], check=True)
    (d / "video_meta.json").write_text(json.dumps({"normalized": {"fps": fps, "width": 320, "height": 568}}))
    shots = []
    for i, tr in enumerate(releases):
        shots.append({"index": i + 1, "start": {"t": tr - 0.7}, "load_end": {"t": tr - 0.35},
                      "release": {"t": tr, "method": "x"}, "end": {"t": tr + 0.8}, "confidence": 1.0,
                      "view_estimate": {"view": view},
                      "metrics": {"elbow_at_release_deg": elbow, "knee_flexion_deg": 40.0, "load_to_release_s": 0.7},
                      "assessment": {}, "made": None if made is None else made[i],
                      "made_source": None if made is None else "auto"})
    ses = {"player": "Pablo", "recorded_at": "2026-10-01T10:00:00", "camera": camera, "view": view, "fps": fps,
           "n_shots": len(shots), "video": f"{camera}.mp4", "player_height_cm": 150}
    (d / "session.json").write_text(json.dumps(ses))
    (d / "report.json").write_text(json.dumps({"session": ses, "view_estimate": {"view": view}, "shots": shots}))
    return d


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="requiere FFmpeg")
def test_create_group_end_to_end(tmp_path):
    root = tmp_path / "out"
    off = 1.25  # la cámara frontal empezó a grabar 1,25 s más tarde
    ref_rel = [3.0, 6.0, 8.5]
    side = _fake_session(root, "leo_side", "lateral", "side", ref_rel, EVENTS_REF, 1, elbow=171.0)
    front = _fake_session(root, "leo_front", "frontal", "front", [t - off + 0.03 for t in ref_rel],
                          [(t - off, a) for t, a in EVENTS_REF], 2, elbow=150.0, made=[True, False, True])
    cfg = Config()
    cfg.storage.db_path = str(tmp_path / "s.db")
    g = create_group([side, front], cfg)

    sync = json.loads((g / "sync.json").read_text())
    cam = sync["cameras"][1]
    assert cam["method"] == "audio_palmada+releases"
    assert cam["offset_s"] == pytest.approx(off - 0.03, abs=0.003)  # los releases corrigen el desfase del audio
    assert len(cam["release_pairs"]) == 3

    rep = json.loads((g / "report.json").read_text())
    assert rep["session"]["type"] == "multi" and len(rep["shots"]) == 3
    s1 = rep["shots"][0]
    assert s1["metrics"]["elbow_at_release_deg"] == 171.0  # el ángulo sale de la cámara lateral
    assert s1["metrics_source"]["elbow_at_release_deg"] == "lateral"
    assert s1["made"] is True and s1["made_source"] == "auto:frontal"  # el acierto, de la frontal
    assert s1["assessment"]["elbow_at_release_deg"] == "ok"
    assert any("Aciertos: 2 de 3" in o["text"] for o in rep["observations"])

    assert (g / "combined.mp4").stat().st_size > 1000
    # Un clip por tiro, del vídeo combinado
    clips = rep["session"]["group_clips"]
    assert [c["shot"] for c in clips] == [1, 2, 3]
    assert all((g / "clips" / c["file"]).stat().st_size > 1000 for c in clips)
    assert all(a["end_s"] <= b["start_s"] + 1e-6 for a, b in zip(clips, clips[1:]))  # sin solaparse
    # Rehacer el grupo no crea otro ni mueve la sincronización
    assert create_group([side, front], cfg, replace=g) == g
    assert json.loads((g / "sync.json").read_text())["cameras"][1]["offset_s"] == cam["offset_s"]
    assert len(list((g / "clips").iterdir())) == 3 and len([d for d in root.iterdir() if d.is_dir()]) == 3
    assert json.loads((front / "session.json").read_text())["sync"]["group"] == g.name

    from shotlab.storage import connect, sync as db_sync

    # En el historial cuenta el grupo, una sola vez: ni una sesión ni unos tiros por cámara
    for rebuild in (False, True):
        if rebuild:
            assert db_sync(tmp_path / "s.db", root)["importadas"] == 1
        with connect(tmp_path / "s.db") as con:
            assert [r["session_dir"] for r in con.execute("SELECT session_dir FROM sessions")] == [g.name]
            assert con.execute("SELECT COUNT(*) FROM shots").fetchone()[0] == 3


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="requiere FFmpeg")
def test_group_that_cannot_be_synced(tmp_path):
    """Sin sonido ni tiros en común: se dice, y no hay vídeo combinado ni tiros emparejados a ojo."""
    root = tmp_path / "out"
    side = _fake_session(root, "leo_side", "lateral", "side", [3.0], [], 1, elbow=171.0)
    back = _fake_session(root, "leo_back", "trasera", "back", [3.1], [], 2, elbow=150.0)
    cfg = Config()
    cfg.storage.db_path = str(tmp_path / "s.db")
    g = create_group([side, back], cfg)
    ses = json.loads((g / "session.json").read_text())
    cam = json.loads((g / "sync.json").read_text())["cameras"][1]
    assert ses["synced"] is False and ses["counts"] is False
    assert cam["synced"] is False and cam["release_pairs"] == [] and cam["warnings"]
    assert not (g / "combined.mp4").exists()

    from shotlab.storage import connect

    with connect(tmp_path / "s.db") as con:  # cada cámara cuenta por separado
        assert {r["session_dir"] for r in con.execute("SELECT session_dir FROM sessions")} == {"leo_side", "leo_back"}


def test_secondary_camera_only_gives_what_it_can_measure():
    from shotlab.sync import _usable

    m = {"elbow_at_release_deg": 90.0, "wrist_peak_speed_torso_s": -1.0, "coach_lateral_miss_diam": 0.3}
    assert _usable({"metrics": m}, frontal=False)["metrics"] == m
    assert _usable({"metrics": m}, frontal=True)["metrics"] == {**m, "elbow_at_release_deg": None}
    guided = _usable({"metrics": m, "guided": True}, frontal=False)["metrics"]
    assert guided == {**dict.fromkeys(m), "coach_lateral_miss_diam": 0.3}
    assert m["elbow_at_release_deg"] == 90.0  # el informe de la cámara no cambia
