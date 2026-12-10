import json
import shutil
import subprocess

import pytest

from shotlab.clips import clip_windows, cut_clip, make_clips
from shotlab.config import Config
from shotlab.video import probe


def _shot(i, t0, tr, t1):
    return {"index": i, "start": {"t": t0}, "release": {"t": tr}, "end": {"t": t1}, "confidence": 1.0}


def test_clip_windows_pad_and_no_overlap():
    shots = [_shot(1, 3.0, 3.6, 4.4), _shot(2, 8.0, 8.6, 9.4), _shot(3, 30.0, 30.6, 31.4)]
    w = clip_windows(shots, duration=40.0, pad_s=5.0)
    assert w[0] == (0.0, 6.2)  # empieza en 0 (no hay 5 s antes) y corta en el punto medio con el 2
    assert w[1] == (6.2, 14.4)  # punto medio con el 1; 5 s después del final (el 3 queda lejos)
    assert w[2] == (25.0, 36.4)
    assert all(a < b for a, b in w) and all(w[i][1] <= w[i + 1][0] for i in range(2))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="requiere FFmpeg")
def test_cut_clip_is_frame_accurate(tmp_path):
    src = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=60:duration=6",
                    "-f", "lavfi", "-i", "sine=duration=6", "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)], check=True)
    dst = tmp_path / "c.mp4"
    cut_clip(src, dst, 1.5, 4.0, None)
    info = probe(dst)
    assert abs(info.duration - 2.5) < 0.1 and info.has_audio


def test_make_clips_links_parent_and_children(tmp_path, monkeypatch):
    import shotlab.pipeline as pl
    import shotlab.clips as cl
    from shotlab.storage import connect, save_session

    out = tmp_path / "out"
    parent = out / "ana_x"
    parent.mkdir(parents=True)
    shots = [_shot(1, 2.0, 2.6, 3.4), _shot(2, 12.0, 12.6, 13.4)]
    ses = {"player": "Ana", "recorded_at": "2026-10-01T10:00:00", "video": "v.mp4", "fps": 60}
    (parent / "session.json").write_text(json.dumps(ses))
    (parent / "report.json").write_text(json.dumps({"session": ses, "shots": shots}))
    (parent / "video_meta.json").write_text(json.dumps({"source": {"duration": 20.0}, "normalized": {"duration": 20.0}}))
    src = tmp_path / "v.mp4"
    src.write_bytes(b"x")
    cuts = []
    monkeypatch.setattr(cl, "cut_clip", lambda s, d, a, b, c: (cuts.append((a, b, c)), d.write_bytes(b"x")))

    def fake_run(video, player, out_root, cfg, camera, session_name):
        assert cfg.clips.enabled is False  # sin clips de clips
        d = out_root / session_name
        d.mkdir()
        s = {"player": player, "recorded_at": "2026-10-01T10:00:00", "fps": 60, "n_shots": 1}
        (d / "session.json").write_text(json.dumps(s))
        (d / "report.json").write_text(json.dumps({"session": s, "shots": [_shot(1, 5.0, 5.6, 6.4)]}))
        return d

    monkeypatch.setattr(pl, "run_analysis", fake_run)
    cfg = Config()
    cfg.storage.db_path = str(tmp_path / "s.db")
    with connect(cfg.storage.db_path) as con:  # el padre estaba en la BD antes de partirse
        save_session(con, "ana_x", {"session": ses, "shots": [dict(s, included=True, metrics={}) for s in shots]})
    kids = make_clips(parent, src, cfg, "Ana")
    assert [k.name for k in kids] == ["ana_x_tiro01", "ana_x_tiro02"]
    assert cuts[0][:2] == (0.0, 7.7) and cuts[1][:2] == (7.7, 18.4)
    assert cuts[1][2].isoformat().startswith("2026-10-01T10:00:07")  # fecha del clip = padre + inicio
    k2 = json.loads((kids[1] / "session.json").read_text())
    assert k2["parent"] == "ana_x" and k2["clip_index"] == 2 and k2["expected_release_s"] == pytest.approx(4.9)
    assert json.loads((parent / "session.json").read_text())["clips"] == ["ana_x_tiro01", "ana_x_tiro02"]
    with connect(cfg.storage.db_path) as con:
        names = [r["session_dir"] for r in con.execute("SELECT session_dir FROM sessions")]
    assert sorted(names) == ["ana_x_tiro01", "ana_x_tiro02"]  # el padre ya no cuenta: los tiros, una vez
