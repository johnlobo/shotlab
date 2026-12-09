import json

from shotlab.storage import connect, history, players, save_session, sync


def _report(player, rec, height, elbows, included=None):
    included = included or [True] * len(elbows)
    return {
        "session": {"player": player, "recorded_at": rec, "player_height_cm": height, "fps": 60,
                    "n_shots": len(elbows), "video": "v.mp4", "camera": "cam1", "view": "side"},
        "view_estimate": {"view": "side"},
        "shots": [{"index": i + 1, "start": {"t": i}, "load_end": {"t": i + 0.3}, "release": {"t": i + 0.6,
                   "method": "x"}, "end": {"t": i + 1}, "confidence": 1.0 if inc else 0.2, "included": inc,
                   "metrics": {"elbow_at_release_deg": e, "knee_flexion_deg": None},
                   "assessment": {"elbow_at_release_deg": "ok", "knee_flexion_deg": "na"}}
                  for i, (e, inc) in enumerate(zip(elbows, included))],
    }


def test_save_is_idempotent_and_history(tmp_path):
    db = tmp_path / "s.db"
    with connect(db) as con:
        save_session(con, "a", _report("Pablo", "2026-10-01T10:00:00", 140, [170, 174, 172]))
        save_session(con, "a", _report("Pablo", "2026-10-01T10:00:00", 140, [170, 174, 172]))  # reanálisis
        save_session(con, "b", _report("pablo", "2026-11-01T10:00:00", 142, [176, 178, 100], [True, True, False]))
    with connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 2
        assert con.execute("SELECT COUNT(*) FROM shots").fetchone()[0] == 6
        assert con.execute("SELECT COUNT(*) FROM players").fetchone()[0] == 1  # nombre sin distinguir mayúsculas
        hs = [r[0] for r in con.execute("SELECT height_cm FROM player_heights ORDER BY date")]
        assert hs == [140, 142]
    h = history(db, "Pablo", ["elbow_at_release_deg"])
    assert [r["session_dir"] for r in h] == ["a", "b"]
    assert abs(h[0]["mean"] - 172) < 1e-9 and abs(h[0]["sd"] - 2.0) < 1e-9
    assert h[1]["n"] == 2 and abs(h[1]["mean"] - 177) < 1e-9  # el tiro dudoso no cuenta
    p = players(db)
    assert p[0]["sessions"] == 2 and p[0]["shots"] == 5 and p[0]["last_height_cm"] == 142


def test_sync_imports_and_prunes(tmp_path):
    out = tmp_path / "out"
    for name, rec in (("s1", "2026-10-01T10:00:00"), ("s2", "2026-10-02T10:00:00")):
        (out / name).mkdir(parents=True)
        (out / name / "report.json").write_text(json.dumps(_report("Ana", rec, 150, [170, 171])))
    db = tmp_path / "s.db"
    assert sync(db, out) == {"importadas": 2, "eliminadas": 0}
    (out / "s2" / "report.json").unlink()
    (out / "s2").rmdir()
    assert sync(db, out) == {"importadas": 1, "eliminadas": 1}
    with connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM shots").fetchone()[0] == 2
