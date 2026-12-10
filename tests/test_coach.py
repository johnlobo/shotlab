import numpy as np
import pytest

from shotlab.coach import build_focus, coach_features, detect, required_count
from shotlab.config import Config
from shotlab.drills import load_catalog
from shotlab.metrics import body_scale, compute_angles, detect_shooting_hand, shot_metrics
from shotlab.phases import detect_shots
from shotlab.signals import smooth_keypoints
from shotlab.synthetic import synthetic_shots
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent.parent / "drills.example.json"
RELEASES = tuple(1.5 + 2.5 * i for i in range(6))


def synthetic_report(knee_lead_s=0.0, fps=60, n=6, height=150.0):
    """Report sintético (como report.json) con métricas del coach calculadas desde la cinemática."""
    cfg = Config()
    df, _ = synthetic_shots(fps=fps, release_times=RELEASES[:n], noise_px=1.0, knee_lead_s=knee_lead_s)
    sm, _ = smooth_keypoints(df, fps, cfg.signals)
    side = detect_shooting_hand(sm).side
    sc = body_scale(sm, cfg.metrics)
    ang = compute_angles(sm, side, sc, fps, cfg.signals)
    shots = detect_shots(ang, fps, cfg.phases)
    out = []
    for s in shots:
        s.metrics = shot_metrics(ang, s, sc)
        d = s.to_dict()
        d["view_estimate"] = {"view": "side"}
        d["included"] = True
        d["metrics"].update(coach_features(d, sm, ang, side, sc.facing, "side", None))
        out.append(d)
    return {"session": {"player": "Pablo", "player_height_cm": height, "fps": fps},
            "view_estimate": {"view": "side"}, "shots": out}


def test_required_count():
    cfg = Config().coach
    assert required_count(10, cfg) == 4 and required_count(20, cfg) == 8
    assert required_count(6, cfg) == 3 and required_count(5, cfg) == 3 and required_count(3, cfg) == 2


def test_timing_potencia_is_top_priority_from_kinematics():
    rep = synthetic_report(knee_lead_s=0.45)
    lags = [s["metrics"]["coach_wrist_rise_lag_s"] for s in rep["shots"]]
    drives = [s["metrics"]["coach_knee_drive_at_release"] for s in rep["shots"]]
    assert all(l > 0.05 for l in lags) and all(d < 0.2 for d in drives)  # piernas terminan antes
    focus = build_focus(rep, [], Config(), load_catalog(EXAMPLE))
    assert focus["status"] == "con_prioridades"
    p = focus["priorities"][0]
    assert p["fault_id"] == "timing_potencia" and not p["orientative"]
    assert any(e["kind"] == "patron" for e in p["evidence"])
    assert [d["id"] for d in p["drills"]] == ["subida-unica-pared"]
    assert 9 <= focus["routine"]["total_min"] <= 11
    assert any("fuerza" in n for n in p["notes"])  # 150 cm < 160 cm: nota de cautela para niños


def test_healthy_session_has_no_faults():
    rep = synthetic_report(knee_lead_s=0.0)
    assert all(s["metrics"]["coach_wrist_rise_lag_s"] < 0 for s in rep["shots"])  # el balón sube con las piernas
    focus = build_focus(rep, [], Config(), load_catalog(EXAMPLE))
    assert focus["status"] == "sin_fallos" and focus["priorities"] == []


def test_too_few_shots_claims_nothing():
    rep = synthetic_report(knee_lead_s=0.45, n=2)
    focus = build_focus(rep, [], Config(), [])
    assert focus["status"] == "insuficiente" and focus["priorities"] == []


def _shot(i, **m):
    return {"index": i, "included": True, "made": None, "view_estimate": {"view": "side"}, "metrics": m}


def _history(key, values, made=None):
    return [{"session_dir": f"s{k // 5}", "recorded_at": "2026-09-01", "key": key, "value": v,
             "made": None if made is None else made[k]} for k, v in enumerate(values)]


def test_baseline_from_history_detects_deviation_and_limits_to_two():
    rng = np.random.default_rng(0)
    # Historial sano: ángulo de salida ~52°, tronco ~3°, deriva ~0.05 torsos, codo set ~70°
    hist = (_history("launch_angle_deg", list(52 + rng.normal(0, 1.5, 12)))
            + _history("trunk_lean_at_release_deg", list(3 + rng.normal(0, 1, 12)))
            + _history("coach_landing_drift_torso", list(0.05 + np.abs(rng.normal(0, 0.03, 12))))
            + _history("coach_wrist_forward_max_torso", list(0.3 + rng.normal(0, 0.03, 12))))
    # Sesión con tres fallos a la vez: plano, desequilibrio y balón separado
    shots = [_shot(i, launch_angle_deg=43 + rng.normal(0, 1), trunk_lean_at_release_deg=3.0,
                   coach_landing_drift_torso=0.6, coach_wrist_forward_max_torso=0.7) for i in range(1, 11)]
    rep = {"session": {"player": "Ana", "player_height_cm": 175}, "view_estimate": {"view": "side"}, "shots": shots}
    res = {r["fault_id"]: r for r in detect(shots, hist, rep, Config().coach)}
    assert res["arco_plano"]["status"] == "detectado"
    ev = next(e for e in res["arco_plano"]["evidence"] if e["signal"] == "launch_angle_deg")
    assert ev["baseline_source"] == "historial" and ev["n_affected"] >= 8
    assert res["equilibrio_caida"]["status"] == "detectado"
    assert res["balon_lejos_cuerpo"]["status"] == "detectado"
    focus = build_focus(rep, hist, Config(), [])
    assert len(focus["priorities"]) == 2  # nunca más de 2 por sesión
    scores = [p["score"] for p in focus["priorities"]]
    assert scores == sorted(scores, reverse=True)
    assert not any("fuerza" in n for p in focus["priorities"] for n in p["notes"])  # adulto: sin nota


def test_minority_deviation_and_non_side_view_are_not_asserted():
    shots = [_shot(i, launch_angle_deg=52.0) for i in range(1, 9)]
    shots[0]["metrics"]["launch_angle_deg"] = 40.0  # solo 1 de 8: no basta
    rep = {"session": {}, "view_estimate": {"view": "side"}, "shots": shots}
    assert build_focus(rep, [], Config(), [])["status"] == "sin_fallos"
    # Vista diagonal: el mismo patrón se presenta como orientativo
    hist = _history("launch_angle_deg", [52.0, 51.0, 53.0, 52.5, 51.5])
    shots = [_shot(i, launch_angle_deg=42.0) for i in range(1, 7)]
    for s in shots:
        s["view_estimate"] = {"view": "diagonal"}
    rep = {"session": {}, "view_estimate": {"view": "diagonal"}, "shots": shots}
    p = build_focus(rep, hist, Config(), [])["priorities"][0]
    assert p["fault_id"] == "arco_plano" and p["orientative"] and p["headline"].startswith("Posible")


def test_focus_observations_go_first_and_are_not_duplicated(tmp_path):
    import json

    import pandas as pd

    from shotlab.coach import coach_session

    rep = synthetic_report(knee_lead_s=0.45)
    # Sesión mínima en disco: report + series (coach no recalcula la pose)
    cfg = Config()
    df, _ = synthetic_shots(fps=60, release_times=RELEASES, noise_px=1.0, knee_lead_s=0.45)
    sm, _ = smooth_keypoints(df, 60, cfg.signals)
    sc = body_scale(sm, cfg.metrics)
    compute_angles(sm, "right", sc, 60, cfg.signals).to_parquet(tmp_path / "angles.parquet")
    sm.to_parquet(tmp_path / "keypoints_smooth.parquet")
    rep["observations"] = [{"level": "info", "text": "6 tiros detectados."}]
    (tmp_path / "report.json").write_text(json.dumps(rep))
    cfg.storage.enabled = False
    cfg.coach.drills_path = str(EXAMPLE)
    for _ in range(2):  # regenerar no duplica
        coach_session(tmp_path, cfg)
    out = json.loads((tmp_path / "report.json").read_text())
    kinds = [o.get("kind") for o in out["observations"]]
    assert kinds[0] == "focus" and kinds.count("focus") == 1
    assert "desconexión" in out["observations"][0]["text"].lower()
    assert out["observations"][1]["text"] == "6 tiros detectados."
    assert out["focus"]["priorities"][0]["fault_id"] == "timing_potencia"


def _sess(name, date, prio=None, detected=None):
    focus = None
    if prio is not None or detected is not None:
        focus = {"priorities": [] if prio is None else [
            {"fault_id": prio, "orientative": False,
             "evidence": [{"kind": "patron", "signal": prio}]}],
            "checked": [{"fault_id": f, "status": "detectado"} for f in (detected or [])]}
    return {"session_dir": name, "recorded_at": date, "focus": focus}


def _hist(name, key, mean):
    return {"session_dir": name, "key": key, "mean": mean, "sd": 0.05, "n": 5, "n_approx": 0}


def test_priority_trend_states():
    from shotlab.coach import priority_trend

    k = "coach_wrist_rise_lag_s"
    s1 = _sess("s1", "2026-10-01", prio="timing_potencia", detected=["timing_potencia"])
    # Mejora: el retraso baja de 0,30 a 0,05 s y ya no se detecta
    t = priority_trend([s1, _sess("s2", "2026-10-08", detected=[])], [_hist("s1", k, 0.30), _hist("s2", k, 0.05)])
    assert t["status"] == "mejorado" and "0,30 → 0,05" in t["text"]
    # Empeora
    t = priority_trend([s1, _sess("s2", "2026-10-08", detected=["timing_potencia"])],
                       [_hist("s1", k, 0.20), _hist("s2", k, 0.40)])
    assert t["status"] == "empeorado"
    # Se mantiene
    t = priority_trend([s1, _sess("s2", "2026-10-08", detected=["timing_potencia"])],
                       [_hist("s1", k, 0.30), _hist("s2", k, 0.31)])
    assert t["status"] == "se_mantiene"
    # La prioridad es de la última sesión: pendiente de medir
    assert priority_trend([s1], [_hist("s1", k, 0.3)])["status"] == "pendiente"
    # Sin prioridades en ninguna sesión
    assert priority_trend([_sess("s1", "2026-10-01", detected=[])], []) is None


def test_single_shot_is_compared_with_history_not_judged():
    hist = _history("coach_wrist_rise_lag_s", [-0.25, -0.24, -0.27, -0.26, -0.25])
    shots = [_shot(1, coach_wrist_rise_lag_s=0.20, coach_knee_drive_at_release=0.01)]
    rep = {"session": {"player": "Ana"}, "view_estimate": {"view": "side"}, "shots": shots}
    f = build_focus(rep, hist, Config(), [])
    assert f["status"] == "tiro_individual" and f["priorities"] == []
    r = next(x for x in f["shot_review"] if x["signal"] == "coach_wrist_rise_lag_s")
    assert r["deviates"] and r["fault_id"] == "timing_potencia" and r["n_history"] == 5
    # Sin historial: sigue siendo insuficiente
    assert build_focus(rep, [], Config(), [])["status"] == "insuficiente"
