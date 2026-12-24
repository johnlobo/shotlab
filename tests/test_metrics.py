import numpy as np
import pytest

from shotlab.config import Config
from shotlab.metrics import (
    angle_deg,
    body_scale,
    compute_angles,
    detect_shooting_hand,
    facing_direction,
    inclination_deg,
)
from shotlab.signals import smooth_keypoints
from shotlab.synthetic import synthetic_shots


def test_angle_known_values():
    b = np.array([[0.0, 0.0]] * 4)
    a = np.array([[1, 0], [1, 0], [1, 0], [1, 1]], float)
    c = np.array([[0, 1], [-1, 0], [1, 0], [-1, -1]], float)
    np.testing.assert_allclose(angle_deg(a, b, c), [90, 180, 0, 180], atol=1e-9)


def test_angle_is_rotation_and_scale_invariant():
    rng = np.random.default_rng(1)
    a, b, c = rng.normal(size=(3, 50, 2))
    base = angle_deg(a, b, c)
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    np.testing.assert_allclose(angle_deg(3 * a @ R.T + 5, 3 * b @ R.T + 5, 3 * c @ R.T + 5), base, atol=1e-9)


def test_angle_degenerate_and_nan():
    out = angle_deg(np.array([[0, 0], [np.nan, 0]]), np.array([[0, 0], [0, 0]]), np.array([[1, 0], [1, 0]]))
    assert np.isnan(out).all()


def test_inclination_signs():
    hip = np.array([[0.0, 0.0]])
    assert inclination_deg(hip, np.array([[0.0, -1.0]]))[0] == pytest.approx(0)
    assert inclination_deg(hip, np.array([[1.0, -1.0]]), facing=1)[0] == pytest.approx(45)
    assert inclination_deg(hip, np.array([[1.0, -1.0]]), facing=-1)[0] == pytest.approx(-45)
    assert inclination_deg(hip, np.array([[-1.0, -1.0]]), facing=-1)[0] == pytest.approx(45)


@pytest.mark.parametrize("hand,facing", [("right", 1), ("left", 1), ("right", -1), ("left", -1)])
def test_hand_and_facing_detection(hand, facing):
    df, _ = synthetic_shots(fps=60, hand=hand, facing=facing, noise_px=1.0)
    sm, _ = smooth_keypoints(df, 60, Config().signals)
    res = detect_shooting_hand(sm)
    assert res.side == hand
    assert res.confidence > 0.5
    assert facing_direction(sm) == facing


def test_angles_match_synthetic_profile():
    cfg = Config()
    df, truth = synthetic_shots(fps=120, knee_min=110, elbow_set=55, elbow_release=170)
    sm, _ = smooth_keypoints(df, 120, cfg.signals)
    sc = body_scale(sm, cfg.metrics)
    ang = compute_angles(sm, "right", sc, 120, cfg.signals)
    assert sc.torso_px == pytest.approx(120, rel=0.02)
    assert np.nanmin(ang["knee"]) == pytest.approx(110, abs=1.5)
    i = int(np.argmin(np.abs(ang["t"] - truth[0].release_t)))
    assert ang["elbow"].iat[i] == pytest.approx(170, abs=2)
    assert ang["trunk_lean"].median() == pytest.approx(10, abs=0.5)


def test_height_cm_scale():
    cfg = Config()
    cfg.metrics.height_cm = 150
    df, _ = synthetic_shots(fps=60)
    sm, _ = smooth_keypoints(df, 60, cfg.signals)
    sc = body_scale(sm, cfg.metrics)
    assert sc.height_cm == 150 and sc.stature_torso is not None
    # Sintético: piernas 2 torsos + torso + 0.45 hasta la nariz ≈ 3.4 torsos nariz-tobillo → /0.87
    assert sc.stature_torso == pytest.approx(3.4 / 0.87, rel=0.05)


def test_scale_is_per_frame_when_camera_distance_changes():
    """La cámara se acerca a mitad del vídeo (el jugador pasa de 120 a 240 px de torso):
    las alturas relativas y la detección no deben cambiar."""
    from shotlab.phases import detect_shots

    cfg = Config()
    fps = 60
    df, truth = synthetic_shots(fps=fps, release_times=(1.5, 4.5), duration=6.0)
    zoom = np.interp(df["t"], [2.5, 3.5], [1.0, 2.0])  # acercamiento gradual de 1 s
    for c in df.columns:
        if c.endswith("_x") or c.endswith("_y"):
            df[c] = df[c] * zoom
    sm, _ = smooth_keypoints(df, fps, cfg.signals)
    sc = body_scale(sm, cfg.metrics)
    ang = compute_angles(sm, "right", sc, fps, cfg.signals)
    shots = detect_shots(ang, fps, cfg.phases)
    assert len(shots) == 2
    from shotlab.metrics import shot_metrics

    h = [shot_metrics(ang, s, sc)["release_height_rel_stature"] for s in shots]
    assert h[0] == pytest.approx(h[1], abs=0.02)
    v = [shot_metrics(ang, s, sc)["wrist_peak_speed_torso_s"] for s in shots]
    assert v[0] == pytest.approx(v[1], rel=0.05)


@pytest.mark.parametrize("half_width,view", [(0.08, "side"), (0.25, "diagonal"), (0.38, "front")])
def test_view_estimate(half_width, view):
    from shotlab.metrics import estimate_view

    df, _ = synthetic_shots(fps=60, shoulder_half_width=half_width)
    sm, _ = smooth_keypoints(df, 60, Config().signals)
    assert estimate_view(sm, Config().metrics)["view"] == view


def test_back_view_is_taken_from_the_declared_one():
    from shotlab.metrics import estimate_view

    cfg = Config().metrics
    cfg.view = "back"
    for half_width, view in ((0.38, "back"), (0.08, "side")):  # si se ve de lado, se sigue avisando
        df, _ = synthetic_shots(fps=60, shoulder_half_width=half_width)
        sm, _ = smooth_keypoints(df, 60, Config().signals)
        assert estimate_view(sm, cfg)["view"] == view


def test_foreshortened_elbow_is_omitted_but_release_kept():
    from shotlab.phases import detect_shots
    from shotlab.metrics import shot_metrics

    cfg = Config()
    fps = 60
    df, truth = synthetic_shots(fps=fps)
    # Antebrazo apuntando a la cámara durante la carga del primer tiro: su proyección se acorta al 35 %
    tr = truth[0].release_t
    m = (df["t"] >= tr - 0.45) & (df["t"] <= tr - 0.15)
    for ax in ("x", "y"):
        e, w = df.loc[m, f"right_elbow_{ax}"], df.loc[m, f"right_wrist_{ax}"]
        df.loc[m, f"right_wrist_{ax}"] = e + 0.35 * (w - e)
    sm, _ = smooth_keypoints(df, fps, cfg.signals)
    sc = body_scale(sm, cfg.metrics)
    ang = compute_angles(sm, "right", sc, fps, cfg.signals)
    assert not ang.loc[m.to_numpy(), "elbow_ok"].any()
    shots = detect_shots(ang, fps, cfg.phases)
    assert len(shots) == 3
    met = shot_metrics(ang, shots[0], sc)
    assert met["elbow_at_load_deg"] is None and met["elbow_set_point_deg"] is None
    assert met["elbow_at_release_deg"] == pytest.approx(172, abs=3)
    assert any("escorzo" in w for w in shots[0].warnings)
    # Los demás tiros no se ven afectados
    met2 = shot_metrics(ang, shots[1], sc)
    assert met2["elbow_set_point_deg"] == pytest.approx(60, abs=4)
    assert not shots[1].warnings
