import numpy as np
import pytest

from shotlab.config import Config
from shotlab.metrics import body_scale, compute_angles, detect_shooting_hand, shot_metrics
from shotlab.phases import detect_shots, refine_release
from shotlab.signals import smooth_keypoints
from shotlab.synthetic import occlude, synthetic_shots


def analyze(df, fps, cfg=None, hand=None):
    cfg = cfg or Config()
    sm, _ = smooth_keypoints(df, fps, cfg.signals)
    side = hand or detect_shooting_hand(sm).side
    sc = body_scale(sm, cfg.metrics)
    ang = compute_angles(sm, side, sc, fps, cfg.signals)
    return detect_shots(ang, fps, cfg.phases), ang, sc


def release_tol(fps):
    # 1,5 frames o 15 ms, lo que sea mayor
    return max(1.5 / fps, 0.015)


@pytest.mark.parametrize("fps", [30, 60, 120, 240])
def test_three_shots_release_and_phases(fps):
    df, truth = synthetic_shots(fps=fps, noise_px=1.5)
    shots, ang, sc = analyze(df, fps)
    assert len(shots) == 3
    for s, tr in zip(shots, truth):
        assert abs(s.release.t - tr.release_t) <= release_tol(fps)
        assert abs(s.load_end.t - tr.load_end_t) <= max(2 / fps, 0.04)
        assert s.start.t < s.load_end.t < s.release.t < s.end.t
        assert s.release.method == "fin_extension_codo"
        m = shot_metrics(ang, s, sc)
        assert m["knee_min_deg"] == pytest.approx(tr.knee_min_deg, abs=4 if fps < 60 else 2)
        assert m["elbow_at_release_deg"] == pytest.approx(tr.elbow_release_deg, abs=4)
        assert m["elbow_set_point_deg"] == pytest.approx(tr.elbow_set_deg, abs=4)
        assert 0.25 < m["rise_duration_s"] < 0.4


@pytest.mark.parametrize("hand,facing", [("left", -1), ("left", 1), ("right", -1)])
def test_left_handed_and_mirrored(hand, facing):
    df, truth = synthetic_shots(fps=60, hand=hand, facing=facing, noise_px=1.0)
    shots, _, _ = analyze(df, 60)
    assert len(shots) == 3
    for s, tr in zip(shots, truth):
        assert abs(s.release.t - tr.release_t) <= release_tol(60)


def test_short_occlusion_is_interpolated():
    fps = 60
    df, truth = synthetic_shots(fps=fps, noise_px=1.0)
    tr = truth[1].release_t
    df = occlude(df, ["right_wrist", "right_elbow"], tr - 0.12, tr - 0.06)  # 60 ms durante la subida
    shots, _, _ = analyze(df, fps)
    assert len(shots) == 3
    assert abs(shots[1].release.t - tr) <= release_tol(fps)
    assert not shots[1].warnings


def test_long_knee_occlusion_falls_back_to_wrist():
    fps = 60
    df, truth = synthetic_shots(fps=fps)
    tr = truth[0].release_t
    df = occlude(df, ["left_knee", "right_knee"], tr - 1.2, tr + 0.5)
    shots, _, _ = analyze(df, fps)
    assert len(shots) == 3
    s = shots[0]
    assert s.load_end.method == "muneca_mas_baja"
    assert s.confidence < shots[1].confidence
    assert any("rodilla" in w for w in s.warnings)
    assert abs(s.release.t - tr) <= release_tol(fps)


def test_elbow_occluded_at_release_is_flagged():
    fps = 60
    df, truth = synthetic_shots(fps=fps)
    tr = truth[2].release_t
    df = occlude(df, ["right_elbow"], tr - 0.3, tr + 0.3)
    shots, _, _ = analyze(df, fps)
    assert len(shots) == 3
    s = shots[2]
    assert s.release.method != "fin_extension_codo"
    assert s.warnings
    assert s.release.method == "fin_subida_muneca"
    assert abs(s.release.t - tr) <= 0.06  # estimación gruesa por la muñeca


def test_no_shots_when_idle():
    fps = 60
    df, _ = synthetic_shots(fps=fps, release_times=(), duration=4.0, noise_px=1.5)
    shots, _, _ = analyze(df, fps)
    assert shots == []


def test_refine_release_at_full_fps():
    cfg = Config()
    fps_full = 240
    df, truth = synthetic_shots(fps=fps_full, noise_px=1.0, release_times=(1.5,))
    # Pasada gruesa a 60 fps (1 de cada 4 frames)
    coarse = df.iloc[::4].reset_index(drop=True)
    shots, _, sc = analyze(coarse, 60, cfg)
    assert len(shots) == 1
    # Ventana a fps completo alrededor del release grueso
    tr0 = shots[0].release.t
    win = df[(df["t"] >= tr0 - 0.45) & (df["t"] <= tr0 + 0.35)].reset_index(drop=True)
    sm, _ = smooth_keypoints(win, fps_full, cfg.signals)
    ang = compute_angles(sm, "right", sc, fps_full, cfg.signals)
    ev, method = refine_release(ang, tr0, fps_full, cfg.phases)
    assert method == "fin_extension_codo"
    assert abs(ev.t - truth[0].release_t) <= release_tol(fps_full)
    assert ev.frame == int(np.argmin(np.abs(df["t"] - ev.t)))


def test_guided_shots_fill_what_the_camera_missed():
    import pandas as pd

    from shotlab.phases import add_guided_shots

    t = np.arange(0, 20, 1 / 30)
    ang = pd.DataFrame({"t": t, "frame": np.arange(t.size), "elbow": 90.0, "wrist_h": np.nan, "knee": 150.0})
    e = lambda r: {"start": r - 1, "load_end": r - 0.4, "release": r, "end": r + 0.8}  # noqa: E731
    shots = add_guided_shots([], ang, [e(12.0), e(5.0), e(25.0)], Config().phases, "trasera")  # 25 s: fuera
    assert [(s.index, round(s.release.t, 3), s.guided) for s in shots] == [(1, 5.0, True), (2, 12.0, True)]
    assert all(s.confidence < Config().reference.min_shot_confidence for s in shots)  # nunca cuentan en las medias
    assert len(add_guided_shots(shots, ang, [e(5.2)], Config().phases, "trasera")) == 2  # ya estaba
