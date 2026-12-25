import numpy as np
import pandas as pd
import pytest

from shotlab.ball import extend_with_parabola, fit_trajectory, judge_made, track_ball
from shotlab.config import BallConfig

FPS = 60
REL = 1.0
PX_PER_M = 100.0


def ballistic(angle=52.0, speed=7.0, facing=1, x0=500.0, y0=500.0):
    vx = facing * speed * np.cos(np.radians(angle)) * PX_PER_M
    vy = -speed * np.sin(np.radians(angle)) * PX_PER_M
    ay = 9.81 * PX_PER_M

    def pos(t):
        tt = t - REL
        return x0 + vx * tt, y0 + vy * tt + 0.5 * ay * tt**2

    return pos


def make_dets(pos, t_end=2.6, noise=1.5, drop=0.15, seed=0, decoy=True, top_cut=True):
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(int(0.7 * FPS), int(t_end * FPS)):
        t = f / FPS
        if t < REL:  # balón en la mano, subiendo con el brazo
            x, y = pos(REL)
            y += (REL - t) * 300
        else:
            x, y = pos(t)
        seen = rng.random() > drop and not (top_cut and y < 0)
        if seen:
            rows.append((f, t, x + rng.normal(0, noise), y + rng.normal(0, noise), 12.0, 0.6))
        if decoy:
            rows.append((f, t, 50.0, 900.0, 12.0, 0.7))  # otro balón quieto en el suelo
        if not seen and not decoy:
            rows.append((f, t, np.nan, np.nan, np.nan, 0.0))
    return pd.DataFrame(rows, columns=["frame", "t", "x", "y", "r", "conf"])


@pytest.mark.parametrize("angle,facing", [(52, 1), (45, -1), (58, 1)])
def test_track_and_fit_recovers_launch(angle, facing):
    cfg = BallConfig()
    pos = ballistic(angle=angle, facing=facing)
    dets = make_dets(pos)
    track = track_ball(dets, REL, wrist_xy=pos(REL), torso_px=100, cfg=cfg)
    assert track and all(abs(p.x - 50) > 1 for p in track)  # nunca el señuelo
    traj = fit_trajectory(track, REL, cfg)
    assert traj is not None and traj.quality == "ok"
    assert traj.launch_angle_deg == pytest.approx(angle, abs=1.5)
    assert traj.px_per_m_gravity == pytest.approx(PX_PER_M, rel=0.08)
    assert traj.speed_ms == pytest.approx(7.0, rel=0.06)


def test_extend_with_parabola_bridges_out_of_frame_gap():
    cfg = BallConfig()
    pos = ballistic(angle=60, speed=8.5, y0=420)  # sale por arriba del encuadre y vuelve
    dets = make_dets(pos, t_end=2.6)
    track = track_ball(dets, REL, pos(REL), 100, cfg)
    traj = fit_trajectory(track, REL, cfg)
    full = extend_with_parabola(track, dets, traj, 100, cfg)
    assert max(p.t for p in full) > 2.0  # recupera el balón al volver a entrar
    assert all(abs(p.x - 50) > 1 for p in full)


def _hoop_on_descent(pos, dx=0.0, d=45.0, hy=300.0):
    ts = np.arange(REL, 3.0, 1e-3)
    xs, ys = pos(ts)
    apex = int(np.argmin(ys))
    i = apex + int(np.argmax(ys[apex:] >= hy))
    return (float(xs[i]) + dx, hy, d)


def test_judge_made_in_out_short_and_bounce():
    cfg = BallConfig()
    pos = ballistic(angle=55, speed=8.0)
    dets = make_dets(pos, t_end=3.0, drop=0.0, decoy=False, top_cut=False)
    track = track_ball(dets, REL, pos(REL), 100, cfg)
    traj = fit_trajectory(track, REL, cfg)
    full = extend_with_parabola(track, dets, traj, 100, cfg)

    assert judge_made(full, _hoop_on_descent(pos), REL, cfg).made is True
    out = judge_made(full, _hoop_on_descent(pos, dx=60), REL, cfg)
    assert out.made is False and "fuera" in out.reason
    short = judge_made(full, (600.0, -200.0, 45.0), REL, cfg)  # aro por encima del punto más alto
    assert short.made is False and "corto" in short.reason

    # Rebote: tras cruzar el aro, el balón vuelve a subir
    hoop = _hoop_on_descent(pos)
    tc = judge_made(full, hoop, REL, cfg).cross_t
    bounced = [p for p in full if p.t <= tc + 0.05]
    from shotlab.ball import BallDet

    last = bounced[-1]
    for k in range(1, 15):
        bounced.append(BallDet(last.frame + k, last.t + k / FPS, last.x - 3 * k, hoop[1] - 8 * k, 12, 0.6))
    b = judge_made(bounced, hoop, REL, cfg)
    assert b.made is False and "rebota" in b.reason


def test_no_track_without_ball_near_wrist():
    cfg = BallConfig()
    pos = ballistic()
    dets = make_dets(pos)
    assert track_ball(dets, REL, wrist_xy=(2000.0, 2000.0), torso_px=100, cfg=cfg) == []


def test_hoop_track_filters_outliers_and_judges_with_moving_camera():
    from shotlab.ball import BallDet, hoop_track, judge_made_tracked

    cfg = BallConfig()
    # La cámara se desplaza 120 px a la derecha durante 2 s: el aro "se mueve" en la imagen
    rows = []
    for k in range(21):
        t = 1.0 + k * 0.1
        cx = 300 + 60 * (t - 1.0)
        rows.append((k, t, cx, 220.0, 70.0, 100.0, 0.2))
    rows.append((5, 1.5, 40.0, 20.0, 20.0, 15.0, 0.5))  # falso positivo pequeño y lejos
    rows.append((9, 1.9, 600.0, 600.0, 70.0, 100.0, 0.3))  # salto imposible
    dets = pd.DataFrame(rows, columns=["frame", "t", "x", "y", "w", "h", "conf"])
    ht = hoop_track(dets, cfg)
    assert ht is not None and ht.n_frames == 21
    x, y, d = ht.at(2.0)
    assert x == pytest.approx(360, abs=1) and y == pytest.approx(220 - 50 + 12, abs=1) and d == pytest.approx(63)

    # Balón que cae por el centro del aro siguiendo a la cámara -> dentro
    pts = []
    for k in range(40):
        t = 1.0 + k * 0.05
        hx, hy, _ = ht.at(t)
        pts.append(BallDet(k, t, hx + 2.0, hy - 150 + 160 * (t - 1.0) ** 2 * 2, 10, 0.6))
    assert judge_made_tracked(pts, ht, 1.0, cfg).made is True
    # El mismo tiro, desplazado 80 px a un lado -> fuera
    off = [BallDet(p.frame, p.t, p.x + 80, p.y, p.r, p.conf) for p in pts]
    assert judge_made_tracked(off, ht, 1.0, cfg).made is False


def test_hoop_track_needs_enough_frames():
    from shotlab.ball import hoop_track

    dets = pd.DataFrame([(0, 1.0, 300, 200, 70, 100, 0.3), (1, 1.1, np.nan, np.nan, np.nan, np.nan, 0.0)],
                        columns=["frame", "t", "x", "y", "w", "h", "conf"])
    assert hoop_track(dets, BallConfig()) is None


def test_hoop_events_ignore_spurious_ball_in_same_frame():
    from shotlab.ball import HoopTrack, hoop_events

    cfg = BallConfig()
    ht = HoopTrack(t=np.array([0.0, 2.0]), x=np.array([200.0, 210.0]), y=np.array([230.0, 230.0]),
                   d=np.array([66.0, 66.0]), n_frames=20, first_t=0.0)
    rows = []
    for k in range(30):  # balón que cae por el centro del aro entre 0,5 y 1,4 s
        t = 0.5 + k / 30
        hx, hy, _ = ht.at(t)
        rows.append((k, t, hx + 3, hy - 120 + 240 * (t - 0.5), 36, 36, 0.7))
    rows.append((10, 0.5 + 10 / 30, 430.0, 650.0, 30, 30, 0.9))  # "balón" falso en el suelo, más confianza
    ball = pd.DataFrame(rows, columns=["frame", "t", "x", "y", "w", "h", "conf"])
    ev = hoop_events(ball, ht, cfg)
    assert len(ev) == 1 and ev[0].made is True
    # Mismo balón pasando a 2 diámetros del aro: llega al aro sin entrar
    off = ball.assign(x=ball["x"] + 70)
    off = off[off["conf"] < 0.9]
    ev = hoop_events(off, ht, cfg)
    assert len(ev) == 1 and ev[0].made is False


def test_hoop_detections_on_the_shooters_hands_are_dropped():
    from shotlab.ball import drop_hoops_on_player

    dets = pd.DataFrame([(0, 1.0, 1, 300.0, 100.0, 80.0, 90.0, 0.3),   # "aro" sobre las manos: falso
                         (0, 1.0, 1, 700.0, 200.0, 70.0, 100.0, 0.2),  # aro real, lejos del tirador
                         (0, 1.0, 0, 305.0, 95.0, 30.0, 30.0, 0.8)],   # balón en las manos: se conserva
                        columns=["frame", "t", "cls", "x", "y", "w", "h", "conf"])
    t = np.array([0.0, 2.0])
    wrists = [(t, np.array([310.0, 310.0]), np.array([110.0, 110.0])),
              (t, np.array([np.nan, np.nan]), np.array([np.nan, np.nan]))]
    out = drop_hoops_on_player(dets, wrists)
    assert list(out["x"]) == [700.0, 305.0]


def test_hoop_marks_use_the_nearest_shot():
    from shotlab.ball import hoop_at

    marks = (5.0, 100.0, 200.0, 40.0, 20.0, 300.0, 210.0, 42.0)  # la cámara se movió entre los dos tiros
    assert hoop_at(marks, 6.0) == (100.0, 200.0, 40.0)
    assert hoop_at(marks, 19.0) == (300.0, 210.0, 42.0)
    assert hoop_at((), 1.0) is None and hoop_at((1.0, 2.0), 1.0) is None


def test_made_marks_go_to_the_shot_at_that_time():
    from types import SimpleNamespace as N

    from shotlab.config import Config
    from shotlab.pipeline import apply_manual_made

    shots = [N(release=N(t=t), made=None, made_source=None) for t in (5.0, 14.0, 22.0)]
    cfg = Config()
    cfg.ball.made_marks = (14.2, 1.0, 22.0, 0.0, 40.0, 1.0)  # la última no es de ningún tiro
    apply_manual_made(shots, cfg)
    assert [s.made for s in shots] == [None, True, False]
    assert shots[1].made_source == "manual"
