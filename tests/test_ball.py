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
