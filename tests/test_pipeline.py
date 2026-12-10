import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

import shotlab.pose.mediapipe_backend as mpb
from shotlab.config import Config
from shotlab.pipeline import run_analysis
from shotlab.pose.base import KEYPOINTS, PersonPose
from shotlab.synthetic import synthetic_shots

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="requiere FFmpeg")


class SyntheticBackend:
    """Motor de pose falso: devuelve el esqueleto sintético correspondiente al timestamp."""

    name = "synthetic"

    def __init__(self, df: pd.DataFrame, fps: float):
        self.df, self.fps = df, fps

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def process(self, frame, ts_ms):
        i = int(round(ts_ms / 1000 * self.fps))
        if i >= len(self.df):
            return []
        r = self.df.iloc[i]
        xy = np.array([[r[f"{k}_x"], r[f"{k}_y"]] for k in KEYPOINTS])
        conf = np.array([r[f"{k}_c"] for k in KEYPOINTS])
        return [PersonPose(xy=xy, conf=conf)]


class FakeBallDetector:
    """Balón sintético: parábola a 52° que sale de la muñeca de tiro en cada release."""

    def __init__(self, df, fps, releases, angles=(52.0, 62.0), side="left", facing=-1, speed_px=700.0,
                 g_px=980.0):
        self.df, self.fps, self.releases = df, fps, list(releases)
        self.side, self.facing, self.calls = side, facing, 0
        self.v = {tr: (facing * speed_px * np.cos(np.radians(a)), -speed_px * np.sin(np.radians(a)))
                  for tr, a in zip(self.releases, angles)}
        self.g = g_px

    def origin(self, tr):
        i = int(round(tr * self.fps))
        return self.df[f"{self.side}_wrist_x"].iat[i], self.df[f"{self.side}_wrist_y"].iat[i]

    def pos(self, tr, t):
        x0, y0 = self.origin(tr)
        vx, vy = self.v[tr]
        dt = t - tr
        return x0 + vx * dt, y0 + vy * dt + 0.5 * self.g * dt**2

    R = 12.0

    def detect(self, frame, frame_index=None):
        self.calls += 1
        t = frame_index / self.fps
        for tr in self.releases:
            if tr - 0.1 <= t <= tr + 1.8:
                if t < tr:  # en la mano: 1.3 radios por encima de la muñeca
                    i = int(round(t * self.fps))
                    x, y = self.df[f"{self.side}_wrist_x"].iat[i], self.df[f"{self.side}_wrist_y"].iat[i]
                    return [(x, y - 1.3 * self.R, self.R, 0.6)]
                x, y = self.pos(tr, t)
                return [(x, y - 1.3 * self.R, self.R, 0.6)]
        return []

    def hoop_for(self, tr, dy=150.0):
        """Aro en el punto de la bajada en que el balón está `dy` px por debajo de su punto más alto."""
        t_apex = tr - self.v[tr][1] / self.g
        xa, ya = self.pos(tr, t_apex)
        t_h = t_apex + np.sqrt(2 * dy / self.g)
        xh, yh = self.pos(tr, t_h)
        return (float(xh), float(yh - 1.3 * self.R), 50.0)


def test_end_to_end_with_refinement(tmp_path, monkeypatch):
    fps = 240
    df, truth = synthetic_shots(fps=fps, release_times=(1.2, 3.2), duration=4.5, noise_px=1.0, hand="left",
                                facing=-1)
    monkeypatch.setattr(mpb, "create_backend", lambda cfg: SyntheticBackend(df, fps))
    import shotlab.ball as ballmod

    fake = FakeBallDetector(df, fps, [tr.release_t for tr in truth])
    monkeypatch.setattr(ballmod, "create_ball_detector", lambda cfg, models_dir="models": fake)
    video = tmp_path / "IMG_0001.MOV"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size=1280x720:rate={fps}:duration=4.5", "-f", "lavfi", "-i",
                    "sine=duration=4.5", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(video)], check=True)
    cfg = Config()
    cfg.metrics.height_cm = 150
    cfg.storage.db_path = str(tmp_path / "shotlab.db")
    cfg.clips.enabled = False  # los clips tienen su propio test (el motor falso indexa desde t=0)
    cfg.coach.drills_path = str(Path(__file__).resolve().parent.parent / "drills.example.json")
    cfg.ball.hoop = fake.hoop_for(truth[0].release_t)
    sdir = run_analysis(video, "Ána Pérez", tmp_path / "out", cfg, write_csv=True)

    assert sdir.name.startswith("ana-perez_")
    for f in ("normalized.mp4", "audio.wav", "video_meta.json", "keypoints_raw.parquet",
              "keypoints_smooth.parquet", "angles.parquet", "angles.csv", "release_windows.parquet",
              "session.json", "analysis.json", "report.json", "overlay.mp4",
              "plots/1_angulos_alineados.png", "plots/2_consistencia.png"):
        assert (sdir / f).exists(), f
    a = json.loads((sdir / "analysis.json").read_text())
    assert a["hand"]["side"] == "left"
    assert a["pose"]["step"] == 4 and a["pose"]["pose_fps"] == 60
    assert len(a["shots"]) == 2
    for s, tr in zip(a["shots"], truth):
        assert s["release_refined"]
        # El release sale de la separación balón-muñeca; el del cuerpo (afinado a 240 fps) queda de referencia
        assert s["release"]["method"] == "separacion_balon"
        assert s["ball"]["release_body"]["method"].endswith("@240fps")
        assert abs(s["ball"]["release_body"]["t"] - tr.release_t) <= 0.015
        assert abs(s["release"]["t"] - tr.release_t) <= 0.02  # +~12 ms: 0.7 radios de recorrido
        assert s["metrics"]["release_height_cm"] is not None
        assert s["phases"]["subida"]["duration"] > 0
    # Fase 2: ángulo de salida, acierto con el aro marcado y caché de detecciones
    s1, s2 = a["shots"]
    assert s1["launch_angle_deg"] == pytest.approx(52, abs=2)
    assert s1["metrics"]["launch_angle_deg"] == pytest.approx(52, abs=2)
    assert s1["made"] is True and s1["made_source"] == "auto"
    assert s2["launch_angle_deg"] == pytest.approx(62, abs=2)
    assert s2["made"] is False  # el aro está donde cae el tiro 1; el 2 (más bombeado) cae más corto
    assert (sdir / "ball_detections.parquet").exists()
    assert json.loads((sdir / "session.json").read_text())["hoop"] is not None
    calls = fake.calls

    # Fase 5: el feedback se genera solo al final del análisis
    rep = json.loads((sdir / "report.json").read_text())
    assert rep["focus"]["status"] in ("sin_fallos", "con_prioridades", "insuficiente")
    assert "coach_wrist_rise_lag_s" in rep["shots"][0]["metrics"]
    assert rep["observations"][0].get("kind") == "focus" or rep["focus"]["status"] == "insuficiente"

    raw = pd.read_parquet(sdir / "keypoints_raw.parquet")
    assert (raw["frame"] % 4 == 0).all()
    assert json.loads((sdir / "session.json").read_text())["player_height_cm"] == 150
    from shotlab.storage import history

    h = history(tmp_path / "shotlab.db", "Ána Pérez", ["elbow_at_release_deg"])
    assert len(h) == 1 and h[0]["n"] == 2

    # reanalyze: otros umbrales sin recalcular la pose de todo el vídeo
    from shotlab.pipeline import reanalyze_session

    reanalyze_session(sdir, ["phases.min_wrist_speed=1000", "render.enabled=false",
                             f"storage.db_path={tmp_path / 'shotlab.db'}"])
    a2 = json.loads((sdir / "analysis.json").read_text())
    assert a2["shots"] == [] and a2["config"]["phases"]["min_wrist_speed"] == 1000
    assert a2["session"]["player_height_cm"] == 150  # se conservan los datos de la sesión
    assert any("fps" in w or "release" in w for w in a2["base_warnings"]) or a2["base_warnings"] == []
    reanalyze_session(sdir, [f"storage.db_path={tmp_path / 'shotlab.db'}", "render.enabled=false",
                             "ball.made_manual=-1,1"])
    a3 = json.loads((sdir / "analysis.json").read_text())
    assert len(a3["shots"]) == 2 and a3["shots"][0]["release_refined"]
    assert fake.calls == calls  # reanalyze reutiliza la caché del balón
    assert a3["shots"][0]["made"] is True and a3["shots"][0]["made_source"] == "auto"  # '-1' no toca el auto
    assert a3["shots"][1]["made"] is True and a3["shots"][1]["made_source"] == "manual"
    r3 = json.loads((sdir / "report.json").read_text())
    assert any("Aciertos: 2 de 2" in o["text"] for o in r3["observations"])
