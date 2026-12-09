import json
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


def test_end_to_end_with_refinement(tmp_path, monkeypatch):
    fps = 240
    df, truth = synthetic_shots(fps=fps, release_times=(1.2, 3.2), duration=4.5, noise_px=1.0, hand="left",
                                facing=-1)
    monkeypatch.setattr(mpb, "create_backend", lambda cfg: SyntheticBackend(df, fps))
    video = tmp_path / "IMG_0001.MOV"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size=1280x720:rate={fps}:duration=4.5", "-f", "lavfi", "-i",
                    "sine=duration=4.5", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(video)], check=True)
    cfg = Config()
    cfg.metrics.height_cm = 150
    cfg.storage.db_path = str(tmp_path / "shotlab.db")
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
        assert s["release"]["method"].endswith("@240fps")
        assert abs(s["release"]["t"] - tr.release_t) <= 0.015
        assert s["metrics"]["release_height_cm"] is not None
        assert s["phases"]["subida"]["duration"] > 0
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
    reanalyze_session(sdir, [f"storage.db_path={tmp_path / 'shotlab.db'}"])
    a3 = json.loads((sdir / "analysis.json").read_text())
    assert len(a3["shots"]) == 2 and a3["shots"][0]["release_refined"]
