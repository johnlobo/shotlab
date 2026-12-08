import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from shotlab.config import PoseConfig
from shotlab.pose import run_pose
from shotlab.pose.base import KEYPOINTS, KP_INDEX, PersonPose
from shotlab.pose.tracking import Tracker


def person_at(cx: float, cy: float, scale: float = 100.0) -> PersonPose:
    """Persona esquemática: torso de `scale` px centrado en (cx, cy)."""
    xy = np.zeros((len(KEYPOINTS), 2))
    for k in KEYPOINTS:
        dy = 0.0
        if "shoulder" in k or "elbow" in k or "wrist" in k or k == "nose":
            dy = -0.5
        elif "hip" in k:
            dy = 0.5
        else:
            dy = 1.5
        dx = -0.1 if k.startswith("left") else 0.1
        xy[KP_INDEX[k]] = (cx + dx * scale, cy + dy * scale)
    return PersonPose(xy=xy, conf=np.ones(len(KEYPOINTS)))


def test_tracker_follows_continuity_not_size():
    tr = Tracker(frame_width=1000, initial_target="largest", max_jump=1.5, reacquire_s=1.0)
    shooter = person_at(300, 400, 100)
    other = person_at(800, 400, 60)
    assert tr.select([other, shooter], 0.0) is shooter
    # Ahora el otro se acerca a la cámara (más grande) pero el tirador sigue en su sitio
    for i in range(1, 10):
        sh = person_at(300 + 5 * i, 400, 100)
        big = person_at(800, 400, 200)
        assert tr.select([big, sh], i / 60) is sh


def test_tracker_rejects_jump_then_reacquires():
    tr = Tracker(frame_width=1000, max_jump=1.0, reacquire_s=0.5)
    a = person_at(200, 400)
    tr.select([a], 0.0)
    far = person_at(800, 400)
    assert tr.select([far], 0.1) is None  # salto imposible en 0.1 s
    assert tr.select([far], 0.7) is far  # tras 0.5 s perdido, se vuelve a elegir


def test_tracker_initial_targets():
    a, b = person_at(200, 400, 80), person_at(600, 400, 120)
    assert Tracker(1000, "left").select([a, b], 0) is a
    assert Tracker(1000, "right").select([a, b], 0) is b
    assert Tracker(1000, "center").select([a, b], 0) is b
    assert Tracker(1000, "largest").select([a, b], 0) is b


class FakeBackend:
    name = "fake"

    def __init__(self):
        self.ts = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def process(self, frame, ts):
        self.ts.append(ts)
        return [person_at(100 + len(self.ts), 100, 40)]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="requiere FFmpeg")
def test_run_pose_subsampled(tmp_path):
    v = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=320x240:rate=120:duration=1", "-pix_fmt", "yuv420p", str(v)], check=True)
    be = FakeBackend()
    df = run_pose(v, range(0, 120, 2), fps=120, frame_width=320, cfg=PoseConfig(), backend=be, progress=False)
    assert len(df) == 60
    assert df["frame"].tolist() == list(range(0, 120, 2))
    assert np.allclose(df["t"], df["frame"] / 120)
    assert df["found"].all()
    assert all(b > a for a, b in zip(be.ts, be.ts[1:]))  # timestamps estrictamente crecientes
    assert "right_wrist_x" in df and "left_ankle_c" in df


MODEL = Path("models/pose_landmarker_heavy.task")


@pytest.mark.skipif(not MODEL.exists(), reason="modelo MediaPipe no descargado")
def test_mediapipe_backend_runs_on_empty_frame():
    from shotlab.pose.mediapipe_backend import MediaPipeBackend

    with MediaPipeBackend(PoseConfig()) as be:
        out = be.process(np.zeros((240, 320, 3), np.uint8), 0)
    assert out == []
