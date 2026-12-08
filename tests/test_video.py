import shutil
import subprocess

import pytest

from shotlab.config import VideoConfig
from shotlab.video import (
    choose_target_fps,
    extract_audio,
    iter_frames,
    normalize,
    probe,
    subsample_step,
)

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="requiere FFmpeg")


def _make_video(path, fps=120, size="320x240", seconds=1, rotation=None, audio=True):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    tmp = path.with_suffix(".tmp.mp4")
    cmd.append(str(tmp if rotation is not None else path))
    subprocess.run(cmd, check=True)
    if rotation is not None:
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-display_rotation", str(rotation), "-i", str(tmp),
                        "-c", "copy", str(path)], check=True)


def test_rotated_high_fps_is_normalized(tmp_path):
    src = tmp_path / "rot.mp4"
    _make_video(src, fps=120, size="320x240", rotation=90)
    info = probe(src)
    assert info.rotation in (90, 270)
    assert info.display_size == (240, 320)

    dst = tmp_path / "norm.mp4"
    meta = normalize(src, dst, VideoConfig())
    out = probe(dst)
    assert meta["normalized"]["fps"] == 120
    assert (out.width, out.height) == (240, 320)  # vertical, con los píxeles ya girados
    assert out.rotation == 0
    assert abs(out.avg_frame_rate - 120) < 0.5
    assert meta["warnings"] == []


def test_low_fps_warns_and_audio_extracted(tmp_path):
    src = tmp_path / "low.mp4"
    _make_video(src, fps=30, size="640x360", seconds=1)
    dst = tmp_path / "norm.mp4"
    meta = normalize(src, dst, VideoConfig(max_long_side=320))
    assert meta["normalized"]["width"] == 320 and meta["normalized"]["height"] == 180
    assert any("release" in w for w in meta["warnings"])
    wav = tmp_path / "a.wav"
    assert extract_audio(dst, wav)
    assert wav.stat().st_size > 1000


def test_iter_frames_selected_indices(tmp_path):
    src = tmp_path / "v.mp4"
    _make_video(src, fps=60, seconds=1, audio=False)
    got = [i for i, _ in iter_frames(src, [0, 5, 6, 59, 200])]
    assert got == [0, 5, 6, 59]


def test_fps_snapping():
    cfg = VideoConfig()

    class I:  # objeto mínimo con la interfaz necesaria
        avg_frame_rate = 239.76
        r_frame_rate = 240.0
        nb_frames = None
        duration = 1

    assert choose_target_fps(I, cfg) == 240
    I.avg_frame_rate = 29.97
    assert choose_target_fps(I, cfg) == 30
    I.avg_frame_rate = 37.0
    assert choose_target_fps(I, cfg) == 37


def test_subsample_step():
    assert subsample_step(240, 60) == 4
    assert subsample_step(120, 60) == 2
    assert subsample_step(60, 60) == 1
    assert subsample_step(30, 60) == 1
    assert subsample_step(100, 60) == 1
