import numpy as np
import pandas as pd

from shotlab.config import SignalConfig
from shotlab.pose import keypoint_columns
from shotlab.signals import (
    derivative,
    effective_cutoff,
    interpolate_gaps,
    lowpass,
    segments,
    smooth_keypoints,
)


def test_segments():
    assert segments(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert segments(np.array([], bool)) == []


def test_interpolate_only_short_internal_gaps():
    x = np.array([np.nan, 1, 2, np.nan, 4, np.nan, np.nan, np.nan, 8, np.nan])
    y, n = interpolate_gaps(x, max_gap=2)
    assert n == 1
    assert y[3] == 3
    assert np.isnan(y[0]) and np.isnan(y[-1])  # sin extrapolar
    assert np.isnan(y[5:8]).all()  # hueco largo: se queda sin dato


def test_cutoff_capped_at_40pct_nyquist():
    assert effective_cutoff(12, fs=60, max_nyquist_frac=0.4) == 12
    assert effective_cutoff(12, fs=30, max_nyquist_frac=0.4) == 6
    assert effective_cutoff(12, fs=240, max_nyquist_frac=0.4) == 12


def test_lowpass_removes_noise_without_shifting_peak():
    fs = 240
    t = np.arange(0, 2, 1 / fs)
    clean = np.exp(-((t - 1.0) ** 2) / (2 * 0.08**2))  # pulso suave con pico en t=1 s
    rng = np.random.default_rng(0)
    noisy = clean + rng.normal(0, 0.05, t.size)
    f = lowpass(noisy, fs, 12)
    assert abs(t[np.argmax(f)] - 1.0) <= 2 / fs  # fase cero: el pico no se desplaza
    assert np.std(f - clean) < 0.4 * np.std(noisy - clean)


def test_lowpass_handles_nan_segments():
    fs = 60
    x = np.sin(np.linspace(0, 6, 200))
    x[100:110] = np.nan
    y = lowpass(x, fs, 6)
    assert np.isnan(y[100:110]).all()
    assert not np.isnan(y[:100]).any()


def test_derivative_of_known_function():
    for fs in (30, 60, 240):
        t = np.arange(0, 1, 1 / fs)
        x = 3 * t**2
        d = derivative(x, fs, window_s=0.05)
        inner = slice(5, -5)
        assert np.allclose(d[inner], 6 * t[inner], atol=0.05)


def test_smooth_keypoints_masks_low_confidence():
    n = 120
    data = {"frame": np.arange(n), "t": np.arange(n) / 60, "found": True, "n_people": 1}
    for col in keypoint_columns():
        data[col] = np.ones(n) * (0.9 if col.endswith("_c") else 100.0)
    df = pd.DataFrame(data)
    df.loc[50:52, "right_wrist_c"] = 0.1  # hueco corto (3 frames = 50 ms): se interpola
    df.loc[70:100, "right_knee_c"] = 0.1  # hueco largo: se queda sin dato
    out, info = smooth_keypoints(df, 60, SignalConfig())
    assert out.loc[50:52, "right_wrist_x"].notna().all()
    assert out.loc[70:100, "right_knee_x"].isna().all()
    assert not out.loc[70:100, "right_knee_ok"].any()
    assert info.gaps_filled["right_wrist"] == 1
    assert info.cutoff_fast_hz == 12
