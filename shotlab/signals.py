"""Limpieza y suavizado de series temporales de keypoints.

1. Los puntos con confianza < `min_confidence` pasan a NaN.
2. Los huecos de hasta `max_gap_s` se interpolan linealmente; los largos se dejan
   en NaN (oclusión real: mejor sin dato que inventado).
3. Filtro Butterworth paso bajo de fase cero (sosfiltfilt) por tramo continuo.
   El corte se da en Hz y se limita a `max_cutoff_nyquist_frac` × Nyquist.
4. Derivadas con Savitzky-Golay (ventana en segundos).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import butter, savgol_filter, sosfiltfilt

from shotlab.config import SignalConfig
from shotlab.pose.base import KEYPOINTS

FAST_KEYPOINTS = {"left_elbow", "right_elbow", "left_wrist", "right_wrist"}


def segments(valid: np.ndarray) -> list[tuple[int, int]]:
    """Tramos contiguos [inicio, fin) donde `valid` es True."""
    v = np.asarray(valid, dtype=bool)
    if v.size == 0:
        return []
    d = np.diff(np.concatenate(([0], v.astype(np.int8), [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def interpolate_gaps(x: np.ndarray, max_gap: int) -> tuple[np.ndarray, int]:
    """Interpola linealmente huecos internos de NaN de longitud <= max_gap.

    No extrapola en los extremos. Devuelve (serie, nº de huecos rellenados).
    """
    x = np.asarray(x, dtype=float).copy()
    nan = np.isnan(x)
    if not nan.any() or nan.all() or max_gap <= 0:
        return x, 0
    filled = 0
    idx = np.arange(len(x))
    for s, e in segments(nan):
        if s == 0 or e == len(x) or (e - s) > max_gap:
            continue
        x[s:e] = np.interp(idx[s:e], [s - 1, e], [x[s - 1], x[e]])
        filled += 1
    return x, filled


def effective_cutoff(cutoff_hz: float, fs: float, max_nyquist_frac: float) -> float:
    return float(min(cutoff_hz, max_nyquist_frac * fs / 2.0))


def lowpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 4,
            max_nyquist_frac: float = 0.4) -> np.ndarray:
    """Butterworth de fase cero por tramos sin NaN. Tramos muy cortos se dejan sin filtrar."""
    x = np.asarray(x, dtype=float)
    out = x.copy()
    fc = effective_cutoff(cutoff_hz, fs, max_nyquist_frac)
    if fc <= 0:
        return out
    sos = butter(order, fc, btype="low", fs=fs, output="sos")
    padlen = 3 * (2 * len(sos) + 1)
    for s, e in segments(~np.isnan(x)):
        n = e - s
        if n <= padlen:
            continue
        out[s:e] = sosfiltfilt(sos, x[s:e], padlen=padlen)
    return out


def _savgol_window(fs: float, window_s: float, polyorder: int, n: int) -> int:
    w = int(round(window_s * fs))
    w = max(w, polyorder + 2)
    if w % 2 == 0:
        w += 1
    if w > n:
        w = n if n % 2 == 1 else n - 1
    return w


def derivative(x: np.ndarray, fs: float, window_s: float = 0.05, polyorder: int = 2) -> np.ndarray:
    """Derivada temporal (unidades/s) con Savitzky-Golay por tramos sin NaN."""
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    for s, e in segments(~np.isnan(x)):
        n = e - s
        if n < 2:
            continue
        w = _savgol_window(fs, window_s, polyorder, n)
        if w <= polyorder:
            out[s:e] = np.gradient(x[s:e], 1.0 / fs)
        else:
            out[s:e] = savgol_filter(x[s:e], w, polyorder, deriv=1, delta=1.0 / fs)
    return out


@dataclass
class SmoothingInfo:
    fs: float
    cutoff_slow_hz: float
    cutoff_fast_hz: float
    max_gap_frames: int
    valid_frac: dict[str, float] = field(default_factory=dict)
    gaps_filled: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "fs": self.fs,
            "cutoff_slow_hz": self.cutoff_slow_hz,
            "cutoff_fast_hz": self.cutoff_fast_hz,
            "max_gap_frames": self.max_gap_frames,
            "valid_frac": self.valid_frac,
            "gaps_filled": self.gaps_filled,
            "warnings": self.warnings,
        }


def smooth_keypoints(df: pd.DataFrame, fs: float, cfg: SignalConfig) -> tuple[pd.DataFrame, SmoothingInfo]:
    """Aplica descarte por confianza, interpolación de huecos y filtrado a todos los keypoints.

    Devuelve un DataFrame con las mismas columnas (x, y suavizados; c original) y
    una columna `<kp>_ok` que indica si el valor viene de un dato real o interpolado.
    """
    out = df.copy()
    max_gap = int(round(cfg.max_gap_s * fs))
    fc_slow = effective_cutoff(cfg.cutoff_slow_hz, fs, cfg.max_cutoff_nyquist_frac)
    fc_fast = effective_cutoff(cfg.cutoff_fast_hz, fs, cfg.max_cutoff_nyquist_frac)
    info = SmoothingInfo(fs=fs, cutoff_slow_hz=fc_slow, cutoff_fast_hz=fc_fast, max_gap_frames=max_gap)
    if fc_fast < cfg.cutoff_fast_hz - 1e-9:
        info.warnings.append(
            f"Con {fs:g} muestras/s el corte de codos y muñecas se limita a {fc_fast:.1f} Hz "
            f"(pedido {cfg.cutoff_fast_hz:g} Hz): el release se suaviza más de lo deseable."
        )
    for k in KEYPOINTS:
        c = df[f"{k}_c"].to_numpy(dtype=float)
        bad = ~(c >= cfg.min_confidence)
        fc = fc_fast if k in FAST_KEYPOINTS else fc_slow
        ok_any = np.zeros(len(df), dtype=bool)
        for axis in ("x", "y"):
            v = df[f"{k}_{axis}"].to_numpy(dtype=float).copy()
            v[bad] = np.nan
            v, filled = interpolate_gaps(v, max_gap)
            ok_any |= ~np.isnan(v)
            out[f"{k}_{axis}"] = lowpass(v, fs, fc, cfg.butter_order, cfg.max_cutoff_nyquist_frac)
            if axis == "x":
                info.gaps_filled[k] = filled
        out[f"{k}_ok"] = ok_any
        info.valid_frac[k] = float(np.mean(~bad)) if len(bad) else 0.0
    return out, info
