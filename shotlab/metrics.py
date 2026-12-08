"""Ángulos articulares, mano de tiro, escalas corporales y métricas por tiro.

Convenciones (coordenadas de imagen: x a la derecha, y hacia abajo):
- Ángulo articular: ángulo interno en la articulación, 180° = extendida.
- Inclinación del tronco: ángulo del vector cadera→hombro respecto a la
  vertical; positivo = inclinado hacia donde mira el jugador.
- Alturas y distancias en "torsos" (longitud mediana hombros-caderas del clip)
  y, además, relativas a la estatura estimada del jugador. Ambas son
  comparables aunque el jugador crezca o cambie la distancia a la cámara.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from shotlab.config import MetricsConfig, SignalConfig
from shotlab.signals import derivative

SIDES = ("left", "right")


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Ángulo ABC (en B) en grados, vectorizado sobre arrays (N, 2). NaN si falta un punto."""
    a, b, c = (np.atleast_2d(np.asarray(p, dtype=float)) for p in (a, b, c))
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(v1 * v2, axis=1) / (n1 * n2)
    cos = np.clip(cos, -1.0, 1.0)
    out = np.degrees(np.arccos(cos))
    out[(n1 < 1e-9) | (n2 < 1e-9)] = np.nan
    return out


def inclination_deg(lower: np.ndarray, upper: np.ndarray, facing: int = 1) -> np.ndarray:
    """Inclinación del segmento lower→upper respecto a la vertical (grados).

    0 = vertical; positivo = inclinado hacia `facing` (+1 derecha de la imagen, -1 izquierda).
    """
    lower = np.atleast_2d(np.asarray(lower, dtype=float))
    upper = np.atleast_2d(np.asarray(upper, dtype=float))
    d = upper - lower
    ang = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))  # y crece hacia abajo
    return ang * (1 if facing >= 0 else -1)


def _pt(df: pd.DataFrame, kp: str) -> np.ndarray:
    return df[[f"{kp}_x", f"{kp}_y"]].to_numpy(dtype=float)


def _mid(df: pd.DataFrame, a: str, b: str) -> np.ndarray:
    """Punto medio; si falta uno de los dos, usa el otro."""
    pa, pb = _pt(df, a), _pt(df, b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        m = np.nanmean(np.stack([pa, pb]), axis=0)
    return m


def torso_length_px(df: pd.DataFrame) -> float:
    sh = _mid(df, "left_shoulder", "right_shoulder")
    hp = _mid(df, "left_hip", "right_hip")
    d = np.linalg.norm(sh - hp, axis=1)
    d = d[np.isfinite(d)]
    if d.size == 0:
        raise ValueError("No hay frames con hombros y caderas visibles: no se puede escalar al jugador")
    return float(np.median(d))


def stature_px(df: pd.DataFrame, cfg: MetricsConfig) -> float | None:
    """Estatura estimada en px: distancia nariz-tobillos en postura erguida / fracción antropométrica."""
    nose = _pt(df, "nose")
    ank = _mid(df, "left_ankle", "right_ankle")
    h = ank[:, 1] - nose[:, 1]
    h = h[np.isfinite(h) & (h > 0)]
    if h.size < 10:
        return None
    return float(np.percentile(h, 90) / cfg.nose_to_ankle_height_frac)


def facing_direction(df: pd.DataFrame) -> int:
    """+1 si el jugador mira hacia la derecha de la imagen, -1 si hacia la izquierda.

    Usa la punta del pie respecto al talón (fiable en vista lateral) y, si no
    hay pies, la nariz respecto al centro de los hombros.
    """
    votes = []
    for s in SIDES:
        d = df[f"{s}_foot_index_x"].to_numpy(float) - df[f"{s}_heel_x"].to_numpy(float)
        votes.append(d[np.isfinite(d)])
    d = np.concatenate(votes)
    if d.size >= 10 and abs(np.median(d)) > 1e-6:
        return 1 if np.median(d) > 0 else -1
    sh = _mid(df, "left_shoulder", "right_shoulder")
    d = df["nose_x"].to_numpy(float) - sh[:, 0]
    d = d[np.isfinite(d)]
    if d.size and np.median(d) < 0:
        return -1
    return 1


@dataclass
class HandResult:
    side: str
    confidence: float
    method: str
    scores: dict[str, float] = field(default_factory=dict)


def detect_shooting_hand(df: pd.DataFrame) -> HandResult:
    """Detecta la mano de tiro: la muñeca que más a menudo está más alta por encima de la cabeza.

    En el release y el follow-through la mano de tiro queda por encima de la
    mano guía. Si no hay frames con manos sobre la cabeza, se compara la
    altura alcanzada (percentil 98) de cada muñeca.
    """
    nose_y = df["nose_y"].to_numpy(float)
    sh_y = _mid(df, "left_shoulder", "right_shoulder")[:, 1]
    head_y = np.where(np.isfinite(nose_y), nose_y, sh_y)
    ly = df["left_wrist_y"].to_numpy(float)
    ry = df["right_wrist_y"].to_numpy(float)
    above = (np.isfinite(ly) & (ly < head_y)) | (np.isfinite(ry) & (ry < head_y))
    both = above & np.isfinite(ly) & np.isfinite(ry)
    if both.sum() >= 5:
        r_higher = float(np.mean(ry[both] < ly[both]))
        side = "right" if r_higher >= 0.5 else "left"
        conf = abs(r_higher - 0.5) * 2
        return HandResult(side, conf, "muñeca_mas_alta", {"right": r_higher, "left": 1 - r_higher})
    torso = torso_length_px(df)
    scores = {}
    for s, y in (("left", ly), ("right", ry)):
        h = (sh_y - y) / torso
        h = h[np.isfinite(h)]
        scores[s] = float(np.percentile(h, 98)) if h.size else -np.inf
    side = "right" if scores["right"] >= scores["left"] else "left"
    diff = abs(scores["right"] - scores["left"])
    conf = float(min(1.0, diff / 0.5)) if np.isfinite(diff) else 0.0
    return HandResult(side, conf, "altura_maxima", scores)


@dataclass
class BodyScale:
    torso_px: float
    stature_px: float | None
    facing: int
    cm_per_px: float | None = None

    def to_dict(self) -> dict:
        return {
            "torso_px": self.torso_px,
            "stature_px": self.stature_px,
            "facing": "derecha" if self.facing > 0 else "izquierda",
            "cm_per_px": self.cm_per_px,
        }


def body_scale(df: pd.DataFrame, cfg: MetricsConfig) -> BodyScale:
    torso = torso_length_px(df)
    stat = stature_px(df, cfg)
    cm = cfg.height_cm / stat if (cfg.height_cm and stat) else None
    return BodyScale(torso_px=torso, stature_px=stat, facing=facing_direction(df), cm_per_px=cm)


def compute_angles(
    df: pd.DataFrame,
    side: str,
    scale: BodyScale,
    fs: float,
    sig_cfg: SignalConfig,
) -> pd.DataFrame:
    """Series temporales de ángulos y señales de tiro a partir de keypoints suavizados.

    Columnas de lado concreto (elbow_left…) y, para el análisis, las del lado de
    tiro (`elbow`, `wrist_h`…). Rodilla y cadera usan la media de las dos piernas
    visibles (en un tiro ambas se flexionan y así se tolera que una esté ocluida).
    """
    if side not in SIDES:
        raise ValueError(f"lado no válido: {side!r}")
    out = pd.DataFrame({"frame": df["frame"].to_numpy(), "t": df["t"].to_numpy()})
    for s in SIDES:
        out[f"elbow_{s}"] = angle_deg(_pt(df, f"{s}_shoulder"), _pt(df, f"{s}_elbow"), _pt(df, f"{s}_wrist"))
        out[f"knee_{s}"] = angle_deg(_pt(df, f"{s}_hip"), _pt(df, f"{s}_knee"), _pt(df, f"{s}_ankle"))
        out[f"hip_{s}"] = angle_deg(_pt(df, f"{s}_shoulder"), _pt(df, f"{s}_hip"), _pt(df, f"{s}_knee"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # filas sin ninguna pierna
        out["knee"] = np.nanmean(out[["knee_left", "knee_right"]].to_numpy(), axis=1)
        out["hip"] = np.nanmean(out[["hip_left", "hip_right"]].to_numpy(), axis=1)
    out["elbow"] = out[f"elbow_{side}"]

    mid_sh = _mid(df, "left_shoulder", "right_shoulder")
    mid_hp = _mid(df, "left_hip", "right_hip")
    out["trunk_lean"] = inclination_deg(mid_hp, mid_sh, scale.facing)

    T = scale.torso_px
    wrist = _pt(df, f"{side}_wrist")
    shoulder = _pt(df, f"{side}_shoulder")
    ankles = _mid(df, "left_ankle", "right_ankle")
    out["wrist_h"] = (mid_hp[:, 1] - wrist[:, 1]) / T
    out["shoulder_h"] = (mid_hp[:, 1] - shoulder[:, 1]) / T
    out["wrist_h_floor"] = (ankles[:, 1] - wrist[:, 1]) / T
    if scale.stature_px:
        out["wrist_h_floor_rel"] = (ankles[:, 1] - wrist[:, 1]) / scale.stature_px
    else:
        out["wrist_h_floor_rel"] = np.nan

    w = sig_cfg.derivative_window_s
    p = sig_cfg.derivative_polyorder
    out["wrist_vy"] = derivative(out["wrist_h"].to_numpy(), fs, w, p)
    out["elbow_vel"] = derivative(out["elbow"].to_numpy(), fs, w, p)
    out["knee_vel"] = derivative(out["knee"].to_numpy(), fs, w, p)
    return out


def _at(ang: pd.DataFrame, col: str, t: float) -> float | None:
    """Valor de una columna en el instante t (interpolación lineal; None si no hay dato)."""
    tt = ang["t"].to_numpy(float)
    v = ang[col].to_numpy(float)
    ok = np.isfinite(v)
    if ok.sum() < 2 or t < tt[ok][0] or t > tt[ok][-1]:
        return None
    i = np.searchsorted(tt, t)
    lo, hi = max(i - 1, 0), min(i, len(tt) - 1)
    if not (np.isfinite(v[lo]) and np.isfinite(v[hi])):
        return None
    if hi == lo or tt[hi] == tt[lo]:
        return float(v[lo])
    a = (t - tt[lo]) / (tt[hi] - tt[lo])
    return float(v[lo] + a * (v[hi] - v[lo]))


def _range(ang: pd.DataFrame, col: str, t0: float, t1: float, fn) -> float | None:
    m = (ang["t"] >= t0) & (ang["t"] <= t1)
    v = ang.loc[m, col].to_numpy(float)
    v = v[np.isfinite(v)]
    return float(fn(v)) if v.size else None


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def shot_metrics(ang: pd.DataFrame, shot, scale: BodyScale, ang_release: pd.DataFrame | None = None) -> dict:
    """Métricas de un tiro (preliminares: el informe completo llega en el siguiente hito).

    `ang_release`: señales a fps completo alrededor del release (si se afinó);
    se usan para los valores "en el release".
    """
    tr, tl, ts, te = shot.release.t, shot.load_end.t, shot.start.t, shot.end.t

    def at_rel(col: str) -> float | None:
        if ang_release is not None:
            v = _at(ang_release, col, tr)
            if v is not None:
                return v
        return _at(ang, col, tr)

    knee_min = _range(ang, "knee", ts, tr, np.min)
    knee_pre = _range(ang, "knee", ts - 0.3, ts + 0.05, np.max)
    rel_h_torso = at_rel("wrist_h_floor")
    rel_h_rel = at_rel("wrist_h_floor_rel")
    m = {
        "elbow_at_load_deg": _r(_at(ang, "elbow", tl), 1),
        "elbow_set_point_deg": _r(_range(ang, "elbow", tl, tr, np.min), 1),
        "elbow_at_release_deg": _r(at_rel("elbow"), 1),
        "knee_min_deg": _r(knee_min, 1),
        "knee_flexion_deg": _r(None if knee_min is None or knee_pre is None else knee_pre - knee_min, 1),
        "hip_at_load_deg": _r(_at(ang, "hip", tl), 1),
        "hip_at_release_deg": _r(at_rel("hip"), 1),
        "trunk_lean_at_release_deg": _r(at_rel("trunk_lean"), 1),
        "release_height_torso": _r(rel_h_torso),
        "release_height_rel_stature": _r(rel_h_rel),
        "release_height_cm": None,
        "load_duration_s": _r(tl - ts),
        "rise_duration_s": _r(tr - tl),
        "follow_through_s": _r(te - tr),
        "load_to_release_s": _r(tr - ts),
        "wrist_peak_speed_torso_s": _r(_range(ang, "wrist_vy", ts, tr + 0.05, np.max), 2),
    }
    if rel_h_torso is not None and scale.cm_per_px:
        m["release_height_cm"] = _r(rel_h_torso * scale.torso_px * scale.cm_per_px, 1)
    return m
