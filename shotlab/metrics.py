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


def stature_torso_ratio(df: pd.DataFrame, cfg: MetricsConfig) -> float | None:
    """Estatura del jugador en unidades de su torso.

    Se toma la distancia vertical nariz-tobillos relativa al torso del mismo frame
    (independiente de la distancia a la cámara), el percentil 90 (postura erguida),
    y se divide por la fracción antropométrica nariz-tobillo / estatura.
    """
    nose = _pt(df, "nose")
    ank = _mid(df, "left_ankle", "right_ankle")
    with np.errstate(invalid="ignore", divide="ignore"):
        h = (ank[:, 1] - nose[:, 1]) / torso_per_frame(df)
    h = h[np.isfinite(h) & (h > 0)]
    if h.size < 10:
        return None
    return float(np.percentile(h, 90) / cfg.nose_to_ankle_height_frac)


def torso_scale_series(df: pd.DataFrame, fs: float, window_s: float, fallback: float) -> np.ndarray:
    """Escala por frame: mediana móvil de la longitud del torso, con huecos interpolados."""
    tor = pd.Series(torso_per_frame(df))
    w = max(1, int(round(window_s * fs)))
    med = tor.rolling(w, center=True, min_periods=max(1, w // 4)).median()
    med = med.interpolate(limit_direction="both")
    out = med.to_numpy(float, copy=True)
    out[~np.isfinite(out)] = fallback
    return out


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


def arm_visibility(raw: pd.DataFrame, releases: list[float], min_conf: float,
                   before_s: float = 0.9, after_s: float = 0.5) -> dict[str, float] | None:
    """Fracción de frames, alrededor de cada release, en que se ven codo y muñeca de cada brazo."""
    t = raw["t"].to_numpy(float)
    m = np.zeros(len(raw), dtype=bool)
    for r in releases:
        m |= (t >= r - before_s) & (t <= r + after_s)
    if not m.any():
        return None
    return {s: round(float(np.mean([np.mean(raw[f"{s}_{j}_c"].to_numpy(float)[m] >= min_conf)
                                    for j in ("elbow", "wrist")])), 3) for s in SIDES}


@dataclass
class BodyScale:
    torso_px: float
    """Mediana global del torso (px). Solo informativa: la escala real se calcula por frame."""
    stature_torso: float | None
    """Estatura estimada en torsos."""
    facing: int
    height_cm: float | None = None
    scale_window_s: float = 1.0
    segment_ref: dict[str, float] = field(default_factory=dict)
    """Longitud de referencia de cada segmento, relativa al torso (percentil alto del clip)."""
    min_plane_ratio: float = 0.0
    """cos(max_out_of_plane_deg): por debajo, el segmento está en escorzo."""

    def to_dict(self) -> dict:
        return {
            "torso_px_median": round(self.torso_px, 1),
            "stature_torso": None if self.stature_torso is None else round(self.stature_torso, 3),
            "facing": "derecha" if self.facing > 0 else "izquierda",
            "height_cm": self.height_cm,
            "scale_window_s": self.scale_window_s,
            "segment_ref_torso": {k: round(v, 3) for k, v in self.segment_ref.items()},
            "min_plane_ratio": round(self.min_plane_ratio, 3),
        }


SEGMENTS = {
    f"{part}_{s}": (f"{s}_{a}", f"{s}_{b}")
    for s in SIDES
    for part, (a, b) in {
        "upper_arm": ("shoulder", "elbow"),
        "forearm": ("elbow", "wrist"),
        "thigh": ("hip", "knee"),
        "shank": ("knee", "ankle"),
    }.items()
}


def torso_per_frame(df: pd.DataFrame) -> np.ndarray:
    sh = _mid(df, "left_shoulder", "right_shoulder")
    hp = _mid(df, "left_hip", "right_hip")
    return np.linalg.norm(sh - hp, axis=1)


def segment_ratio(df: pd.DataFrame, seg: str) -> np.ndarray:
    """Longitud proyectada del segmento / longitud del torso en el mismo frame.

    Al dividir por el torso del mismo frame, el valor no depende de la distancia a
    la cámara ni del zoom (vídeos grabados en mano).
    """
    a, b = SEGMENTS[seg]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.linalg.norm(_pt(df, a) - _pt(df, b), axis=1) / torso_per_frame(df)


def body_scale(df: pd.DataFrame, cfg: MetricsConfig) -> BodyScale:
    torso = torso_length_px(df)
    stat = stature_torso_ratio(df, cfg)
    refs = {}
    for seg in SEGMENTS:
        r = segment_ratio(df, seg)
        r = r[np.isfinite(r)]
        if r.size >= 10:
            refs[seg] = float(np.percentile(r, cfg.segment_ref_percentile))
    return BodyScale(
        torso_px=torso, stature_torso=stat, facing=facing_direction(df), height_cm=cfg.height_cm,
        scale_window_s=cfg.scale_window_s,
        segment_ref=refs, min_plane_ratio=float(np.cos(np.radians(cfg.max_out_of_plane_deg))),
    )


def in_plane(df: pd.DataFrame, scale: BodyScale, *segments: str) -> np.ndarray:
    """True en los frames en que todos los segmentos están cerca del plano de la imagen."""
    ok = np.ones(len(df), dtype=bool)
    for seg in segments:
        ref = scale.segment_ref.get(seg)
        if not ref:
            return np.zeros(len(df), dtype=bool)
        r = segment_ratio(df, seg) / ref
        ok &= np.isfinite(r) & (r >= scale.min_plane_ratio)
    return ok


def estimate_view(df: pd.DataFrame, cfg: MetricsConfig, mask: np.ndarray | None = None) -> dict:
    """Estima la vista de la cámara a partir de la anchura de hombros relativa al torso.

    De frente, hombros/torso ≈ `shoulder_torso_frontal`; de lado, cerca de 0. El giro
    estimado del jugador respecto a la cámara es arccos(ratio / referencia).
    """
    sw = np.linalg.norm(_pt(df, "left_shoulder") - _pt(df, "right_shoulder"), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = sw / torso_per_frame(df)
    if mask is not None:
        r = r[mask]
    r = r[np.isfinite(r)]
    if r.size == 0:
        return {"view": None, "yaw_deg": None, "shoulder_torso": None}
    ratio = float(np.median(r))
    yaw = float(np.degrees(np.arccos(min(1.0, ratio / cfg.shoulder_torso_frontal))))
    if yaw >= cfg.side_min_yaw_deg:
        view = "side"
    elif yaw <= cfg.front_max_yaw_deg:
        # Por la anchura de hombros no se distingue el pecho de la espalda: manda la vista declarada
        view = "back" if cfg.view == "back" else "front"
    else:
        view = "diagonal"
    return {"view": view, "yaw_deg": round(yaw, 1), "shoulder_torso": round(ratio, 3)}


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
    # Fiabilidad 2D (escorzo): el ángulo solo vale si sus segmentos están cerca del plano de la imagen
    out["elbow_ok"] = in_plane(df, scale, f"upper_arm_{side}", f"forearm_{side}")
    knee_ok_sides = [in_plane(df, scale, f"thigh_{s}", f"shank_{s}") for s in SIDES]
    out["knee_ok"] = knee_ok_sides[0] | knee_ok_sides[1]
    out["hip_ok"] = in_plane(df, scale, "thigh_left") | in_plane(df, scale, "thigh_right")

    mid_sh = _mid(df, "left_shoulder", "right_shoulder")
    mid_hp = _mid(df, "left_hip", "right_hip")
    out["trunk_lean"] = inclination_deg(mid_hp, mid_sh, scale.facing)

    T = torso_scale_series(df, fs, scale.scale_window_s, scale.torso_px)
    out["torso_px"] = T
    wrist = _pt(df, f"{side}_wrist")
    shoulder = _pt(df, f"{side}_shoulder")
    ankles = _mid(df, "left_ankle", "right_ankle")
    out["wrist_h"] = (mid_hp[:, 1] - wrist[:, 1]) / T
    out["shoulder_h"] = (mid_hp[:, 1] - shoulder[:, 1]) / T
    out["wrist_h_floor"] = (ankles[:, 1] - wrist[:, 1]) / T
    if scale.stature_torso:
        out["wrist_h_floor_rel"] = (ankles[:, 1] - wrist[:, 1]) / (T * scale.stature_torso)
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


def _ok_at(ang: pd.DataFrame, col: str, t: float) -> bool:
    if col not in ang:
        return True
    i = int(np.argmin(np.abs(ang["t"].to_numpy(float) - t)))
    return bool(ang[col].iat[i])


def _range_ok(ang: pd.DataFrame, col: str, ok_col: str, t0: float, t1: float, fn,
              min_frac: float) -> tuple[float | None, bool]:
    """Agregado de `col` en [t0, t1] usando solo frames fiables. Devuelve (valor, fiable)."""
    m = ((ang["t"] >= t0) & (ang["t"] <= t1)).to_numpy()
    v = ang[col].to_numpy(float)[m]
    ok = ang[ok_col].to_numpy(bool)[m] if ok_col in ang else np.ones(m.sum(), bool)
    good = np.isfinite(v) & ok
    if v.size == 0 or good.sum() == 0 or good.mean() < min_frac:
        return None, False
    return float(fn(v[good])), True


def shot_metrics(ang: pd.DataFrame, shot, scale: BodyScale, ang_release: pd.DataFrame | None = None,
                 min_reliable_frac: float = 0.5) -> dict:
    """Métricas de un tiro (preliminares: el informe completo llega en el siguiente hito).

    `ang_release`: señales a fps completo alrededor del release (si se afinó);
    se usan para los valores "en el release". Los ángulos en escorzo (segmentos
    muy fuera del plano de la imagen) se dejan en None y se añade un aviso al tiro.
    """
    tr, tl, ts, te = shot.release.t, shot.load_end.t, shot.start.t, shot.end.t
    unreliable: list[str] = []

    def src_rel() -> pd.DataFrame:
        if ang_release is not None and _at(ang_release, "elbow", tr) is not None:
            return ang_release
        return ang

    def at_rel(col: str) -> float | None:
        if ang_release is not None:
            v = _at(ang_release, col, tr)
            if v is not None:
                return v
        return _at(ang, col, tr)

    def checked(value: float | None, a: pd.DataFrame, ok_col: str, t: float, label: str) -> float | None:
        if value is None:
            return None
        if not _ok_at(a, ok_col, t):
            unreliable.append(label)
            return None
        return value

    elbow_load = checked(_at(ang, "elbow", tl), ang, "elbow_ok", tl, "codo en carga")
    elbow_set, ok = _range_ok(ang, "elbow", "elbow_ok", tl, tr, np.min, min_reliable_frac)
    if not ok and _range(ang, "elbow", tl, tr, np.min) is not None:
        unreliable.append("codo en set point")
    elbow_rel = checked(at_rel("elbow"), src_rel(), "elbow_ok", tr, "codo en release")
    knee_min, ok_min = _range_ok(ang, "knee", "knee_ok", ts, tr, np.min, min_reliable_frac)
    knee_pre, ok_pre = _range_ok(ang, "knee", "knee_ok", ts - 0.3, ts + 0.05, np.max, min_reliable_frac)
    if not (ok_min and ok_pre) and _range(ang, "knee", ts, tr, np.min) is not None:
        unreliable.append("rodilla")
        knee_min = knee_pre = None
    hip_load = checked(_at(ang, "hip", tl), ang, "hip_ok", tl, "cadera en carga")
    hip_rel = checked(at_rel("hip"), src_rel(), "hip_ok", tr, "cadera en release")

    rel_h_torso = at_rel("wrist_h_floor")
    rel_h_rel = at_rel("wrist_h_floor_rel")
    m = {
        "elbow_at_load_deg": _r(elbow_load, 1),
        "elbow_set_point_deg": _r(elbow_set, 1),
        "elbow_at_release_deg": _r(elbow_rel, 1),
        "knee_min_deg": _r(knee_min, 1),
        "knee_flexion_deg": _r(None if knee_min is None or knee_pre is None else knee_pre - knee_min, 1),
        "hip_at_load_deg": _r(hip_load, 1),
        "hip_at_release_deg": _r(hip_rel, 1),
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
    if rel_h_rel is not None and scale.height_cm:
        m["release_height_cm"] = _r(rel_h_rel * scale.height_cm, 1)
    if unreliable:
        msg = "ángulo en escorzo (no fiable en 2D, se omite): " + ", ".join(unreliable)
        if msg not in shot.warnings:
            shot.warnings.append(msg)
    return m
