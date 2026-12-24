"""Segmentación de tiros y detección de fases a partir de las señales de `metrics.compute_angles`.

Algoritmo por tiro (todos los umbrales en `PhaseConfig`):

1. Candidatos: picos de velocidad vertical de la muñeca de tiro (`wrist_vy`,
   torsos/s) por encima de `min_wrist_speed`, separados `min_shot_separation_s`,
   y en los que la muñeca llega a subir `min_wrist_above_shoulder` torsos por
   encima del hombro poco después (descarta pases y botes).
2. Release: alrededor del pico, se busca el pico de velocidad de extensión del
   codo y el release es el primer instante posterior en que esa velocidad cae
   por debajo de `release_elbow_vel_frac` × pico, es decir, el final de la
   extensión del codo, con interpolación sub-frame. Alternativas si el codo no
   se ve: máximo ángulo de codo, final de la subida de la muñeca o, en último
   caso, el pico de velocidad de la muñeca.
3. Fin de la carga: máxima flexión de rodilla antes del release (o el punto
   más bajo de la muñeca si no hay piernas o casi no se flexionan).
4. Inicio de la carga: último instante antes del fin de carga en que la
   rodilla estaba a menos de `load_start_margin_deg` de su extensión previa.
5. Fin del follow-through: la muñeca baja por debajo del hombro, o
   `follow_max_s` tras el release.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from shotlab.config import PhaseConfig
from shotlab.models import Event, Shot


def _ev(ang: pd.DataFrame, i: int, method: str = "", t: float | None = None) -> Event:
    i = int(np.clip(i, 0, len(ang) - 1))
    tt = float(ang["t"].iat[i]) if t is None else float(t)
    fr = int(ang["frame"].iat[i])
    if t is not None and len(ang) > 1:
        # frame más cercano al instante sub-frame
        tvals = ang["t"].to_numpy(float)
        j = int(np.argmin(np.abs(tvals - tt)))
        fr = int(ang["frame"].iat[j])
    return Event(frame=fr, t=tt, method=method)


def _idx(fs: float, seconds: float) -> int:
    return max(1, int(round(seconds * fs)))


def _nanargmin(v: np.ndarray) -> int | None:
    return None if np.all(np.isnan(v)) else int(np.nanargmin(v))


def _nanargmax(v: np.ndarray) -> int | None:
    return None if np.all(np.isnan(v)) else int(np.nanargmax(v))


def find_release(ang: pd.DataFrame, i_peak: int, fs: float, cfg: PhaseConfig) -> tuple[int, float, str]:
    """Devuelve (índice, t sub-frame, método) del release alrededor del pico de la muñeca."""
    n = len(ang)
    a = max(0, i_peak - _idx(fs, cfg.release_search_before_s))
    b = min(n, i_peak + _idx(fs, cfg.release_search_after_s) + 1)
    t = ang["t"].to_numpy(float)
    ev = ang["elbow_vel"].to_numpy(float)[a:b]
    el = ang["elbow"].to_numpy(float)[a:b]
    j = _nanargmax(ev)
    if j is not None and ev[j] >= cfg.min_elbow_ext_speed:
        thr = cfg.release_elbow_vel_frac * ev[j]
        for k in range(j + 1, len(ev)):
            if np.isnan(ev[k]):
                break
            if ev[k] < thr:
                # Interpolación lineal del cruce entre k-1 y k
                v0, v1 = ev[k - 1], ev[k]
                frac = (v0 - thr) / (v0 - v1) if v0 != v1 else 1.0
                tc = t[a + k - 1] + frac * (t[a + k] - t[a + k - 1])
                return a + k, float(tc), "fin_extension_codo"
        jm = _nanargmax(el[j:])
        if jm is not None:
            return a + j + jm, float(t[a + j + jm]), "max_extension_codo"
    jm = _nanargmax(el)
    if jm is not None and np.mean(np.isfinite(el)) >= 0.5:
        return a + jm, float(t[a + jm]), "max_extension_codo"
    # Sin codo: final de la subida de la muñeca (su velocidad cae a una fracción del pico)
    vy = ang["wrist_vy"].to_numpy(float)
    thr = cfg.release_wrist_vel_frac * vy[i_peak]
    for k in range(i_peak + 1, b):
        if np.isnan(vy[k]):
            break
        if vy[k] < thr:
            v0, v1 = vy[k - 1], vy[k]
            frac = (v0 - thr) / (v0 - v1) if v0 != v1 else 1.0
            return k, float(t[k - 1] + frac * (t[k] - t[k - 1])), "fin_subida_muneca"
    return i_peak, float(t[i_peak]), "pico_muneca"


def _last_near_max(v: np.ndarray, lo: int, hi: int, margin: float) -> int | None:
    """Último índice en [lo, hi) cuyo valor está a menos de `margin` del máximo previo a hi."""
    seg = v[lo:hi]
    if seg.size == 0 or np.all(np.isnan(seg)):
        return None
    ref = np.nanmax(seg)
    ok = np.flatnonzero(seg >= ref - margin)
    return lo + int(ok[-1]) if ok.size else None


def detect_shots(ang: pd.DataFrame, fs: float, cfg: PhaseConfig, camera: str = "cam1") -> list[Shot]:
    n = len(ang)
    if n < 3:
        return []
    t = ang["t"].to_numpy(float)
    vy = ang["wrist_vy"].to_numpy(float)
    wh = ang["wrist_h"].to_numpy(float)
    sh = ang["shoulder_h"].to_numpy(float)
    knee = ang["knee"].to_numpy(float)

    peaks, _ = find_peaks(
        np.nan_to_num(vy, nan=0.0),
        height=cfg.min_wrist_speed,
        distance=_idx(fs, cfg.min_shot_separation_s),
    )
    shots: list[Shot] = []
    prev_end = -1
    for p in peaks:
        hi = min(n, p + _idx(fs, cfg.above_shoulder_search_s) + 1)
        above = wh[p:hi] - sh[p:hi]
        if np.all(np.isnan(above)) or np.nanmax(above) < cfg.min_wrist_above_shoulder:
            continue
        warnings: list[str] = []

        i_rel, t_rel, rel_method = find_release(ang, p, fs, cfg)
        if rel_method != "fin_extension_codo":
            warnings.append(f"release estimado por {rel_method.replace('_', ' ')} (codo poco visible)")
        if np.isnan(ang["elbow"].iat[i_rel]):
            warnings.append("oclusión del codo en el release")

        # Fin de carga
        lo = max(0, i_rel - _idx(fs, cfg.load_search_s), prev_end + 1)
        knee_seg = knee[lo:i_rel + 1]
        dip_j = _nanargmin(wh[lo:i_rel + 1])
        dip = _ev(ang, lo + dip_j, "muneca_mas_baja") if dip_j is not None else None
        kj = _nanargmin(knee_seg)
        knee_ok = (
            kj is not None
            and np.mean(np.isfinite(knee_seg)) >= cfg.min_valid_frac
            and np.nanmax(knee_seg[: kj + 1]) - knee_seg[kj] >= cfg.min_knee_flexion_deg
        )
        if knee_ok:
            i_load, load_method = lo + kj, "max_flexion_rodilla"
        elif dip_j is not None:
            i_load, load_method = lo + dip_j, "muneca_mas_baja"
            warnings.append("sin flexión de rodilla clara: fin de carga por el punto más bajo de la muñeca")
        else:
            i_load, load_method = max(lo, i_rel - _idx(fs, 0.3)), "fijo"
            warnings.append("fin de carga sin datos: se asume 0,3 s antes del release")

        # Inicio de carga
        if knee_ok:
            i_start = _last_near_max(knee, lo, i_load + 1, cfg.load_start_margin_deg)
            start_method = "inicio_flexion_rodilla"
        else:
            i_start = _last_near_max(wh, lo, i_load + 1, 0.1)
            start_method = "inicio_bajada_muneca"
        if i_start is None or i_start >= i_load:
            i_start, start_method = max(lo, i_load - _idx(fs, 0.4)), "fijo"

        # Fin del follow-through
        i_max_end = min(n - 1, i_rel + _idx(fs, cfg.follow_max_s))
        i_end, end_method = i_max_end, "tiempo_maximo"
        below = np.flatnonzero((wh[i_rel:i_max_end + 1] < sh[i_rel:i_max_end + 1]))
        if below.size:
            i_end, end_method = i_rel + int(below[0]), "muneca_bajo_hombro"

        # Calidad
        a, b = i_start, i_end + 1
        cols = ["elbow", "wrist_h", "knee"]
        valid = float(np.mean([np.mean(np.isfinite(ang[c].to_numpy(float)[a:b])) for c in cols]))
        conf = valid
        conf *= {"fin_extension_codo": 1.0, "max_extension_codo": 0.8, "fin_subida_muneca": 0.6}.get(rel_method, 0.4)
        conf *= 1.0 if knee_ok else 0.8
        if valid < cfg.min_valid_frac:
            warnings.append(f"solo {valid:.0%} de datos válidos en el tiro (oclusiones)")

        shots.append(
            Shot(
                index=len(shots) + 1,
                start=_ev(ang, i_start, start_method),
                load_end=_ev(ang, i_load, load_method),
                release=_ev(ang, i_rel, rel_method, t=t_rel),
                end=_ev(ang, i_end, end_method),
                wrist_peak=_ev(ang, p, "pico_velocidad_muneca"),
                dip=dip,
                confidence=round(conf, 3),
                warnings=warnings,
                camera=camera,
            )
        )
        prev_end = i_end
    return shots


def add_guided_shots(shots: list[Shot], ang: pd.DataFrame, expected: list[dict[str, float]],
                     cfg: PhaseConfig, camera: str) -> list[Shot]:
    """Añade los tiros que vio otra cámara y esta no (desde atrás, el cuerpo suele tapar la muñeca).

    `expected`: tiempos start, load_end, release y end de cada tiro, ya en el reloj de esta cámara.
    Se descartan los que no caben en el vídeo o coinciden con un tiro ya detectado.
    """
    if not len(ang):
        return shots
    t = ang["t"].to_numpy(float)
    out = list(shots)
    for e in expected:
        if not t[0] <= e["release"] <= t[-1]:
            continue
        if any(abs(s.release.t - e["release"]) < cfg.min_shot_separation_s / 2 for s in shots):
            continue
        ev = {k: _ev(ang, int(np.argmin(np.abs(t - e[k]))), "otra_camara", t=float(np.clip(e[k], t[0], t[-1])))
              for k in ("start", "load_end", "release", "end")}
        m = (t >= ev["start"].t) & (t <= ev["end"].t)
        valid = float(np.mean([np.mean(np.isfinite(ang[c].to_numpy(float)[m])) for c in ("elbow", "wrist_h", "knee")]))
        out.append(Shot(index=0, **ev, wrist_peak=ev["release"], confidence=round(0.4 * valid, 3), camera=camera,
                        guided=True, warnings=["esta cámara no lo detectó: los tiempos vienen de la otra cámara"]))
    out.sort(key=lambda s: s.release.t)
    for i, s in enumerate(out, start=1):
        s.index = i
    return out


def refine_release(ang_full: pd.DataFrame, coarse_t: float, fs_full: float, cfg: PhaseConfig) -> tuple[Event, str] | None:
    """Recalcula el release con señales a fps completo en una ventana alrededor del release grueso.

    Devuelve (evento, método) o None si no hay datos suficientes.
    """
    if len(ang_full) < 5:
        return None
    t = ang_full["t"].to_numpy(float)
    vy = ang_full["wrist_vy"].to_numpy(float)
    m = (t >= coarse_t - 0.25) & (t <= coarse_t + 0.1) & np.isfinite(vy)
    if not m.any():
        return None
    cand = np.flatnonzero(m)
    p = int(cand[np.argmax(vy[cand])])
    i, tr, method = find_release(ang_full, p, fs_full, cfg)
    return _ev(ang_full, i, method, t=tr), method
