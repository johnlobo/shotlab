"""Generador de tiros sintéticos (vista lateral) para tests y demostraciones.

Produce un DataFrame con el mismo formato que `pose.run_pose`, a partir de una
cinemática 2D sencilla con perfiles articulares conocidos. La "verdad" de cada
tiro (release = final de la extensión del codo, máxima flexión de rodilla…) se
devuelve aparte para comparar con lo detectado.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from shotlab.pose import keypoint_columns
from shotlab.pose.base import KEYPOINTS


def ease(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return (1 - np.cos(np.pi * u)) / 2


def ramp(t: np.ndarray, t0: float, t1: float, v0: float, v1: float) -> np.ndarray:
    """Transición suave de v0 a v1 entre t0 y t1 (fuera del intervalo: devuelve NaN)."""
    out = np.full_like(t, np.nan, dtype=float)
    m = (t >= t0) & (t <= t1)
    out[m] = v0 + (v1 - v0) * ease((t[m] - t0) / (t1 - t0))
    return out


@dataclass
class ShotTruth:
    release_t: float
    load_end_t: float
    knee_min_deg: float
    elbow_set_deg: float
    elbow_release_deg: float


def _profile(t: np.ndarray, base: float, keys: list[tuple[float, float]]) -> np.ndarray:
    """Perfil por tramos: lista de (instante, valor) con transiciones suaves entre ellos."""
    v = np.full_like(t, base, dtype=float)
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        r = ramp(t, t0, t1, v0, v1)
        m = ~np.isnan(r)
        v[m] = r[m]
    return v


def synthetic_shots(
    fps: float = 60,
    release_times: tuple[float, ...] = (1.5, 4.0, 6.5),
    duration: float | None = None,
    hand: str = "right",
    facing: int = 1,
    torso_px: float = 120.0,
    noise_px: float = 0.0,
    seed: int = 0,
    knee_min: float = 115.0,
    elbow_set: float = 60.0,
    elbow_release: float = 172.0,
    shoulder_half_width: float = 0.08,
    knee_lead_s: float = 0.0,
) -> tuple[pd.DataFrame, list[ShotTruth]]:
    """`shoulder_half_width` (en torsos): 0.08 ≈ vista lateral; 0.4 ≈ vista frontal."""
    duration = duration or (max(release_times) + 1.5)
    n = int(round(duration * fps))
    t = np.arange(n) / fps
    T = torso_px
    knee = np.full(n, 170.0)
    arm = np.full(n, 30.0)  # brazo: 0 = colgando, 90 = horizontal al frente, 180 = arriba
    elbow = np.full(n, 80.0)
    lift = np.zeros(n)
    truths = []
    for tr in release_times:
        # knee_lead_s > 0: las piernas se flexionan y se estiran antes (terminan antes de que suba el balón)
        kl = knee_lead_s
        knee_k = [(tr - 0.75 - kl, 170), (tr - 0.30 - kl, knee_min), (tr - 0.02 - kl, 172), (tr + 0.30, 172),
                  (tr + 0.70, 170)]
        arm_k = [(tr - 0.65, 30), (tr - 0.20, 100), (tr, 150), (tr + 0.40, 150), (tr + 0.90, 30)]
        elb_k = [(tr - 0.65, 80), (tr - 0.20, elbow_set), (tr, elbow_release), (tr + 0.40, elbow_release),
                 (tr + 0.90, 80)]
        for arr, keys in ((knee, knee_k), (arm, arm_k), (elbow, elb_k)):
            r = _profile(t, np.nan, keys)
            m = ~np.isnan(r)
            arr[m] = r[m]
        jm = (t >= tr - 0.1) & (t <= tr + 0.3)
        lift[jm] = 0.15 * T * np.sin(np.pi * (t[jm] - (tr - 0.1)) / 0.4)
        truths.append(ShotTruth(tr, tr - 0.30 - kl, knee_min, elbow_set, elbow_release))

    f = 1 if facing >= 0 else -1
    x0, floor = 600.0, 900.0
    L, U, F = 1.0 * T, 0.6 * T, 0.55 * T
    pts = {k: np.zeros((n, 2)) for k in KEYPOINTS}
    a_s = np.radians((180 - knee) / 2)  # inclinación de espinilla/muslo
    lean = np.radians(10.0)
    hw = shoulder_half_width * T
    for side, dx in (("left", -hw), ("right", hw)):
        # Profundidad simulada: un lado ligeramente desplazado
        ankle = np.stack([np.full(n, x0 + dx), floor - lift], axis=1)
        kn = ankle + np.stack([f * L * np.sin(a_s), -L * np.cos(a_s)], axis=1)
        hp = kn + np.stack([-f * L * np.sin(a_s), -L * np.cos(a_s)], axis=1)
        sh = hp + np.stack([np.full(n, f * T * np.sin(lean)), np.full(n, -T * np.cos(lean))], axis=1)
        shooting = side == hand
        phi = np.radians(arm if shooting else arm - 10)
        el_ang = elbow if shooting else np.clip(elbow, 70, 100)
        psi = phi + np.radians(180 - el_ang)
        # dirección del brazo (sin φ, cos φ) con y hacia abajo: φ=0 cuelga, φ=180 arriba
        el = sh + np.stack([f * U * np.sin(phi), U * np.cos(phi)], axis=1)
        wr = el + np.stack([f * F * np.sin(psi), F * np.cos(psi)], axis=1)
        if not shooting:
            wr[:, 1] += 0.08 * T  # la mano guía queda algo más baja
        pts[f"{side}_ankle"], pts[f"{side}_knee"], pts[f"{side}_hip"] = ankle, kn, hp
        pts[f"{side}_shoulder"], pts[f"{side}_elbow"], pts[f"{side}_wrist"] = sh, el, wr
        pts[f"{side}_heel"] = ankle + np.array([-f * 0.15 * T, 0.05 * T])
        pts[f"{side}_foot_index"] = ankle + np.array([f * 0.35 * T, 0.08 * T])
    mid_sh = (pts["left_shoulder"] + pts["right_shoulder"]) / 2
    pts["nose"] = mid_sh + np.array([f * 0.2 * T, -0.45 * T])

    rng = np.random.default_rng(seed)
    data = {"frame": np.arange(n), "t": t, "found": True, "n_people": 1}
    cols = {}
    for k in KEYPOINTS:
        xy = pts[k] + (rng.normal(0, noise_px, (n, 2)) if noise_px > 0 else 0)
        cols[f"{k}_x"], cols[f"{k}_y"], cols[f"{k}_c"] = xy[:, 0], xy[:, 1], np.full(n, 0.95)
    data.update({c: cols[c] for c in keypoint_columns()})
    return pd.DataFrame(data), truths


def occlude(df: pd.DataFrame, keypoints: list[str], t0: float, t1: float, conf: float = 0.05) -> pd.DataFrame:
    df = df.copy()
    m = (df["t"] >= t0) & (df["t"] < t1)
    for k in keypoints:
        df.loc[m, f"{k}_c"] = conf
        # los valores de un motor real durante la oclusión son poco fiables
        df.loc[m, f"{k}_x"] += 40
    return df
