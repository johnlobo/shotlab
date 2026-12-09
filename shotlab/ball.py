"""Fase 2: balón (YOLO, seguimiento, parábola), ángulo de salida y acierto con el aro marcado a mano.

- Detección: YOLO preentrenado (COCO "sports ball", clase 32), solo en una ventana
  alrededor de cada tiro y a `ball.ball_fps` como máximo. Las detecciones se
  guardan en `ball_detections.parquet` para que `reanalyze` no repita YOLO.
- Seguimiento: empieza junto a la muñeca de tiro en el release y avanza con
  predicción de velocidad constante y una puerta de distancia (en torsos),
  tolerando huecos (oclusiones, balón fuera del encuadre).
- Trayectoria: ajuste robusto x(t) lineal, y(t) cuadrático desde el release.
  Ángulo de salida = atan2(-vy0, |vx0|) en grados sobre la horizontal. Solo es
  fiable en vista lateral (el balón se mueve en el plano de la imagen).
- Escala por gravedad: la curvatura del ajuste (px/s²) frente a 9,81 m/s² da
  px/m y, con ello, la velocidad de salida en m/s sin conocer la estatura.
- Acierto: con el aro marcado (centro x, y y diámetro en píxeles del vídeo
  normalizado), se busca el cruce descendente del plano del aro dentro del aro
  y que no vuelva a subir por encima (rebote).
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from shotlab.config import BallConfig
from shotlab.video import iter_frames

log = logging.getLogger(__name__)

G = 9.81
SPORTS_BALL = 32


@dataclass
class BallDet:
    frame: int
    t: float
    x: float
    y: float
    r: float
    conf: float


class BallDetector(Protocol):
    def detect(self, frame_bgr: np.ndarray, frame_index: int | None = None) -> list[tuple[float, float, float, float]]:
        """Devuelve (x, y, radio, confianza) de cada balón detectado."""
        ...


class YoloBallDetector:
    def __init__(self, cfg: BallConfig, models_dir: str = "models"):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # dependencia opcional
            raise RuntimeError("Falta ultralytics: pip install -e '.[ball]'") from e
        path = Path(models_dir) / cfg.model
        self.model = YOLO(str(path) if path.exists() else cfg.model)
        if not path.exists():  # ultralytics lo descarga en el directorio actual: lo movemos a models/
            downloaded = Path(cfg.model)
            if downloaded.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                downloaded.replace(path)
        self.cfg = cfg

    def detect(self, frame_bgr: np.ndarray, frame_index: int | None = None) -> list[tuple[float, float, float, float]]:
        res = self.model.predict(frame_bgr, imgsz=self.cfg.imgsz, classes=[SPORTS_BALL], conf=self.cfg.conf,
                                 verbose=False)[0]
        out = []
        for b in res.boxes:
            x, y, w, h = (float(v) for v in b.xywh[0].tolist())
            out.append((x, y, (w + h) / 4.0, float(b.conf)))
        return out


def create_ball_detector(cfg: BallConfig, models_dir: str = "models") -> BallDetector:
    return YoloBallDetector(cfg, models_dir)


# ---------------------------------------------------------------------------------------
# Detección por ventanas con caché
# ---------------------------------------------------------------------------------------

DET_COLUMNS = ["frame", "t", "x", "y", "r", "conf"]


def detect_in_frames(video: Path, frames: list[int], fps: float, detector: BallDetector,
                     cache: pd.DataFrame | None = None, progress: bool = True) -> pd.DataFrame:
    """Detecciones en los frames pedidos. Reutiliza `cache` (frames ya procesados, con o sin balón).

    El resultado incluye una fila con x = NaN para los frames procesados sin detección,
    para que la caché sepa que ese frame ya se miró.
    """
    done = set() if cache is None or cache.empty else set(cache["frame"].astype(int))
    todo = sorted(set(int(f) for f in frames) - done)
    rows: list[tuple] = []
    t0 = last = time.time()
    for n, (f, img) in enumerate(iter_frames(video, todo), start=1):
        dets = detector.detect(img, f)
        if not dets:
            rows.append((f, f / fps, np.nan, np.nan, np.nan, 0.0))
        for x, y, r, c in dets:
            rows.append((f, f / fps, x, y, r, c))
        now = time.time()
        if progress and (now - last > 5 or n == len(todo)):
            print(f"  [balón] {n}/{len(todo)} frames · {n / max(now - t0, 1e-6):.1f} fps", file=sys.stderr, flush=True)
            last = now
    new = pd.DataFrame(rows, columns=DET_COLUMNS)
    if cache is not None and not cache.empty:
        new = pd.concat([cache, new], ignore_index=True) if len(new) else cache.copy()
    return new.sort_values(["frame", "conf"], ascending=[True, False]).reset_index(drop=True)


def window_frames(release_frame: int, fps: float, n_frames: int, cfg: BallConfig) -> list[int]:
    step = max(1, int(round(fps / cfg.ball_fps))) if cfg.ball_fps and cfg.ball_fps < fps else 1
    a = max(0, release_frame - int(round(cfg.window_before_s * fps)))
    b = min(n_frames - 1, release_frame + int(round(cfg.window_after_s * fps)))
    return list(range(a, b + 1, step))


# ---------------------------------------------------------------------------------------
# Seguimiento y trayectoria
# ---------------------------------------------------------------------------------------


def track_ball(dets: pd.DataFrame, release_t: float, wrist_xy: tuple[float, float] | None, torso_px: float,
               cfg: BallConfig) -> list[BallDet]:
    """Elige la secuencia de detecciones que corresponde al balón lanzado."""
    d = dets.dropna(subset=["x"])
    if d.empty:
        return []
    T = max(torso_px, 1.0)
    # Arranque: detección cercana a la muñeca, justo antes o después del release
    start = d[(d["t"] >= release_t - cfg.start_before_s) & (d["t"] <= release_t + cfg.start_after_s)]
    if start.empty:
        return []
    if wrist_xy is not None and all(np.isfinite(wrist_xy)):
        dist = np.hypot(start["x"] - wrist_xy[0], start["y"] - wrist_xy[1]) / T
        start = start.assign(_d=dist)
        start = start[start["_d"] <= cfg.start_max_dist_torso]
        if start.empty:
            return []
        first = start.sort_values(["_d", "conf"], ascending=[True, False]).iloc[0]
    else:
        first = start.sort_values("conf", ascending=False).iloc[0]
    track = [BallDet(int(first.frame), float(first.t), float(first.x), float(first.y), float(first.r),
                     float(first.conf))]
    later = d[d["frame"] > track[0].frame]
    for f, grp in later.groupby("frame", sort=True):
        last = track[-1]
        t = float(grp["t"].iat[0])
        dt = t - last.t
        if t > release_t + cfg.fit_window_s:
            break  # el resto se sigue con la parábola ajustada (extend_with_parabola)
        if len(track) >= 2:
            p = track[-2]
            vx = (last.x - p.x) / max(last.t - p.t, 1e-6)
            vy = (last.y - p.y) / max(last.t - p.t, 1e-6)
        else:
            vx = vy = 0.0
        px, py = last.x + vx * dt, last.y + vy * dt
        gate = cfg.gate_torso * T + 0.5 * np.hypot(vx, vy) * dt
        dd = np.hypot(grp["x"] - px, grp["y"] - py)
        j = int(np.argmin(dd.to_numpy()))
        if dd.iat[j] <= gate and dt <= cfg.max_track_gap_s:
            r = grp.iloc[j]
            track.append(BallDet(int(f), t, float(r.x), float(r.y), float(r.r), float(r.conf)))
        elif dt > cfg.max_track_gap_s:
            break
    return track


def extend_with_parabola(track: list[BallDet], dets: pd.DataFrame, traj: "Trajectory", torso_px: float,
                         cfg: BallConfig) -> list[BallDet]:
    """Prolonga el seguimiento más allá del tramo inicial usando la parábola como predicción.

    Permite huecos largos (balón fuera del encuadre) porque la predicción balística no
    depende de los últimos puntos. La puerta crece con el tiempo transcurrido.
    """
    d = dets.dropna(subset=["x"])
    last_t = track[-1].t if track else traj.t0
    out = list(track)
    T = max(torso_px, 1.0)
    for f, grp in d[d["t"] > last_t].groupby("frame", sort=True):
        t = float(grp["t"].iat[0])
        px, py = traj.pos(t)
        gate = cfg.gate_torso * T * (1.0 + 1.5 * (t - traj.t_last if t > traj.t_last else 0.0))
        dd = np.hypot(grp["x"] - px, grp["y"] - py)
        j = int(np.argmin(dd.to_numpy()))
        if dd.iat[j] <= gate:
            r = grp.iloc[j]
            out.append(BallDet(int(f), t, float(r.x), float(r.y), float(r.r), float(r.conf)))
    return out


@dataclass
class Trajectory:
    t0: float
    """Instante de referencia (release)."""
    x0: float
    y0: float
    vx: float
    vy: float
    ay: float
    """Aceleración vertical en px/s² (positiva hacia abajo)."""
    n_points: int
    rms_px: float
    t_first: float
    t_last: float
    launch_angle_deg: float
    px_per_m_gravity: float | None
    speed_ms: float | None
    quality: str
    used: list[int] = field(default_factory=list)

    def pos(self, t: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        tt = np.asarray(t, float) - self.t0
        return self.x0 + self.vx * tt, self.y0 + self.vy * tt + 0.5 * self.ay * tt**2

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, float):
                d[k] = round(v, 4)
        return d


def _fit(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    A1 = np.vstack([np.ones_like(t), t]).T
    A2 = np.vstack([np.ones_like(t), t, 0.5 * t**2]).T
    cx, *_ = np.linalg.lstsq(A1, x, rcond=None)
    cy, *_ = np.linalg.lstsq(A2, y, rcond=None)
    return cx, cy


def fit_trajectory(track: list[BallDet], release_t: float, cfg: BallConfig) -> Trajectory | None:
    """Ajuste robusto de la parábola en la fase de vuelo libre inicial."""
    pts = [p for p in track if release_t - 0.02 <= p.t <= release_t + cfg.fit_window_s]
    if len(pts) < cfg.min_fit_points:
        return None
    t = np.array([p.t for p in pts]) - release_t
    x = np.array([p.x for p in pts])
    y = np.array([p.y for p in pts])
    keep = np.ones(len(t), bool)
    for _ in range(3):
        if keep.sum() < cfg.min_fit_points:
            return None
        cx, cy = _fit(t[keep], x[keep], y[keep])
        res = np.hypot(x - (cx[0] + cx[1] * t), y - (cy[0] + cy[1] * t + 0.5 * cy[2] * t**2))
        mad = np.median(np.abs(res[keep])) + 1e-6
        new_keep = res <= max(4.0 * mad * 1.4826, 3.0)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    cx, cy = _fit(t[keep], x[keep], y[keep])
    res = np.hypot(x - (cx[0] + cx[1] * t), y - (cy[0] + cy[1] * t + 0.5 * cy[2] * t**2))[keep]
    vx, vy, ay = float(cx[1]), float(cy[1]), float(cy[2])
    angle = float(np.degrees(np.arctan2(-vy, abs(vx))))
    px_per_m = ay / G if ay > 0 else None
    speed = float(np.hypot(vx, vy) / px_per_m) if px_per_m else None
    quality = "ok"
    if ay <= 0:
        quality = "sin_gravedad"  # el balón no cae: trayectoria hacia/desde la cámara o mal seguida
    elif t[keep].max() - t[keep].min() < 0.12:
        quality = "tramo_corto"
    return Trajectory(
        t0=release_t, x0=float(cx[0]), y0=float(cy[0]), vx=vx, vy=vy, ay=ay, n_points=int(keep.sum()),
        rms_px=float(np.sqrt(np.mean(res**2))) if len(res) else float("nan"),
        t_first=float(t[keep].min() + release_t), t_last=float(t[keep].max() + release_t),
        launch_angle_deg=angle, px_per_m_gravity=px_per_m, speed_ms=speed, quality=quality,
        used=[p.frame for p, k in zip(pts, keep) if k],
    )


def ball_release_time(track: list[BallDet], wrist_t: np.ndarray, wrist_x: np.ndarray, wrist_y: np.ndarray,
                      coarse_release_t: float, cfg: BallConfig) -> float | None:
    """Instante en que el balón se separa de la mano: el centro supera `release_sep_radii` radios de la muñeca.

    Con el balón en la mano su centro está a ~1-1.5 radios de la muñeca. Se interpola
    entre detecciones consecutivas. Devuelve None si no hay un cruce claro cerca del
    release estimado por el cuerpo.
    """
    pts = [p for p in track if abs(p.t - coarse_release_t) <= cfg.release_search_s]
    if len(pts) < 2:
        return None
    sep = []
    for p in pts:
        wx = float(np.interp(p.t, wrist_t, wrist_x))
        wy = float(np.interp(p.t, wrist_t, wrist_y))
        sep.append(np.hypot(p.x - wx, p.y - wy) / max(p.r, 1.0))
    thr = cfg.release_sep_radii
    for (a, sa), (b, sb) in zip(zip(pts, sep), zip(pts[1:], sep[1:])):
        if sa < thr <= sb and b.t - a.t <= cfg.max_track_gap_s:
            return a.t + (thr - sa) / (sb - sa) * (b.t - a.t)
    return None


# ---------------------------------------------------------------------------------------
# Acierto
# ---------------------------------------------------------------------------------------


@dataclass
class ShotResult:
    made: bool | None
    reason: str
    cross_x: float | None = None
    cross_t: float | None = None


def judge_made(track: list[BallDet], hoop: tuple[float, float, float], release_t: float,
               cfg: BallConfig) -> ShotResult:
    """Decide si el balón entra: cruce descendente del plano del aro dentro del aro y sin rebote."""
    hx, hy, hd = hoop
    pts = [p for p in track if p.t > release_t]
    if len(pts) < 2:
        return ShotResult(None, "sin trayectoria del balón")
    ys = np.array([p.y for p in pts])
    if ys.min() > hy:
        if pts[-1].t - release_t < 0.5:
            return ShotResult(None, "se pierde el balón antes de llegar al aro")
        return ShotResult(False, "no llega a la altura del aro (corto)")
    half_in = hd / 2 * cfg.made_tolerance
    for a, b in zip(pts, pts[1:]):
        if a.y < hy <= b.y and b.t - a.t <= cfg.max_cross_gap_s:  # cruce hacia abajo
            frac = (hy - a.y) / (b.y - a.y)
            xc = a.x + frac * (b.x - a.x)
            tc = a.t + frac * (b.t - a.t)
            if abs(xc - hx) > half_in:
                return ShotResult(False, "cruza la altura del aro por fuera", xc, tc)
            after = [p for p in pts if p.t > tc]
            if any(p.y < hy - 0.5 * hd for p in after if p.t - tc < 0.6):
                return ShotResult(False, "rebota en el aro y sale", xc, tc)
            below = [p for p in after if p.y > hy and abs(p.x - hx) <= hd]
            if below or not after:
                return ShotResult(True, "pasa por dentro del aro", xc, tc)
            return ShotResult(None, "cruza por dentro pero no se confirma la salida por debajo", xc, tc)
    return ShotResult(None, "no se observa el cruce con el aro (balón fuera del encuadre)")
