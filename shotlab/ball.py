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


def hoop_at(marks: tuple[float, ...], t: float) -> tuple[float, float, float] | None:
    """Aro (x, y, diámetro) de la marca más cercana a t. marks: t, x, y, diámetro repetidos."""
    if len(marks) < 4 or len(marks) % 4:
        return None
    m = min((marks[i:i + 4] for i in range(0, len(marks), 4)), key=lambda q: abs(q[0] - t))
    return float(m[1]), float(m[2]), float(m[3])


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


# ---------------------------------------------------------------------------------------
# Aro detectado automáticamente (modelo E-BARD en ONNX; ver README)
# ---------------------------------------------------------------------------------------

HOOP_CLASS = 1  # clases del modelo: 0 balón, 1 aro, 2 jugador, 3 árbitro


class HoopDetector:
    """Detector de aros (YOLOv8n de E-BARD exportado a ONNX: no ejecuta código al cargarse)."""

    def __init__(self, cfg: BallConfig, models_dir: str = "models"):
        path = Path(models_dir) / cfg.hoop_model
        if not path.is_file():
            raise RuntimeError(f"No está el modelo de aros {path} (ver README, «Aro automático»)")
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError("Falta ultralytics: pip install -e '.[ball]'") from e
        self.model = YOLO(str(path), task="detect")
        self.cfg = cfg

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        """(x, y, ancho, alto, confianza) de cada aro: caja de aro y red."""
        res = self.model.predict(frame_bgr, imgsz=self.cfg.hoop_imgsz, conf=self.cfg.hoop_conf,
                                 classes=[HOOP_CLASS], verbose=False)[0]
        return [tuple(float(v) for v in b.xywh[0].tolist()) + (float(b.conf),) for b in res.boxes]


def create_hoop_detector(cfg: BallConfig, models_dir: str = "models") -> HoopDetector:
    return HoopDetector(cfg, models_dir)


HOOP_COLUMNS = ["frame", "t", "x", "y", "w", "h", "conf"]


def detect_hoops(video: Path, frames: list[int], fps: float, detector, cache: pd.DataFrame | None = None
                 ) -> pd.DataFrame:
    """Cajas de aro en los frames pedidos (con caché; fila NaN si no hay aro en ese frame)."""
    done = set() if cache is None or cache.empty else set(cache["frame"].astype(int))
    todo = sorted(set(int(f) for f in frames) - done)
    rows = []
    for f, img in iter_frames(video, todo):
        dets = detector.detect(img)
        if not dets:
            rows.append((f, f / fps, np.nan, np.nan, np.nan, np.nan, 0.0))
        for x, y, w, h, c in dets:
            rows.append((f, f / fps, x, y, w, h, c))
    new = pd.DataFrame(rows, columns=HOOP_COLUMNS)
    if cache is not None and not cache.empty:
        new = pd.concat([cache, new], ignore_index=True) if len(new) else cache.copy()
    return new.sort_values(["frame", "conf"], ascending=[True, False]).reset_index(drop=True)


@dataclass
class HoopTrack:
    """Posición del aro a lo largo del tiempo (la cámara puede moverse): centro del aro y diámetro."""
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    d: np.ndarray
    n_frames: int
    first_t: float

    def at(self, t: float) -> tuple[float, float, float]:
        return (float(np.interp(t, self.t, self.x)), float(np.interp(t, self.t, self.y)),
                float(np.interp(t, self.t, self.d)))

    def to_list(self) -> list[list[float]]:
        return [[round(float(a), 3), round(float(b), 1), round(float(c), 1), round(float(e), 1)]
                for a, b, c, e in zip(self.t, self.x, self.y, self.d)]


def hoop_track(dets: pd.DataFrame, cfg: BallConfig) -> HoopTrack | None:
    """Filtra las detecciones por consistencia (tamaño y saltos) y devuelve la trayectoria del aro.

    La caja del modelo abarca aro y red: el centro del aro está cerca de su borde superior
    (`hoop_rim_y_frac`) y su diámetro es aproximadamente el ancho de la caja (`hoop_rim_w_frac`).
    """
    d = dets.dropna(subset=["x"])
    if d.empty:
        return None
    # 1) Tamaño coherente con el aro más habitual (descarta cajas diminutas o enormes)
    w_med, h_med = float(d["w"].median()), float(d["h"].median())
    d = d[(d["w"].between(w_med * 0.6, w_med * 1.6)) & (d["h"].between(h_med * 0.6, h_med * 1.6))]
    if d.empty:
        return None
    # 2) En cada fotograma, la caja más cercana al consenso de posición de los vecinos (±0,5 s)
    tt, xx, yy = d["t"].to_numpy(float), d["x"].to_numpy(float), d["y"].to_numpy(float)
    best = []
    for f, g in d.groupby("frame"):
        t0 = float(g["t"].iat[0])
        near = np.abs(tt - t0) <= 0.5
        cx, cy = float(np.median(xx[near])), float(np.median(yy[near]))
        best.append(g.loc[(np.hypot(g["x"] - cx, g["y"] - cy)).idxmin()])
    d = pd.DataFrame(best).sort_values("t")
    if len(d) < cfg.hoop_min_frames:
        return None
    # Quita saltos imposibles respecto a la mediana móvil (falsos positivos aislados)
    xm = d["x"].rolling(5, center=True, min_periods=1).median()
    ym = d["y"].rolling(5, center=True, min_periods=1).median()
    keep = (np.hypot(d["x"] - xm, d["y"] - ym) <= cfg.hoop_max_jump_w * w_med)
    d = d[keep]
    if len(d) < cfg.hoop_min_frames:
        return None
    rim_y = d["y"] - d["h"] / 2 + cfg.hoop_rim_y_frac * d["h"]
    return HoopTrack(t=d["t"].to_numpy(float), x=d["x"].to_numpy(float), y=rim_y.to_numpy(float),
                     d=(d["w"] * cfg.hoop_rim_w_frac).to_numpy(float), n_frames=len(d), first_t=float(d["t"].min()))


def judge_made_tracked(track: list[BallDet], hoop: HoopTrack, release_t: float, cfg: BallConfig) -> ShotResult:
    """Como `judge_made`, pero con el aro en movimiento: se trabaja en coordenadas relativas al aro."""
    rel = []
    for p in track:
        hx, hy, _ = hoop.at(p.t)
        rel.append(BallDet(p.frame, p.t, p.x - hx, p.y - hy, p.r, p.conf))
    res = judge_made(rel, (0.0, 0.0, float(np.median(hoop.d))), release_t, cfg)
    if res.cross_x is not None and res.cross_t is not None:
        res.cross_x = res.cross_x + hoop.at(res.cross_t)[0]
    return res


# ---------------------------------------------------------------------------------------
# Canastas vistas con independencia del cuerpo: el balón atraviesa el aro
# ---------------------------------------------------------------------------------------

BALL_CLASS_EBARD = 0


def scan_hoop_segments(hoop_dets: pd.DataFrame, cfg: BallConfig) -> list[tuple[float, float]]:
    """Tramos de tiempo en que el aro está en plano (detecciones con huecos de menos de 1 s)."""
    d = hoop_dets.dropna(subset=["x"]).sort_values("t")
    if d.empty:
        return []
    segs, a, b = [], None, None
    for t in d["t"]:
        if a is None:
            a = b = t
        elif t - b <= 1.0:
            b = t
        else:
            segs.append((a, b))
            a = b = t
    segs.append((a, b))
    return [(max(0.0, s - 0.5), e + 0.5) for s, e in segs if e - s >= 0.2 or len(d) >= cfg.hoop_min_frames]


@dataclass
class HoopEvent:
    t: float
    made: bool
    reason: str
    x: float
    y: float


def hoop_events(ball: pd.DataFrame, hoop: HoopTrack, cfg: BallConfig) -> list[HoopEvent]:
    """Busca pasos del balón por el aro: cruce del plano del aro hacia abajo (dentro = canasta).

    Un "fallo" es un balón que llega a la zona del aro bajando y no lo atraviesa por dentro.
    """
    b = ball.dropna(subset=["x"]).sort_values(["t", "conf"], ascending=[True, False])
    b = b[(b["t"] >= hoop.t[0] - 0.2) & (b["t"] <= hoop.t[-1] + 0.2)]
    # Un balón por fotograma: el más coherente con la trayectoria (evita pares real-falso)
    pts, prev = [], None
    for _, g in b.groupby("frame", sort=True):
        if prev is None:
            r = g.iloc[0]
        else:
            r = g.loc[np.hypot(g["x"] - prev[0], g["y"] - prev[1]).idxmin()]
        t = float(r["t"])
        hx, hy, hd = hoop.at(t)
        if prev is not None and np.hypot(r["x"] - prev[0], r["y"] - prev[1]) > cfg.hoop_ball_max_jump * hd * max(
                1.0, (t - prev[2]) * 30):
            continue  # salto imposible: detección falsa
        prev = (float(r["x"]), float(r["y"]), t)
        pts.append((t, float(r["x"]) - hx, float(r["y"]) - hy, hd, float(r["x"]), float(r["y"])))
    events: list[HoopEvent] = []
    last_t = -1e9
    for (t0, x0, y0, d0, *_), (t1, x1, y1, d1, X1, Y1) in zip(pts, pts[1:]):
        if t1 - t0 > cfg.max_cross_gap_s or t1 - last_t < cfg.hoop_event_gap_s:
            continue
        d = (d0 + d1) / 2
        if y0 < 0 <= y1:  # cruza el plano del aro hacia abajo
            xc = x0 + (0 - y0) / (y1 - y0) * (x1 - x0)
            if abs(xc) <= d / 2 * cfg.made_tolerance:
                events.append(HoopEvent(t1, True, "el balón atraviesa el aro", X1, Y1))
            elif abs(xc) <= d * 1.5:
                events.append(HoopEvent(t1, False, "el balón baja junto al aro sin entrar", X1, Y1))
            else:
                continue
            last_t = t1
    return events


def drop_hoops_on_player(dets: pd.DataFrame, wrists: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                         margin: float = 0.2) -> pd.DataFrame:
    """Quita las detecciones de aro que contienen una muñeca del tirador en ese instante.

    El detector confunde a veces las manos y el balón por encima de la cabeza con un aro;
    un aro de verdad nunca está donde están las muñecas. `wrists`: (t, x, y) de cada muñeca.
    """
    if dets.empty or not wrists:
        return dets
    is_hoop = dets["cls"] == HOOP_CLASS if "cls" in dets else np.ones(len(dets), bool)
    keep = np.ones(len(dets), bool)
    for i, (t, x, y, w, h) in enumerate(dets[["t", "x", "y", "w", "h"]].to_numpy(float)):
        if not bool(np.asarray(is_hoop)[i]):
            continue
        if not np.isfinite(x):
            continue
        hw, hh = w * (0.5 + margin), h * (0.5 + margin)
        for wt, wx, wy in wrists:
            ok = np.isfinite(wx) & np.isfinite(wy)
            if ok.sum() < 2:
                continue
            px, py = np.interp(t, wt[ok], wx[ok]), np.interp(t, wt[ok], wy[ok])
            if abs(px - x) <= hw and abs(py - y) <= hh:
                keep[i] = False
                break
    return dets[keep]


def scan_baskets(video: Path, fps: float, n_frames: int, cfg: BallConfig, detector,
                 cache: pd.DataFrame | None = None, wrists: list | None = None
                 ) -> tuple[list[HoopEvent], pd.DataFrame]:
    """Recorre el vídeo: aro a `hoop_fps` y, donde se ve, balón y aro a fps completo (un solo modelo)."""
    step = max(1, int(round(fps / cfg.hoop_fps)))
    coarse = detect_dual(video, list(range(0, n_frames, step)), fps, detector, cache)
    coarse_f = drop_hoops_on_player(coarse, wrists or [])
    segs = scan_hoop_segments(coarse_f[coarse_f["cls"] == HOOP_CLASS], cfg)
    fine_frames = [f for a, b in segs for f in range(int(a * fps), min(n_frames, int(b * fps) + 1))]
    allf = detect_dual(video, fine_frames, fps, detector, coarse) if fine_frames else coarse
    clean = drop_hoops_on_player(allf, wrists or [])
    events: list[HoopEvent] = []
    for a, b in segs:
        w = clean[(clean["t"] >= a) & (clean["t"] <= b)]
        ht = hoop_track(w[w["cls"] == HOOP_CLASS][HOOP_COLUMNS], cfg)
        if ht is not None:
            balls = w[w["cls"] == BALL_CLASS_EBARD][["frame", "t", "x", "y", "w", "h", "conf"]]
            events += hoop_events(balls, ht, cfg)
    return events, allf


DUAL_COLUMNS = ["frame", "t", "cls", "x", "y", "w", "h", "conf"]


def detect_dual(video: Path, frames: list[int], fps: float, detector, cache: pd.DataFrame | None) -> pd.DataFrame:
    """Balón y aro con el modelo E-BARD en los frames pedidos (con caché)."""
    done = set() if cache is None or cache.empty else set(cache["frame"].astype(int))
    todo = sorted(set(int(f) for f in frames) - done)
    rows = []
    for f, img in iter_frames(video, todo):
        res = detector.model.predict(img, imgsz=detector.cfg.hoop_imgsz, conf=detector.cfg.hoop_conf,
                                     classes=[BALL_CLASS_EBARD, HOOP_CLASS], verbose=False)[0]
        if not len(res.boxes):
            rows.append((f, f / fps, -1, np.nan, np.nan, np.nan, np.nan, 0.0))
        for bx in res.boxes:
            x, y, w, h = (float(v) for v in bx.xywh[0].tolist())
            rows.append((f, f / fps, int(bx.cls), x, y, w, h, float(bx.conf)))
    new = pd.DataFrame(rows, columns=DUAL_COLUMNS)
    if cache is not None and not cache.empty:
        new = pd.concat([cache, new], ignore_index=True) if len(new) else cache.copy()
    return new.sort_values(["frame", "conf"], ascending=[True, False]).reset_index(drop=True)
