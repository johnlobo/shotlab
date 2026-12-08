"""Extracción de pose: recorre el vídeo, aplica el motor y sigue al tirador.

Salida: DataFrame "ancho" con una fila por frame procesado y columnas
`frame` (índice en el vídeo normalizado a fps completo), `t` (s), `found`,
`n_people` y, por cada keypoint, `<kp>_x`, `<kp>_y` (px) y `<kp>_c` (confianza).
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from shotlab.config import PoseConfig
from shotlab.pose.base import KEYPOINTS, PersonPose
from shotlab.pose.tracking import Tracker
from shotlab.video import iter_frames

log = logging.getLogger(__name__)


def keypoint_columns() -> list[str]:
    cols = []
    for k in KEYPOINTS:
        cols += [f"{k}_x", f"{k}_y", f"{k}_c"]
    return cols


def empty_row() -> np.ndarray:
    row = np.full(len(KEYPOINTS) * 3, np.nan)
    row[2::3] = 0.0
    return row


def person_to_row(p: PersonPose) -> np.ndarray:
    row = np.empty(len(KEYPOINTS) * 3)
    row[0::3] = p.xy[:, 0]
    row[1::3] = p.xy[:, 1]
    row[2::3] = p.conf
    return row


def run_pose(
    video_path: str | Path,
    frame_indices: Iterable[int],
    fps: float,
    frame_width: int,
    cfg: PoseConfig,
    backend=None,
    seed: tuple[np.ndarray, float, float] | None = None,
    label: str = "pose",
    progress: bool = True,
) -> pd.DataFrame:
    """Calcula la pose en los frames indicados (en orden) del vídeo normalizado.

    `backend` permite inyectar un motor (tests); si es None se crea según cfg.
    `seed` = (centro, tamaño, t) inicializa el seguimiento (refinado del release).
    """
    from shotlab.pose.mediapipe_backend import create_backend

    indices = sorted(set(int(i) for i in frame_indices))
    tracker = Tracker(frame_width, cfg.initial_target, cfg.track_max_jump, cfg.track_reacquire_s)
    if seed is not None:
        tracker.seed(*seed)
    rows, meta = [], []
    be = backend if backend is not None else create_backend(cfg)
    t0 = time.time()
    last_print = t0
    total = len(indices)
    with be:
        for n, (idx, frame) in enumerate(iter_frames(video_path, indices), start=1):
            t = idx / fps
            people = be.process(frame, int(round(t * 1000)))
            chosen = tracker.select(people, t)
            rows.append(person_to_row(chosen) if chosen is not None else empty_row())
            meta.append((idx, t, chosen is not None, len(people)))
            now = time.time()
            if progress and (now - last_print > 5 or n == total):
                rate = n / max(now - t0, 1e-6)
                eta = (total - n) / max(rate, 1e-6)
                print(f"  [{label}] {n}/{total} frames · {rate:.1f} fps · quedan ~{eta:.0f} s",
                      file=sys.stderr, flush=True)
                last_print = now
    df = pd.DataFrame(rows, columns=keypoint_columns())
    m = pd.DataFrame(meta, columns=["frame", "t", "found", "n_people"])
    out = pd.concat([m, df], axis=1)
    if len(out) < total:
        log.warning("Se esperaban %d frames y se leyeron %d", total, len(out))
    return out


def run_pose_windows(
    video_path: str | Path,
    windows: list[list[int]],
    fps: float,
    frame_width: int,
    cfg: PoseConfig,
    seeds: list[tuple[np.ndarray, float, float] | None],
    progress: bool = True,
    backend_factory=None,
) -> list[pd.DataFrame]:
    """Pose a fps completo en varias ventanas de frames con una sola lectura del vídeo.

    Cada ventana usa un motor y un seguimiento nuevos (MediaPipe en modo vídeo
    necesita timestamps continuos), inicializados con `seeds[i]`.
    """
    from shotlab.pose.mediapipe_backend import create_backend

    factory = backend_factory or (lambda: create_backend(cfg))
    wins = [sorted(set(int(i) for i in w)) for w in windows]
    owner: dict[int, list[int]] = {}
    for wi, w in enumerate(wins):
        for idx in w:
            owner.setdefault(idx, []).append(wi)
    rows: list[list] = [[] for _ in wins]
    metas: list[list] = [[] for _ in wins]
    backends = [None] * len(wins)
    trackers = [None] * len(wins)
    remaining = [len(w) for w in wins]
    total = sum(remaining)
    done = 0
    t0 = last = time.time()
    try:
        for idx, frame in iter_frames(video_path, owner.keys()):
            for wi in owner[idx]:
                if backends[wi] is None:
                    backends[wi] = factory().__enter__()
                    trackers[wi] = Tracker(frame_width, cfg.initial_target, cfg.track_max_jump,
                                           cfg.track_reacquire_s)
                    if seeds[wi] is not None:
                        c, sz, _ = seeds[wi]
                        trackers[wi].seed(c, sz, idx / fps)
                t = idx / fps
                people = backends[wi].process(frame, int(round(t * 1000)))
                chosen = trackers[wi].select(people, t)
                rows[wi].append(person_to_row(chosen) if chosen is not None else empty_row())
                metas[wi].append((idx, t, chosen is not None, len(people)))
                remaining[wi] -= 1
                done += 1
                if remaining[wi] == 0:
                    backends[wi].__exit__(None, None, None)
                    backends[wi] = None
            now = time.time()
            if progress and (now - last > 5 or done == total):
                print(f"  [release a fps completo] {done}/{total} frames · {done / max(now - t0, 1e-6):.1f} fps",
                      file=sys.stderr, flush=True)
                last = now
    finally:
        for be in backends:
            if be is not None:
                be.__exit__(None, None, None)
    out = []
    for wi in range(len(wins)):
        df = pd.DataFrame(rows[wi], columns=keypoint_columns())
        m = pd.DataFrame(metas[wi], columns=["frame", "t", "found", "n_people"])
        out.append(pd.concat([m, df], axis=1))
    return out


def track_seed_at(df: pd.DataFrame, t: float) -> tuple[np.ndarray, float, float] | None:
    """Estado de seguimiento (centro, tamaño, t) del tirador cerca del instante t."""
    found = df[df["found"]]
    if found.empty:
        return None
    i = int((found["t"] - t).abs().idxmin())
    r = df.loc[i]
    pts = []
    for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"):
        if r[f"{k}_c"] >= 0.3:
            pts.append((r[f"{k}_x"], r[f"{k}_y"]))
    if not pts:
        return None
    sh = [(r[f"{k}_x"], r[f"{k}_y"]) for k in ("left_shoulder", "right_shoulder") if r[f"{k}_c"] >= 0.3]
    hp = [(r[f"{k}_x"], r[f"{k}_y"]) for k in ("left_hip", "right_hip") if r[f"{k}_c"] >= 0.3]
    size = float(np.linalg.norm(np.mean(sh, 0) - np.mean(hp, 0))) if sh and hp else 50.0
    # El seed se fecha justo antes del inicio de la ventana para que no se considere "perdido".
    return np.mean(pts, axis=0), max(size, 1.0), float(t)
