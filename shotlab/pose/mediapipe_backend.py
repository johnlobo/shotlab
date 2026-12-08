"""Motor de pose MediaPipe (API Tasks, PoseLandmarker)."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from shotlab.config import PoseConfig
from shotlab.pose.base import KEYPOINTS, PersonPose

log = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"
)

# Índices de los 33 landmarks de MediaPipe que usamos, en el orden de KEYPOINTS.
_MP_INDEX = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}
_SEL = np.array([_MP_INDEX[k] for k in KEYPOINTS])


@contextlib.contextmanager
def _quiet_native_stderr():
    """Silencia los logs nativos (C++/LiteRT) de MediaPipe al crear y cerrar el modelo.

    Escriben directamente en el descriptor 2 y no se pueden filtrar con logging.
    Con SHOTLAB_DEBUG=1 no se silencia nada.
    """
    if os.environ.get("SHOTLAB_DEBUG"):
        yield
        return
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def ensure_model(cfg: PoseConfig) -> Path:
    """Devuelve la ruta del modelo, descargándolo la primera vez (solo se descarga el modelo público)."""
    if cfg.model not in ("lite", "full", "heavy"):
        raise ValueError(f"modelo MediaPipe desconocido: {cfg.model!r} (lite, full, heavy)")
    path = Path(cfg.models_dir) / f"pose_landmarker_{cfg.model}.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = MODEL_URL.format(v=cfg.model)
        log.warning("Descargando modelo de pose %s → %s", url, path)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


class MediaPipeBackend:
    name = "mediapipe"

    def __init__(self, cfg: PoseConfig):
        self.cfg = cfg
        self._landmarker = None

    def __enter__(self) -> "MediaPipeBackend":
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(self.cfg))),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=self.cfg.num_poses,
            min_pose_detection_confidence=self.cfg.min_detection_confidence,
            min_pose_presence_confidence=self.cfg.min_presence_confidence,
            min_tracking_confidence=self.cfg.min_tracking_confidence,
        )
        with _quiet_native_stderr():
            self._landmarker = vision.PoseLandmarker.create_from_options(opts)
            # el primer frame también emite avisos nativos
            self._landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((64, 64, 3), np.uint8)), -1)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._landmarker is not None:
            with _quiet_native_stderr():
                self._landmarker.close()
            self._landmarker = None

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[PersonPose]:
        import mediapipe as mp

        if self._landmarker is None:
            raise RuntimeError("Usa el backend dentro de un bloque 'with'")
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(timestamp_ms)
        )
        people: list[PersonPose] = []
        for landmarks in result.pose_landmarks:
            arr = np.array(
                [
                    (
                        lm.x * w,
                        lm.y * h,
                        lm.visibility if lm.visibility is not None else 1.0,
                        lm.presence if lm.presence is not None else 1.0,
                    )
                    for lm in landmarks
                ],
                dtype=np.float64,
            )[_SEL]
            conf = np.clip(np.minimum(arr[:, 2], arr[:, 3]), 0.0, 1.0)
            people.append(PersonPose(xy=arr[:, :2].copy(), conf=conf))
        return people


def create_backend(cfg: PoseConfig):
    if cfg.backend == "mediapipe":
        return MediaPipeBackend(cfg)
    raise ValueError(f"motor de pose no disponible: {cfg.backend!r}")
