"""Tipos comunes a todos los motores de pose.

Cualquier motor (MediaPipe, RTMPose…) devuelve, por frame, una lista de
personas con los mismos KEYPOINTS en píxeles y una confianza 0-1 por punto.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

KEYPOINTS: tuple[str, ...] = (
    "nose",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)
KP_INDEX = {name: i for i, name in enumerate(KEYPOINTS)}

# Segmentos para dibujar el esqueleto (render) y validar.
SKELETON: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_ankle", "left_heel"), ("left_heel", "left_foot_index"), ("left_ankle", "left_foot_index"),
    ("right_ankle", "right_heel"), ("right_heel", "right_foot_index"), ("right_ankle", "right_foot_index"),
)


@dataclass
class PersonPose:
    xy: np.ndarray
    """(K, 2) en píxeles."""
    conf: np.ndarray
    """(K,) confianza 0-1 (visibilidad: dentro de imagen y no ocluido)."""

    def center_and_size(self, min_conf: float = 0.3) -> tuple[np.ndarray | None, float]:
        """Centro del torso y tamaño de referencia (longitud de torso o, si no, altura visible)."""
        idx = [KP_INDEX[k] for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
        ok = self.conf[idx] >= min_conf
        pts = self.xy[idx][ok]
        if len(pts) == 0:
            return None, 0.0
        center = pts.mean(axis=0)
        sh = [self.xy[KP_INDEX[k]] for k in ("left_shoulder", "right_shoulder") if self.conf[KP_INDEX[k]] >= min_conf]
        hp = [self.xy[KP_INDEX[k]] for k in ("left_hip", "right_hip") if self.conf[KP_INDEX[k]] >= min_conf]
        if sh and hp:
            size = float(np.linalg.norm(np.mean(sh, axis=0) - np.mean(hp, axis=0)))
        else:
            vis = self.xy[self.conf >= min_conf]
            size = float(np.ptp(vis[:, 1]) / 3.0) if len(vis) > 1 else 0.0
        return center, max(size, 1.0)

    def bbox_height(self, min_conf: float = 0.3) -> float:
        vis = self.xy[self.conf >= min_conf]
        return float(np.ptp(vis[:, 1])) if len(vis) > 1 else 0.0


class PoseBackend(Protocol):
    """Interfaz de un motor de pose. Se usa como context manager."""

    name: str

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[PersonPose]:
        """Detecta personas en un frame. Los timestamps deben ser crecientes."""
        ...

    def __enter__(self) -> "PoseBackend": ...

    def __exit__(self, *exc: object) -> None: ...
