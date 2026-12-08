"""Seguimiento del tirador cuando hay varias personas en el encuadre."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shotlab.pose.base import PersonPose


@dataclass
class TrackState:
    center: np.ndarray
    size: float
    t: float


class Tracker:
    """Elige a la misma persona frame a frame por continuidad espacial.

    - Al principio (o tras perderla más de `reacquire_s`) elige según
      `initial_target`: la más grande, la más centrada, la más a la izquierda o
      la más a la derecha.
    - Después, la persona cuyo centro de torso esté más cerca del último
      conocido, siempre que el salto sea menor que `max_jump` torsos.
    """

    def __init__(
        self,
        frame_width: int,
        initial_target: str = "largest",
        max_jump: float = 1.5,
        reacquire_s: float = 1.0,
    ):
        if initial_target not in ("largest", "center", "left", "right"):
            raise ValueError(f"initial_target no válido: {initial_target!r}")
        self.frame_width = frame_width
        self.initial_target = initial_target
        self.max_jump = max_jump
        self.reacquire_s = reacquire_s
        self.state: TrackState | None = None

    def seed(self, center: np.ndarray, size: float, t: float) -> None:
        self.state = TrackState(np.asarray(center, dtype=float), float(size), float(t))

    def _initial(self, people: list[tuple[PersonPose, np.ndarray, float]]) -> int:
        if self.initial_target == "largest":
            return int(np.argmax([p.bbox_height() for p, _, _ in people]))
        xs = np.array([c[0] for _, c, _ in people])
        if self.initial_target == "center":
            return int(np.argmin(np.abs(xs - self.frame_width / 2)))
        if self.initial_target == "left":
            return int(np.argmin(xs))
        return int(np.argmax(xs))

    def select(self, people: list[PersonPose], t: float) -> PersonPose | None:
        cands = []
        for p in people:
            c, s = p.center_and_size()
            if c is not None:
                cands.append((p, c, s))
        if not cands:
            return None
        lost = self.state is None or (t - self.state.t) > self.reacquire_s
        if lost:
            idx = self._initial(cands)
        else:
            assert self.state is not None
            d = [np.linalg.norm(c - self.state.center) / max(self.state.size, 1.0) for _, c, _ in cands]
            idx = int(np.argmin(d))
            if d[idx] > self.max_jump:
                return None
        p, c, s = cands[idx]
        if self.state is not None and not lost:
            # Tamaño suavizado: evita que un frame raro cambie la escala de seguimiento.
            s = 0.8 * self.state.size + 0.2 * s
        self.state = TrackState(c, s, t)
        return p
