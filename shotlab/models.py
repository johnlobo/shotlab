"""Modelos de datos compartidos entre módulos (y, en el futuro, con la base de datos y la web).

Los campos marcados como "fase 2/3" existen ya para que añadir balón, aro o
varias cámaras no cambie el formato de salida, solo lo complete.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Event:
    """Instante de un evento del tiro. `t` puede tener precisión sub-frame."""

    frame: int
    """Índice en el vídeo normalizado a fps completo."""
    t: float
    method: str = ""


@dataclass
class Shot:
    index: int
    start: Event
    """Inicio de la carga."""
    load_end: Event
    """Fin de la carga = máxima flexión de rodilla (o punto más bajo del balón si no hay piernas)."""
    release: Event
    end: Event
    """Fin del follow-through."""
    wrist_peak: Event
    """Pico de velocidad vertical de la muñeca de tiro."""
    dip: Event | None = None
    """Punto más bajo de la muñeca antes de subir (dip del balón)."""
    confidence: float = 1.0
    warnings: list[str] = field(default_factory=list)
    release_refined: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)
    view_estimate: dict[str, Any] = field(default_factory=dict)
    """Vista estimada durante el tiro (side/diagonal/front) y giro del jugador respecto a la cámara."""
    # --- Fase 2 (balón y aro) ---
    launch_angle_deg: float | None = None
    made: bool | None = None
    made_source: str | None = None
    """auto (aro marcado), manual (--made) o None."""
    ball: dict[str, Any] = field(default_factory=dict)
    """Seguimiento del balón: trayectoria ajustada, puntos y motivo del resultado."""
    # --- Fase 3 (varias cámaras) ---
    camera: str = "cam1"
    guided: bool = False
    """True si esta cámara no lo detectó y sus tiempos vienen de otra cámara sincronizada."""
    sync_offset_s: float | None = None

    @property
    def phases(self) -> dict[str, tuple[float, float]]:
        """Fases como intervalos de tiempo (s)."""
        return {
            "carga": (self.start.t, self.load_end.t),
            "subida": (self.load_end.t, self.release.t),
            "follow_through": (self.release.t, self.end.t),
        }

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["phases"] = {k: {"start": a, "end": b, "duration": b - a} for k, (a, b) in self.phases.items()}
        return d
