"""Fase 5: fallos de técnica detectables y cómo se miden.

Cada fallo indica las métricas que lo detectan (`signals`), en qué sentido una
métrica empeora (`direction`: +1 si un valor MAYOR es peor, -1 si un valor MENOR
es peor), de qué vista depende para ser fiable y por qué importa. La detección
(`coach.py`) compara siempre con la propia línea base del jugador, no con rangos
ideales universales.

Todo el texto es orientativo: no es un diagnóstico.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Signal:
    key: str
    """Clave de la métrica por tiro (en `metrics` del informe)."""
    label: str
    unit: str
    direction: int
    """+1: un valor mayor es peor; -1: un valor menor es peor."""
    min_delta: float
    """Diferencia mínima con la línea base para que cuente (además del umbral en desviaciones)."""
    nd: int = 2


@dataclass(frozen=True)
class Fault:
    id: str
    name: str
    why: str
    signals: tuple[Signal, ...]
    impact: float
    """Peso para ordenar prioridades (1 = el más importante)."""
    views: tuple[str, ...] = ("side",)
    """Vistas en las que la medida es fiable; en las demás el fallo es orientativo."""
    always_orientative: bool = False
    """Fallos que nunca se afirman con seguridad con pose 2D (p. ej. mano guía)."""
    keywords: tuple[str, ...] = ()
    """Palabras clave para buscar ejercicios candidatos en el material de partida."""
    tags: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)


FAULTS: tuple[Fault, ...] = (
    Fault(
        id="timing_potencia",
        name="Desconexión piernas-brazos (tiro corto)",
        why=("Si las piernas terminan de empujar antes de que el balón suba, su energía no llega al balón: "
             "el brazo tiene que compensar y el tiro se queda corto o se fuerza."),
        signals=(
            Signal("coach_wrist_rise_lag_s", "Retraso de la subida de la muñeca respecto a las piernas", "s", +1,
                   0.06, 2),
            Signal("coach_knee_drive_at_release", "Empuje de rodillas que queda en el release", "", -1, 0.15, 2),
        ),
        impact=1.0,
        keywords=("corto", "potencia", "fuerza", "piernas", "ritmo", "fluid", "secuencia", "sincron", "dip",
                  "load", "drive", "un solo movimiento", "one motion", "energía"),
        tags=("piernas y potencia", "ritmo y fluidez", "mecánica de tiro"),
    ),
    Fault(
        id="arco_plano",
        name="Tiro plano (poco arco)",
        why=("Con poco arco el balón entra con un ángulo bajo y el aro 'se hace más pequeño': cualquier error "
             "de distancia acaba en el hierro."),
        signals=(
            Signal("launch_angle_deg", "Ángulo de salida del balón", "°", -1, 3.0, 0),
            Signal("trunk_lean_at_release_deg", "Inclinación del tronco en el release", "°", +1, 5.0, 0),
        ),
        impact=0.8,
        keywords=("arco", "high arc", "parábola", "alto", "elevación", "vertical", "hacia arriba"),
        tags=("mecánica de tiro",),
    ),
    Fault(
        id="balon_lejos_cuerpo",
        name="Balón lejos del cuerpo o por detrás de la cabeza",
        why=("Si el balón sube separado del torso o se lleva por detrás de la cabeza, el recorrido es más "
             "largo e irregular y la dirección cambia de un tiro a otro."),
        signals=(
            Signal("coach_wrist_forward_max_torso", "Separación máxima muñeca-hombros en la subida", "torsos", +1,
                   0.15, 2),
            Signal("coach_wrist_behind_head_torso", "Muñeca por detrás de la cabeza", "torsos", +1, 0.10, 2),
        ),
        impact=0.7,
        keywords=("pegado", "torso", "cuerpo", "detrás de la cabeza", "set point", "armado", "frame", "bolsillo",
                  "pocket"),
        tags=("mecánica de tiro",),
    ),
    Fault(
        id="equilibrio_caida",
        name="Desequilibrio al caer",
        why=("Caer adelantado, atrasado o desplazado indica que el cuerpo no sube recto: el tiro cambia de "
             "fuerza y dirección sin querer."),
        signals=(
            Signal("coach_landing_drift_torso", "Desplazamiento horizontal entre el inicio y el final del tiro",
                   "torsos", +1, 0.20, 2),
        ),
        impact=0.6,
        keywords=("equilibrio", "aterriza", "caída", "una pierna", "balance", "recto", "estable"),
        tags=("equilibrio",),
    ),
    Fault(
        id="codo_alineacion",
        name="Codo abierto o mal alineado",
        why=("Si el codo se abre hacia fuera, el balón sale empujado de lado y la dirección depende de "
             "compensar con la muñeca."),
        signals=(
            Signal("coach_elbow_out_torso", "Separación lateral codo-muñeca en el armado", "torsos", +1, 0.10, 2),
            Signal("elbow_set_point_deg", "Codo en el set point", "°", +1, 10.0, 0),
        ),
        impact=0.6,
        views=("front",),
        keywords=("codo", "alineación", "alinea", "elbow", "una mano", "one hand", "form"),
        tags=("colocación de manos", "mecánica de tiro"),
    ),
    Fault(
        id="desvio_lateral",
        name="Desvío lateral (posible mano guía)",
        why=("Si el balón se va sistemáticamente a un lado, una causa frecuente es que la mano guía empuja. "
             "Los dedos no se ven con pose 2D: es una pista, no una certeza."),
        signals=(
            Signal("coach_lateral_miss_diam", "Desvío lateral del balón respecto al aro", "diámetros", +1, 0.15, 2),
        ),
        impact=0.5,
        views=("front", "back"),
        always_orientative=True,
        keywords=("mano guía", "guía", "guide hand", "pulgar", "dirección", "índice", "mano débil"),
        tags=("colocación de manos",),
    ),
)

FAULT_BY_ID = {f.id: f for f in FAULTS}
