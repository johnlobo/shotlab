"""Parámetros y umbrales de ShotLab, todos en un único sitio.

Cualquier valor se puede sobreescribir desde el CLI:

    python -m shotlab analyze tiro.mov --player Ana --set phases.min_wrist_speed=3.5
    python -m shotlab analyze tiro.mov --player Ana --config mis_umbrales.toml

Las magnitudes de longitud van en "unidades de torso" (distancia media
hombros-caderas del propio jugador), para que las sesiones sean comparables
aunque el jugador crezca o cambie la distancia a la cámara. Los tiempos van en
segundos y las frecuencias en Hz, nunca en frames, para que los umbrales no
dependan del fps.
"""

from __future__ import annotations

import dataclasses
import tomllib
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class VideoConfig:
    max_long_side: int = 1080
    """Lado largo máximo del vídeo normalizado (px). La pose no gana precisión por encima."""
    standard_fps: tuple[float, ...] = (24, 25, 30, 48, 50, 60, 90, 100, 120, 240)
    """Fps nominales a los que se ajusta el fps medido si está a menos de fps_snap_tolerance."""
    fps_snap_tolerance: float = 0.05
    crf: int = 18
    preset: str = "veryfast"
    tonemap_hdr: bool = True
    """Convertir HDR (HLG/PQ de iPhone) a SDR. Si es False solo se convierte el formato de píxel."""
    audio_rate: int = 48000
    min_reliable_fps: float = 60.0
    """Por debajo de este fps se avisa de que el instante del release es impreciso."""


@dataclass
class PoseConfig:
    backend: str = "mediapipe"
    model: str = "heavy"
    """Variante del modelo MediaPipe: lite, full o heavy."""
    models_dir: str = "models"
    pose_fps: float = 60.0
    """Fps al que se calcula la pose en todo el vídeo. El release se afina después a fps completo."""
    num_poses: int = 3
    """Personas detectables por frame (para no confundir al tirador con quien recoge rebotes)."""
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    initial_target: str = "largest"
    """Cómo elegir al tirador al principio: largest (el más grande), center (el más centrado), left o right."""
    track_max_jump: float = 1.5
    """Salto máximo del centro del torso entre frames, en unidades de torso, para seguir siendo la misma persona."""
    track_reacquire_s: float = 1.0
    """Tras este tiempo sin ver al tirador se vuelve a elegir a la persona más grande."""
    refine_release: bool = True
    refine_before_s: float = 0.45
    refine_after_s: float = 0.35
    """Ventana alrededor del release grueso que se reprocesa a fps completo."""


@dataclass
class SignalConfig:
    min_confidence: float = 0.5
    """Puntos con visibilidad inferior se descartan (NaN)."""
    max_gap_s: float = 0.10
    """Huecos (oclusiones) de hasta esta duración se interpolan; los más largos quedan sin dato."""
    butter_order: int = 4
    cutoff_slow_hz: float = 6.0
    """Corte para tronco, caderas y piernas."""
    cutoff_fast_hz: float = 12.0
    """Corte para codos y muñecas (el release es rápido)."""
    max_cutoff_nyquist_frac: float = 0.4
    """La frecuencia de corte nunca supera esta fracción de Nyquist (fs/2)."""
    derivative_window_s: float = 0.05
    derivative_polyorder: int = 2


@dataclass
class MetricsConfig:
    hand: str = "auto"
    """auto, left o right."""
    view: str = "side"
    """side (lateral), front (frontal) o back (trasera, detrás del tirador). Los ángulos 2D solo son
    fiables en lateral."""
    height_cm: float | None = None
    """Altura del jugador en la fecha de la sesión. Opcional: solo añade valores aproximados en cm."""
    scale_window_s: float = 1.0
    """Ventana (s) de la mediana móvil del torso usada como escala por frame. Así las alturas y
    velocidades no dependen de que la cámara (en mano) se acerque o se aleje del jugador."""
    nose_to_ankle_height_frac: float = 0.87
    """Fracción de la estatura que hay entre nariz y tobillo (aprox. antropométrica) para pasar a cm."""
    hand_min_margin: float = 0.15
    """Margen mínimo entre lados para dar la detección de mano como fiable."""
    max_out_of_plane_deg: float = 45.0
    """Un ángulo articular solo se da como fiable si sus dos segmentos están a menos de este
    ángulo del plano de la imagen (escorzo). Se mide comparando la longitud proyectada de cada
    segmento (relativa al torso del mismo frame) con su longitud de referencia en el clip."""
    segment_ref_percentile: float = 90.0
    """Percentil de la longitud relativa de cada segmento en el clip que se toma como longitud real."""
    min_reliable_frac: float = 0.5
    """Fracción mínima de frames fiables en un intervalo para dar una métrica de ese intervalo."""
    shoulder_torso_frontal: float = 0.8
    """Anchura de hombros / longitud de torso vista de frente (referencia para estimar la vista)."""
    side_min_yaw_deg: float = 60.0
    """Giro mínimo respecto a la cámara para considerar la vista lateral."""
    front_max_yaw_deg: float = 30.0
    """Giro máximo respecto a la cámara para considerar la vista frontal (entre ambos: diagonal)."""


@dataclass
class PhaseConfig:
    min_wrist_speed: float = 3.0
    """Velocidad vertical mínima de la muñeca de tiro (torsos/s) para considerar un tiro."""
    min_wrist_above_shoulder: float = 0.3
    """La muñeca debe subir al menos esto por encima del hombro (torsos) cerca del pico."""
    above_shoulder_search_s: float = 0.35
    min_shot_separation_s: float = 1.5
    release_search_before_s: float = 0.15
    release_search_after_s: float = 0.30
    """Ventana de búsqueda del release alrededor del pico de velocidad de la muñeca."""
    release_elbow_vel_frac: float = 0.10
    """Release = primer frame tras el pico de extensión del codo en que su velocidad angular cae por debajo de esta fracción del pico."""
    release_wrist_vel_frac: float = 0.25
    """Si no se ve el codo: release = cuando la velocidad de subida de la muñeca cae por debajo de esta fracción del pico."""
    min_elbow_ext_speed: float = 150.0
    """Velocidad mínima de extensión del codo (grados/s) para usar el criterio del codo."""
    load_search_s: float = 1.2
    """Cuánto antes del release se busca el final de la carga (máxima flexión de rodilla)."""
    load_start_margin_deg: float = 5.0
    """Inicio de la carga: último frame con la rodilla a menos de este margen de su extensión previa."""
    min_knee_flexion_deg: float = 8.0
    """Flexión de rodilla mínima para considerar que hay carga con piernas."""
    follow_max_s: float = 1.0
    shot_pre_s: float = 1.5
    shot_post_s: float = 1.0
    min_valid_frac: float = 0.6
    """Fracción mínima de datos válidos en el tiro para no marcarlo como poco fiable."""


@dataclass
class ReferenceConfig:
    """Rangos ORIENTATIVOS para valorar el tiro (verde / ámbar / rojo en el visor).

    Son referencias generales de técnica de tiro, no normas: dependen de la edad, la
    distancia y el tipo de tiro. Ajústalos a cada jugador. Lo más útil suele ser la
    consistencia entre tiros y la evolución del propio jugador.
    Formato: (mínimo, máximo). Para la consistencia: (DE buena, DE aceptable).
    """

    elbow_at_release_deg: tuple[float, ...] = (160.0, 180.0)
    """Extensión del codo al soltar el balón: casi completa."""
    elbow_set_point_deg: tuple[float, ...] = (55.0, 100.0)
    """Flexión del codo en el punto de armado (set point), en torno a la "L"."""
    knee_flexion_deg: tuple[float, ...] = (25.0, 70.0)
    """Flexión de rodillas en la carga: suficiente para generar fuerza sin hundirse."""
    trunk_lean_at_release_deg: tuple[float, ...] = (-10.0, 15.0)
    """Tronco casi vertical al soltar (positivo = hacia delante)."""
    launch_angle_deg: tuple[float, ...] = (45.0, 58.0)
    """Ángulo de salida del balón sobre la horizontal (vista lateral)."""
    near_margin: float = 5.0
    """Margen (en las unidades de la métrica) para marcar en ámbar en lugar de rojo."""
    sd_elbow_at_release_deg: tuple[float, ...] = (4.0, 8.0)
    sd_elbow_set_point_deg: tuple[float, ...] = (5.0, 10.0)
    sd_knee_flexion_deg: tuple[float, ...] = (5.0, 10.0)
    sd_trunk_lean_at_release_deg: tuple[float, ...] = (4.0, 8.0)
    sd_release_height_rel_stature: tuple[float, ...] = (0.03, 0.06)
    sd_load_to_release_s: tuple[float, ...] = (0.06, 0.12)
    sd_rise_duration_s: tuple[float, ...] = (0.05, 0.10)
    sd_launch_angle_deg: tuple[float, ...] = (3.0, 6.0)
    sd_launch_speed_ms: tuple[float, ...] = (0.3, 0.6)
    min_shot_confidence: float = 0.5
    """Los tiros con menos confianza se muestran pero no cuentan en medias ni consistencia."""


@dataclass
class RenderConfig:
    enabled: bool = True
    """Generar overlay.mp4 (vídeo con esqueleto y fases)."""
    crf: int = 21
    preset: str = "veryfast"
    release_flash_s: float = 0.25
    """Duración del aviso visual de RELEASE en el vídeo."""


@dataclass
class BallConfig:
    enabled: bool = True
    """Detectar el balón (fase 2). Requiere ultralytics (pip install -e '.[ball]')."""
    model: str = "yolo11n.pt"
    """Modelo YOLO preentrenado (COCO). n es el más rápido en CPU; s/m no detectan mejor en las pruebas."""
    imgsz: int = 960
    conf: float = 0.15
    ball_fps: float = 60.0
    """Fps máximos a los que se busca el balón en cada ventana."""
    window_before_s: float = 0.25
    window_after_s: float = 1.8
    start_before_s: float = 0.20
    start_after_s: float = 0.15
    start_max_dist_torso: float = 1.5
    """El balón debe estar a menos de esto (torsos) de la muñeca de tiro en el release."""
    gate_torso: float = 1.0
    max_track_gap_s: float = 0.15
    fit_window_s: float = 0.45
    """Tramo tras el release usado para ajustar la parábola (vuelo libre)."""
    min_fit_points: int = 4
    release_from_ball: bool = True
    """Usar la separación balón-muñeca como instante del release cuando el balón se ve (más preciso que el codo)."""
    release_sep_radii: float = 2.0
    """El balón se considera fuera de la mano cuando su centro está a más de estos radios de la muñeca."""
    release_search_s: float = 0.25
    """El cruce debe estar a menos de esto del release estimado por el cuerpo."""
    made_tolerance: float = 0.85
    """Fracción del radio del aro dentro de la cual un cruce cuenta como dentro."""
    max_cross_gap_s: float = 0.25
    made_manual: tuple[float, ...] = ()
    """Resultado a mano por tiro, en orden: 1 = dentro, 0 = fuera, -1 = no se sabe."""
    auto_hoop: bool = True
    """Detectar el aro automáticamente (si no se marca a mano y está el modelo `hoop_model`)."""
    hoop_model: str = "ebard_yolov8n.onnx"
    """Modelo de aros (YOLOv8n de E-BARD, CC-BY-4.0, en ONNX) dentro de models/."""
    hoop_imgsz: int = 704
    hoop_conf: float = 0.05
    """Umbral bajo a propósito: la consistencia temporal filtra los falsos positivos."""
    hoop_fps: float = 10.0
    """Fotogramas por segundo en los que se busca el aro en la ventana de cada tiro."""
    hoop_min_frames: int = 3
    hoop_max_jump_w: float = 1.5
    """Salto máximo (en anchos de aro) respecto a la mediana móvil para no descartar una detección."""
    scan_baskets: bool = True
    """Buscar canastas (balón que atraviesa el aro) en todo el vídeo, aunque no se detecte el tiro."""
    hoop_ball_max_jump: float = 1.5
    """Salto máximo del balón entre fotogramas (en diámetros de aro por cada 1/30 s)."""
    hoop_event_gap_s: float = 1.0
    """Separación mínima entre dos canastas/fallos detectados."""
    basket_link_s: float = 2.5
    """Una canasta se asocia al tiro cuyo release está como mucho esto antes."""
    hoop_rim_y_frac: float = 0.12
    hoop_rim_w_frac: float = 0.9
    hoop: tuple[float, ...] = ()
    """Aro marcado a mano: x, y (centro) y diámetro en píxeles del vídeo normalizado. Vacío = sin aro."""
    hoop_marks: tuple[float, ...] = ()
    """Aro marcado en la web, en grupos de 4: t, x, y, diámetro. Cada tiro usa la marca más cercana en el
    tiempo, así que vale aunque la cámara se mueva entre tiros."""
    made_marks: tuple[float, ...] = ()
    """Resultado marcado en la web, en pares: t del release, 1 = dentro / 0 = fuera."""
    made_mark_max_s: float = 1.5
    """Distancia máxima entre una marca de resultado y el release del tiro al que se aplica."""


@dataclass
class SyncConfig:
    """Fase 3: sincronización de varias cámaras."""

    env_rate: float = 1000.0
    """Muestras/s de la envolvente de ataques del audio (1 kHz = 1 ms de resolución)."""
    highpass_hz: float = 400.0
    """Filtro paso alto antes de la envolvente: quita ruido grave (viento, tráfico)."""
    search_window_s: float = 20.0
    """Primero se busca la palmada en estos primeros segundos de cada audio."""
    max_lag_s: float = 30.0
    """Desfase máximo entre cámaras (lo que tardaste en pulsar grabar en cada móvil)."""
    peak_exclusion_s: float = 0.05
    min_confidence: float = 1.5
    """Pico de correlación / segundo pico mínimo para fiarse del audio."""
    slow_rate: float = 200.0
    """Muestras/s de la envolvente lenta, para sonidos sostenidos (silbato, grito, bocina)."""
    slow_window_s: float = 0.08
    """Ventana de la envolvente lenta: más larga que el trino de un silbato (20-45 Hz)."""
    slow_peak_exclusion_s: float = 0.25
    min_similarity: float = 0.85
    """Parecido espectral mínimo (0-1) del sonido alineado en las dos cámaras. La envolvente lenta
    alinea cualquier par de ruidos fuertes; esto comprueba que sean el mismo. Calibrado con audio
    sintético: mismo silbato >= 0,93; silbatos distintos <= 0,78."""
    refine_with_releases: bool = True
    release_tolerance_s: float = 0.25
    min_release_pairs: int = 2
    max_release_correction_s: float = 0.12
    """Corrección máxima que pueden aplicar los releases sobre el desfase del audio."""
    combined_video: bool = True
    combined_size: int = 720
    """Alto (cámaras verticales, lado a lado) o ancho (horizontales, una encima de otra) de cada cámara."""
    combined_fps_max: float = 60.0


@dataclass
class CoachConfig:
    """Fase 5: feedback accionable. Todo es orientativo, no un diagnóstico."""

    enabled: bool = True
    drills_path: str = "data/drills.json"
    min_shots: int = 3
    """Con menos tiros válidos no se afirma ningún fallo."""
    large_series: int = 10
    min_frac_large: float = 0.4
    """Con series de `large_series` tiros o más, el fallo debe afectar al menos a esta fracción (4 de cada 10)."""
    min_frac_small: float = 0.5
    """Con series más cortas, al menos a la mitad."""
    z_threshold: float = 1.5
    """Desviaciones (robustas, del propio jugador) que debe separarse un tiro de su línea base."""
    baseline_min_shots: int = 4
    """Tiros mínimos en sesiones anteriores para usar el historial como línea base."""
    baseline_sessions: int = 6
    """Sesiones anteriores (las más recientes) que forman la línea base."""
    baseline_prefer_made: bool = True
    """Si hay resultado, la línea base sale de los tiros acertados."""
    max_priorities: int = 2
    min_reliability: float = 0.75
    """Por debajo, la prioridad se presenta como orientativa (fiabilidad baja)."""
    structural_rules: bool = True
    """Signos físicos que no dependen de la línea base (detectan fallos presentes en todos los tiros)."""
    timing_lag_s: float = 0.05
    """Patrón de timing: la muñeca empieza a subir más de esto después de que las rodillas empiecen a estirarse…"""
    timing_knee_drive_max: float = 0.2
    """…y en el release queda menos de esta fracción del empuje de rodillas."""
    behind_head_torso: float = 0.15
    """Patrón: muñeca más de esto (torsos) por detrás de la línea de la nariz durante la subida."""
    child_height_cm: float = 160.0
    """Por debajo de esta estatura, un tiro corto puede ser falta de fuerza: se añade una nota de cautela."""
    routine_min: float = 10.0
    max_drills: int = 3


@dataclass
class ClipsConfig:
    enabled: bool = True
    """Tras analizar un vídeo con varios tiros, cortar y analizar un clip por tiro."""
    pad_s: float = 5.0
    """Segundos antes del inicio y después del final de cada tiro (sin solaparse con el vecino)."""
    min_confidence: float = 0.0
    """Solo se cortan los tiros con al menos esta confianza (0 = todos)."""
    min_shots: int = 2
    """Con menos tiros no se generan clips (el vídeo ya es el clip)."""


@dataclass
class StorageConfig:
    enabled: bool = True
    """Volcar cada sesión analizada a SQLite al terminar (si falla, el análisis no se pierde)."""
    db_path: str = "data/shotlab.db"


@dataclass
class Config:
    video: VideoConfig = field(default_factory=VideoConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    signals: SignalConfig = field(default_factory=SignalConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    phases: PhaseConfig = field(default_factory=PhaseConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    ball: BallConfig = field(default_factory=BallConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    coach: CoachConfig = field(default_factory=CoachConfig)
    clips: ClipsConfig = field(default_factory=ClipsConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _coerce(value: Any, tp: Any) -> Any:
    """Convierte un valor (normalmente texto del CLI) al tipo del campo."""
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is typing.Union or (origin is not None and type(None) in args):
        if value is None or (isinstance(value, str) and value.lower() in ("none", "null", "")):
            return None
        non_none = [a for a in args if a is not type(None)]
        return _coerce(value, non_none[0])
    if tp is bool:
        if isinstance(value, bool):
            return value
        s = str(value).lower()
        if s in ("1", "true", "yes", "si", "sí", "on"):
            return True
        if s in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"valor booleano no válido: {value!r}")
    if origin is tuple:
        if isinstance(value, str) and value.strip().lower() in ("", "none", "null"):
            return ()
        items = value if isinstance(value, (list, tuple)) else str(value).split(",")
        return tuple(_coerce(v, args[0]) for v in items)
    if tp in (int, float, str):
        return tp(value)
    return value


def set_value(cfg: Config, key: str, value: Any) -> None:
    """Asigna `seccion.campo = valor` con conversión de tipo y validación del nombre."""
    if "." not in key:
        raise KeyError(f"usa seccion.campo (p. ej. phases.min_wrist_speed), no {key!r}")
    section_name, field_name = key.split(".", 1)
    section = getattr(cfg, section_name, None)
    if section is None or not dataclasses.is_dataclass(section):
        raise KeyError(f"sección desconocida: {section_name!r}")
    hints = typing.get_type_hints(type(section))
    if field_name not in hints:
        valid = ", ".join(hints)
        raise KeyError(f"campo desconocido {key!r}. Campos de {section_name}: {valid}")
    setattr(section, field_name, _coerce(value, hints[field_name]))


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override sin '=': {item!r} (formato seccion.campo=valor)")
        key, value = item.split("=", 1)
        set_value(cfg, key.strip(), value.strip())
    return cfg


def load_toml(cfg: Config, path: str | Path) -> Config:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for section_name, values in data.items():
        if not isinstance(values, dict):
            raise ValueError(f"en {path}: [{section_name}] debe ser una tabla")
        for k, v in values.items():
            set_value(cfg, f"{section_name}.{k}", v)
    return cfg


def to_toml(cfg: Config) -> str:
    """Volcado legible de la configuración (sirve como plantilla para --config)."""
    lines: list[str] = []
    for section_name, values in cfg.to_dict().items():
        lines.append(f"[{section_name}]")
        for k, v in values.items():
            if v is None:
                lines.append(f"# {k} =  (sin valor)")
            elif isinstance(v, bool):
                lines.append(f"{k} = {'true' if v else 'false'}")
            elif isinstance(v, str):
                lines.append(f'{k} = "{v}"')
            elif isinstance(v, (list, tuple)):
                lines.append(f"{k} = [{', '.join(str(x) for x in v)}]")
            else:
                lines.append(f"{k} = {v}")
        lines.append("")
    return "\n".join(lines)
