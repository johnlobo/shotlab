"""Vídeo: inspección con ffprobe, normalización con FFmpeg y lectura de frames.

La normalización deja un vídeo con:
- fps constante (el nominal del original: 30, 60, 120, 240…), sin perder fps altos;
- la rotación aplicada a los píxeles (vertical u horizontal da igual después);
- SDR 8 bits yuv420p H.264, que cualquier navegador reproduce;
- lado largo limitado a `video.max_long_side`;
- audio AAC dentro del MP4 y una copia WAV mono aparte (sincronización en la fase 3).
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np

from shotlab.config import VideoConfig

log = logging.getLogger(__name__)

HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}


class VideoError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    rotation: int
    """Rotación de visualización en grados (múltiplo de 90, 0-359)."""
    r_frame_rate: float
    avg_frame_rate: float
    duration: float
    nb_frames: int | None
    codec: str
    pix_fmt: str
    color_transfer: str | None
    has_audio: bool
    creation_time: str | None
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def is_hdr(self) -> bool:
        return (self.color_transfer or "") in HDR_TRANSFERS

    @property
    def display_size(self) -> tuple[int, int]:
        """(ancho, alto) tal como se ve, tras aplicar la rotación."""
        if self.rotation in (90, 270):
            return self.height, self.width
        return self.width, self.height

    @property
    def is_vfr(self) -> bool:
        if not self.r_frame_rate or not self.avg_frame_rate:
            return False
        return abs(self.r_frame_rate - self.avg_frame_rate) / self.r_frame_rate > 0.01


def _require(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        raise VideoError(f"No se encuentra {tool}. Instala FFmpeg (apt install ffmpeg).")
    return path


def _rate(s: str | None) -> float:
    if not s or s in ("0/0", "N/A"):
        return 0.0
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _rotation_from_stream(stream: dict) -> int:
    rot = 0.0
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = float(sd["rotation"])
            break
    else:
        tag = (stream.get("tags") or {}).get("rotate")
        if tag is not None:
            # La etiqueta antigua 'rotate' va en sentido horario; displaymatrix, antihorario.
            rot = -float(tag)
    # Normalizamos a giro horario necesario para ver la imagen derecha.
    return int(round(-rot / 90.0)) * 90 % 360


def probe(path: str | Path) -> VideoInfo:
    _require("ffprobe")
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise VideoError(f"ffprobe falló con {path}: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    vstreams = [s for s in streams if s.get("codec_type") == "video"
                and not (s.get("disposition") or {}).get("attached_pic")]
    if not vstreams:
        raise VideoError(f"{path} no contiene pista de vídeo")
    v = vstreams[0]
    fmt = data.get("format", {})
    ftags = {k.lower(): str(val) for k, val in (fmt.get("tags") or {}).items()}
    duration = float(v.get("duration") or fmt.get("duration") or 0.0)
    nb = v.get("nb_frames")
    creation = (
        ftags.get("com.apple.quicktime.creationdate")
        or ftags.get("creation_time")
        or (v.get("tags") or {}).get("creation_time")
    )
    return VideoInfo(
        path=str(path),
        width=int(v["width"]),
        height=int(v["height"]),
        rotation=_rotation_from_stream(v),
        r_frame_rate=_rate(v.get("r_frame_rate")),
        avg_frame_rate=_rate(v.get("avg_frame_rate")),
        duration=duration,
        nb_frames=int(nb) if nb not in (None, "N/A") else None,
        codec=v.get("codec_name", "?"),
        pix_fmt=v.get("pix_fmt", "?"),
        color_transfer=v.get("color_transfer"),
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        creation_time=creation,
        tags=ftags,
    )


def choose_target_fps(info: VideoInfo, cfg: VideoConfig) -> float:
    """Fps constante de salida: el nominal del original, ajustado a un valor estándar.

    Se usa el fps medio (frames reales / duración). En vídeos VFR de móvil el
    r_frame_rate puede ser un máximo teórico que no refleja la grabación.
    """
    measured = info.avg_frame_rate or info.r_frame_rate
    if measured <= 0 and info.nb_frames and info.duration > 0:
        measured = info.nb_frames / info.duration
    if measured <= 0:
        raise VideoError("No se pudo determinar el fps del vídeo")
    best = min(cfg.standard_fps, key=lambda f: abs(f - measured))
    if abs(best - measured) / best <= cfg.fps_snap_tolerance:
        return float(best)
    return float(round(measured))


def target_size(info: VideoInfo, max_long_side: int) -> tuple[int, int]:
    w, h = info.display_size
    scale = min(1.0, max_long_side / max(w, h))
    tw = max(2, int(round(w * scale / 2)) * 2)
    th = max(2, int(round(h * scale / 2)) * 2)
    return tw, th


def build_video_filter(info: VideoInfo, cfg: VideoConfig) -> str:
    tw, th = target_size(info, cfg.max_long_side)
    filters: list[str] = []
    if info.is_hdr and cfg.tonemap_hdr:
        filters.append(
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv"
        )
    filters.append(f"scale={tw}:{th}:flags=area")
    filters.append("format=yuv420p")
    return ",".join(filters)


def normalize(src: str | Path, dst: str | Path, cfg: VideoConfig, info: VideoInfo | None = None) -> dict:
    """Normaliza `src` en `dst` (MP4). Devuelve los metadatos de la conversión."""
    _require("ffmpeg")
    info = info or probe(src)
    fps = choose_target_fps(info, cfg)
    vf = build_video_filter(info, cfg)
    fps_arg = str(Fraction(fps).limit_denominator(1001))
    gop = max(1, int(round(fps)))  # un keyframe por segundo: saltos rápidos en el visor
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", vf,
        "-fps_mode", "cfr", "-r", fps_arg,
        "-c:v", "libx264", "-preset", cfg.preset, "-crf", str(cfg.crf),
        "-g", str(gop), "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-metadata:s:v:0", "rotate=0",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(dst),
    ]
    log.info("Normalizando vídeo: %s", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise VideoError(f"FFmpeg falló normalizando {src}:\n{res.stderr.strip()}")
    out_info = probe(dst)
    warnings: list[str] = []
    if fps < cfg.min_reliable_fps:
        warnings.append(
            f"El vídeo es de {fps:g} fps (< {cfg.min_reliable_fps:g}): el instante del release "
            f"tiene una incertidumbre de ±{1000 / fps / 2:.0f} ms o más. Graba a 60, 120 o 240 fps."
        )
    if info.is_vfr:
        warnings.append(
            f"El original tenía fps variable (r={info.r_frame_rate:.2f}, medio={info.avg_frame_rate:.2f}); "
            f"se ha convertido a {fps:g} fps constante."
        )
    if info.is_hdr and not cfg.tonemap_hdr:
        warnings.append("Vídeo HDR convertido sin tone mapping: los colores pueden verse apagados.")
    return {
        "source": asdict(info),
        "normalized": {
            "path": str(dst),
            "fps": fps,
            "width": out_info.width,
            "height": out_info.height,
            "rotation_applied": info.rotation,
            "hdr_tonemapped": bool(info.is_hdr and cfg.tonemap_hdr),
            "nb_frames": out_info.nb_frames,
            "duration": out_info.duration,
            "has_audio": out_info.has_audio,
        },
        "warnings": warnings,
    }


def extract_audio(src: str | Path, dst: str | Path, sample_rate: int = 48000) -> bool:
    """Extrae la primera pista de audio a WAV mono. Devuelve False si no hay audio."""
    _require("ffmpeg")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        log.warning("No se pudo extraer audio de %s: %s", src, res.stderr.strip())
        return False
    return True


def frame_count(path: str | Path) -> int:
    info = probe(path)
    if info.nb_frames:
        return info.nb_frames
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def iter_frames(path: str | Path, indices: Iterable[int] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Recorre el vídeo en orden y devuelve (índice, frame BGR) para los índices pedidos.

    Lectura secuencial (grab sin decodificar a imagen los frames que no se piden):
    es exacta al frame, a diferencia del seek de OpenCV en H.264.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"OpenCV no puede abrir {path}")
    wanted = None if indices is None else sorted(set(int(i) for i in indices))
    try:
        if wanted is None:
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield i, frame
                i += 1
            return
        if not wanted:
            return
        pos = 0
        for target in wanted:
            while pos < target:
                if not cap.grab():
                    return
                pos += 1
            ok, frame = cap.read()
            if not ok:
                return
            yield pos, frame
            pos += 1
    finally:
        cap.release()


def subsample_step(fps: float, pose_fps: float) -> int:
    """Cada cuántos frames se calcula la pose para aproximarse a `pose_fps`."""
    if pose_fps <= 0 or pose_fps >= fps:
        return 1
    return max(1, int(math.floor(fps / pose_fps + 1e-6)))
