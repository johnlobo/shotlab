"""Fase 3: varias cámaras grabando a la vez. Sincronización y combinación de resultados.

Cada cámara se analiza en 2D por separado (una sesión por cámara). Después:

1. Sincronización por audio: correlación cruzada de la "envolvente de ataques" de
   cada audio (energía en altas frecuencias, derivada positiva) muestreada a
   `sync.env_rate` Hz. La palmada inicial (y los botes del balón) son ataques
   bruscos que se ven igual en todos los micrófonos aunque cambien ganancia y
   ruido. Primero se busca en los primeros `search_window_s` segundos (palmada);
   si la confianza es baja, en el audio completo. Un silbato no es un ataque seco y su
   trino confunde a esa envolvente: si lo anterior falla, se alinea con una envolvente
   lenta y se comprueba con el espectro que el sonido es el mismo en las dos cámaras.
2. Ajuste fino con los releases: se emparejan los tiros de las dos cámaras y el
   desfase se corrige con la mediana de las diferencias de release (absorbe el
   retraso audio-vídeo de cada móvil). Si no hay audio útil, se sincroniza solo
   con los releases.

Convenio: `offset_s[c]` es lo que hay que SUMAR a un instante de la cámara `c`
para pasarlo a la línea de tiempo de la cámara de referencia:
    t_referencia = t_c + offset_s[c]
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, correlate, sosfiltfilt, stft

from shotlab.config import Config, SyncConfig

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------------------


def load_audio(path: str | Path) -> tuple[int, np.ndarray]:
    sr, x = wavfile.read(str(path))
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    peak = np.max(np.abs(x)) if x.size else 0.0
    return sr, (x / peak if peak > 0 else x)


def onset_envelope(x: np.ndarray, sr: int, cfg: SyncConfig) -> np.ndarray:
    """Envolvente de ataques a `cfg.env_rate` Hz, normalizada (media 0, desviación 1)."""
    if x.size == 0:
        return np.zeros(0)
    sos = butter(4, cfg.highpass_hz, btype="high", fs=sr, output="sos")
    y = sosfiltfilt(sos, x)
    hop = max(1, int(round(sr / cfg.env_rate)))
    n = len(y) // hop
    if n < 3:
        return np.zeros(0)
    e = np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1))
    e = np.log1p(e / (np.median(e) + 1e-9))  # comprime: una palmada fuerte no debe ahogar el resto
    d = np.diff(e, prepend=e[0])
    d[d < 0] = 0.0  # solo subidas de energía (ataques)
    sd = d.std()
    return (d - d.mean()) / sd if sd > 0 else d


@dataclass
class AudioSync:
    offset_s: float | None
    confidence: float
    """Altura del pico frente al segundo mejor pico (≥ 1.5 suele ser fiable)."""
    window: str
    """palmada (inicio), completo o sostenido (silbato)."""
    clap_ref_s: float | None = None
    clap_cam_s: float | None = None
    similarity: float | None = None
    """Parecido espectral del sonido alineado (solo en el método sostenido)."""


def _xcorr_offset(env_ref: np.ndarray, env_cam: np.ndarray, rate: float, max_lag_s: float,
                  exclusion_s: float) -> tuple[float | None, float]:
    """Desfase que alinea env_cam con env_ref (t_ref = t_cam + offset) y su confianza."""
    if env_ref.size < 10 or env_cam.size < 10:
        return None, 0.0
    c = correlate(env_ref, env_cam, mode="full", method="fft")
    lags = np.arange(-(env_cam.size - 1), env_ref.size)
    max_lag = int(round(max_lag_s * rate))
    m = np.abs(lags) <= max_lag
    c, lags = c[m], lags[m]
    i = int(np.argmax(c))
    best = c[i]
    excl = int(round(exclusion_s * rate))
    others = c.copy()
    others[max(0, i - excl): i + excl + 1] = -np.inf
    second = np.max(others) if np.isfinite(others).any() else 0.0
    conf = float(best / second) if second > 0 else float("inf") if best > 0 else 0.0
    # Interpolación parabólica del pico: precisión sub-muestra
    frac = 0.0
    if 0 < i < len(c) - 1:
        a, b, d = c[i - 1], c[i], c[i + 1]
        den = a - 2 * b + d
        if den != 0:
            frac = 0.5 * (a - d) / den
    return float((lags[i] + frac) / rate), conf


def slow_envelope(x: np.ndarray, sr: int, cfg: SyncConfig) -> np.ndarray:
    """Entradas de sonidos sostenidos a `cfg.slow_rate` Hz: cuánto sube el nivel de una ventana a la siguiente."""
    hop, w = max(1, int(round(sr / cfg.slow_rate))), max(2, int(round(cfg.slow_window_s * cfg.slow_rate)))
    n = len(x) // hop
    if n < 3 * w:
        return np.zeros(0)
    y = sosfiltfilt(butter(4, cfg.highpass_hz, btype="high", fs=sr, output="sos"), x)
    power = np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1)
    level = 0.5 * np.log(np.convolve(power, np.ones(w) / w, "same") + 1e-12)
    level = np.maximum(level - np.median(level), 0.0)
    h = w // 2
    d = np.zeros(n)
    d[h: n - h] = np.maximum(level[2 * h:] - level[: n - 2 * h], 0.0)
    sd = d.std()
    return (d - d.mean()) / sd if sd > 0 else d


SPEC_HOP_S = 0.01


def _spectrogram(x: np.ndarray, sr: int) -> np.ndarray:
    """Espectrograma logarítmico (0,5-7 kHz, cada 10 ms) por encima del ruido de fondo de cada banda."""
    hop = int(round(SPEC_HOP_S * sr))
    f, _, z = stft(x, sr, nperseg=int(0.032 * sr), noverlap=int(0.032 * sr) - hop, boundary=None, padded=False)
    p = np.log(np.abs(z[(f >= 500) & (f <= 7000)]) ** 2 + 1e-12)
    return np.maximum(p - np.median(p, axis=1, keepdims=True) - 2.0, 0.0)


def _similarity(spec_a: np.ndarray, spec_b: np.ndarray, t_a: float, offset: float) -> float:
    """Parecido (coseno, 0-1) del sonido que empieza en t_a con lo que se oye en b en ese instante."""
    ia = np.arange(int((t_a - 0.1) / SPEC_HOP_S), int((t_a + 0.7) / SPEC_HOP_S))
    best = 0.0
    for shift in range(-3, 4):
        ib = ia - int(round(offset / SPEC_HOP_S)) + shift
        ok = (ia >= 0) & (ia < spec_a.shape[1]) & (ib >= 0) & (ib < spec_b.shape[1])
        if ok.sum() < len(ia) // 2:
            continue
        u, v = spec_a[:, ia[ok]], spec_b[:, ib[ok]]
        norm = float(np.linalg.norm(u) * np.linalg.norm(v))
        if norm > 0:
            best = max(best, float((u * v).sum()) / norm)
    return best


def sustained_offset(xr: np.ndarray, sr_r: int, xc: np.ndarray, sr_c: int,
                     cfg: SyncConfig) -> tuple[float | None, float, float]:
    """Desfase por un sonido sostenido (silbato). Devuelve (desfase, confianza, parecido)."""
    er, ec = slow_envelope(xr, sr_r, cfg), slow_envelope(xc, sr_c, cfg)
    off, conf = _xcorr_offset(er, ec, cfg.slow_rate, cfg.max_lag_s, cfg.slow_peak_exclusion_s)
    if off is None or conf < cfg.min_confidence:
        return None, conf, 0.0
    sr_spec, sc_spec = _spectrogram(xr, sr_r), _spectrogram(xc, sr_c)
    # En los dos sentidos: el sonido más fuerte de cada cámara tiene que oírse también en la otra
    sim = min(_similarity(sr_spec, sc_spec, float(np.argmax(er)) / cfg.slow_rate, off),
              _similarity(sc_spec, sr_spec, float(np.argmax(ec)) / cfg.slow_rate, -off))
    return (off if sim >= cfg.min_similarity else None), conf, sim


def audio_offset(ref_wav: str | Path, cam_wav: str | Path, cfg: SyncConfig) -> AudioSync:
    """Desfase por audio entre dos cámaras: palmada inicial, todo el audio y, por último, silbato."""
    sr_r, xr = load_audio(ref_wav)
    sr_c, xc = load_audio(cam_wav)
    er, ec = onset_envelope(xr, sr_r, cfg), onset_envelope(xc, sr_c, cfg)
    if er.size == 0 or ec.size == 0:
        return AudioSync(None, 0.0, "sin_audio")
    w = int(round(cfg.search_window_s * cfg.env_rate))
    off, conf = _xcorr_offset(er[:w], ec[:w], cfg.env_rate, cfg.max_lag_s, cfg.peak_exclusion_s)
    window = "palmada"
    if off is None or conf < cfg.min_confidence:
        off2, conf2 = _xcorr_offset(er, ec, cfg.env_rate, cfg.max_lag_s, cfg.peak_exclusion_s)
        if off2 is not None and conf2 > conf:
            off, conf, window = off2, conf2, "completo"
    clap_r = float(np.argmax(er[:w]) / cfg.env_rate) if er[:w].size else None
    clap_c = float(np.argmax(ec[:w]) / cfg.env_rate) if ec[:w].size else None
    if off is None or conf < cfg.min_confidence:
        off3, conf3, sim = sustained_offset(xr, sr_r, xc, sr_c, cfg)
        if off3 is not None:
            return AudioSync(off3, conf3, "sostenido", clap_r, clap_c, round(sim, 3))
    return AudioSync(off, conf, window, clap_r, clap_c)


# ---------------------------------------------------------------------------------------
# Releases
# ---------------------------------------------------------------------------------------


def match_releases(ref: list[float], cam: list[float], offset: float, tol: float) -> list[tuple[int, int, float]]:
    """Empareja releases (índices) por cercanía tras aplicar el desfase. Devuelve (i_ref, j_cam, diferencia)."""
    pairs = []
    used: set[int] = set()
    for i, tr in enumerate(ref):
        best, bj = None, None
        for j, tc in enumerate(cam):
            if j in used:
                continue
            d = (tc + offset) - tr
            if abs(d) <= tol and (best is None or abs(d) < abs(best)):
                best, bj = d, j
        if bj is not None:
            used.add(bj)
            pairs.append((i, bj, float(best)))
    return pairs


def releases_only_offset(ref: list[float], cam: list[float], cfg: SyncConfig) -> tuple[float | None, int]:
    """Desfase que maximiza los releases emparejados (sin audio). Devuelve (desfase, nº de parejas)."""
    cands = [tr - tc for tr in ref for tc in cam if abs(tr - tc) <= cfg.max_lag_s]
    best_off, best_n = None, 0
    for c in cands:
        pairs = match_releases(ref, cam, c, cfg.release_tolerance_s)
        if len(pairs) > best_n:
            best_n = len(pairs)
            best_off = c + float(np.median([-d for _, _, d in pairs])) if pairs else c
    return (best_off, best_n) if best_n >= cfg.min_release_pairs else (None, best_n)


def refine_with_releases(ref: list[float], cam: list[float], offset: float,
                         cfg: SyncConfig) -> tuple[float, list[tuple[int, int, float]], str | None]:
    """Corrige el desfase de audio con la mediana de las diferencias de release."""
    pairs = match_releases(ref, cam, offset, cfg.release_tolerance_s)
    if len(pairs) < cfg.min_release_pairs:
        return offset, pairs, None
    corr = -float(np.median([d for _, _, d in pairs]))
    if abs(corr) > cfg.max_release_correction_s:
        return offset, pairs, (f"los releases sugieren corregir {1000 * corr:+.0f} ms, más de lo permitido "
                               f"({1000 * cfg.max_release_correction_s:.0f} ms): se mantiene el desfase del audio")
    new = offset + corr
    return new, match_releases(ref, cam, new, cfg.release_tolerance_s), None


# ---------------------------------------------------------------------------------------
# Sesiones
# ---------------------------------------------------------------------------------------


@dataclass
class CameraSync:
    session: str
    camera: str
    view: str | None
    offset_s: float
    method: str
    audio: dict[str, Any] | None = None
    synced: bool = True
    """False si no hubo forma de sincronizarla: su desfase (0) no significa nada."""
    release_pairs: list[list[float]] = field(default_factory=list)
    release_residual_ms: float | None = None
    warnings: list[str] = field(default_factory=list)


def _read(d: Path, name: str) -> dict:
    return json.loads((d / name).read_text(encoding="utf-8"))


def _releases(report: dict) -> list[float]:
    """Releases vistos por la propia cámara. Los guiados copian el desfase: no sirven para calcularlo."""
    return [s["release"]["t"] for s in report.get("shots", []) if not s.get("guided")]


def guide_missing_shots(dirs: list[Path], syncs: list[CameraSync], reference: int, cfg: Config) -> None:
    """Reanaliza las cámaras que se perdieron tiros de la referencia, dándoles sus tiempos."""
    from shotlab.pipeline import AnalysisError, reanalyze_session, say

    ref_shots = _read(dirs[reference], "report.json").get("shots", [])
    for k, (d, c) in enumerate(zip(dirs, syncs)):
        if k == reference or not c.synced or not (d / "keypoints_raw.parquet").is_file():
            continue
        paired = {int(i) for i, _, _ in c.release_pairs}
        missing = [{e: s[e]["t"] - c.offset_s for e in ("start", "load_end", "release", "end")}
                   for i, s in enumerate(ref_shots) if i not in paired and not s.get("guided")]
        if missing:
            say(f"\n===== {len(missing)} tiro(s) que la cámara {c.camera} no detectó")
            try:
                reanalyze_session(d, [f"storage.db_path={cfg.storage.db_path}",
                                      f"storage.enabled={str(cfg.storage.enabled).lower()}"], expected_shots=missing)
            except (AnalysisError, RuntimeError, ValueError) as e:
                say(f"  ⚠ No se pudieron buscar: {e}")
        # Parejas definitivas, contando los guiados; el residuo sigue midiéndose solo con los propios
        pairs = match_releases([s["release"]["t"] for s in ref_shots],
                               [s["release"]["t"] for s in _read(d, "report.json").get("shots", [])],
                               c.offset_s, cfg.sync.release_tolerance_s)
        c.release_pairs = [[i, j, round(dd * 1000, 1)] for i, j, dd in pairs]


def compute_sync(dirs: list[Path], cfg: SyncConfig, reference: int = 0) -> list[CameraSync]:
    ref_dir = dirs[reference]
    ref_rep = _read(ref_dir, "report.json")
    ref_rel = _releases(ref_rep)
    out = []
    for k, d in enumerate(dirs):
        rep = _read(d, "report.json")
        ses = rep.get("session", {})
        view = (rep.get("view_estimate") or {}).get("view")
        if k == reference:
            out.append(CameraSync(d.name, ses.get("camera", f"cam{k + 1}"), view, 0.0, "referencia"))
            continue
        cs = CameraSync(d.name, ses.get("camera", f"cam{k + 1}"), view, 0.0, "ninguno")
        cam_rel = _releases(rep)
        a = None
        if (ref_dir / "audio.wav").is_file() and (d / "audio.wav").is_file():
            a = audio_offset(ref_dir / "audio.wav", d / "audio.wav", cfg)
            cs.audio = asdict(a)
        if a is not None and a.offset_s is not None and a.confidence >= cfg.min_confidence:
            cs.offset_s, cs.method = a.offset_s, f"audio_{a.window}"
            new, pairs, warn = refine_with_releases(ref_rel, cam_rel, a.offset_s, cfg)
            if warn:
                cs.warnings.append(warn)
            elif len(pairs) >= cfg.min_release_pairs and cfg.refine_with_releases:
                cs.offset_s, cs.method = new, cs.method + "+releases"
        else:
            if a is not None:
                cs.warnings.append(f"audio poco fiable (confianza {a.confidence:.2f}): ¿se oye la misma palmada o silbato en los dos vídeos?")
            off, n = releases_only_offset(ref_rel, cam_rel, cfg)
            if off is not None:
                cs.offset_s, cs.method = off, "releases"
            else:
                cs.synced = False
                cs.warnings.append("no se pudo sincronizar: sin un sonido común claro ni tiros suficientes en común")
                out.append(cs)
                continue
        pairs = match_releases(ref_rel, cam_rel, cs.offset_s, cfg.release_tolerance_s)
        cs.release_pairs = [[i, j, round(dd * 1000, 1)] for i, j, dd in pairs]
        if pairs:
            cs.release_residual_ms = round(float(np.median(np.abs([dd for _, _, dd in pairs]))) * 1000, 1)
        out.append(cs)
    return out


# ---------------------------------------------------------------------------------------
# Informe combinado
# ---------------------------------------------------------------------------------------

ANGLE_KEYS_SIDE = {"elbow_at_release_deg", "elbow_set_point_deg", "elbow_at_load_deg", "knee_flexion_deg",
                   "knee_min_deg", "hip_at_load_deg", "hip_at_release_deg", "trunk_lean_at_release_deg",
                   "launch_angle_deg", "launch_speed_ms"}
VIEW_RANK = {"side": 0, "diagonal": 1, "front": 2, "back": 2, None: 3}


def _source_rank(key: str, shot: dict, fps: float) -> tuple:
    """Menor = mejor cámara para esta métrica en este tiro."""
    view = (shot.get("view_estimate") or {}).get("view")
    st = (shot.get("assessment") or {}).get(key)
    measured = (shot.get("metrics") or {}).get(key) is not None
    unreliable = st in ("na", "approx")
    if key in ANGLE_KEYS_SIDE:
        return (not measured, VIEW_RANK.get(view, 3), unreliable, -fps)
    return (not measured, unreliable, -fps, VIEW_RANK.get(view, 3))


BALL_KEYS = {"coach_lateral_miss_diam"}


def _usable(shot: dict, frontal: bool) -> dict:
    """El tiro de una cámara secundaria con solo las medidas que puede aportar al informe combinado.

    - Los ángulos en 2D solo valen de lado: los de una cámara frontal o trasera no rellenan los huecos
      de la lateral, porque se valorarían como si fueran suyos.
    - En un tiro guiado esta cámara no vio bien el brazo: solo se usa lo que mide del balón.
    """
    def keep(k: str) -> bool:
        return k in BALL_KEYS if shot.get("guided") else not (frontal and k in ANGLE_KEYS_SIDE)

    return dict(shot, metrics={k: v if keep(k) else None for k, v in (shot.get("metrics") or {}).items()})


def combine_reports(dirs: list[Path], syncs: list[CameraSync], reference: int, cfg: Config) -> dict:
    """Une los tiros emparejados de todas las cámaras; cada métrica sale de la mejor cámara para ella."""
    from shotlab.report import build_report

    reps = [_read(d, "report.json") for d in dirs]
    ref = reps[reference]
    fps = [float((r.get("session") or {}).get("fps") or 0) for r in reps]
    # mapa: tiro de referencia i -> {cámara k: tiro}
    groups: dict[int, dict[int, dict]] = {i: {reference: s} for i, s in enumerate(ref.get("shots", []))}
    for k, cs in enumerate(syncs):
        if k == reference:
            continue
        frontal = (reps[k].get("session") or {}).get("view") in ("front", "back")
        for i, j, _ in cs.release_pairs:
            groups.setdefault(int(i), {})[k] = _usable(reps[k]["shots"][int(j)], frontal)
    shots = []
    for i in sorted(groups):
        g = groups[i]
        base = g.get(reference)
        if base is None:
            continue
        keys = sorted({key for s in g.values() for key in (s.get("metrics") or {})})
        metrics, assessment, source = {}, {}, {}
        for key in keys:
            k_best = min(g, key=lambda k: _source_rank(key, g[k], fps[k]))
            metrics[key] = g[k_best]["metrics"].get(key)
            assessment[key] = (g[k_best].get("assessment") or {}).get(key)
            source[key] = syncs[k_best].camera
        made_cands = [(k, s) for k, s in g.items() if s.get("made") is not None]
        made_cands.sort(key=lambda ks: (ks[1].get("made_source") != "manual", ks[1].get("made_source") != "auto"))
        side_cams = [k for k, s in g.items() if (s.get("view_estimate") or {}).get("view") == "side"]
        shot = dict(base)
        shot.update({
            "metrics": metrics,
            "metrics_source": source,
            "cameras": {syncs[k].camera: s["index"] for k, s in g.items()},
            "confidence": max(s.get("confidence", 0) for s in g.values()),
            "made": made_cands[0][1]["made"] if made_cands else None,
            "made_source": (f"{made_cands[0][1].get('made_source')}:{syncs[made_cands[0][0]].camera}"
                            if made_cands else None),
            "view_estimate": {"view": "side"} if side_cams else base.get("view_estimate"),
        })
        shot.pop("assessment", None)
        shots.append(shot)
    analysis = {
        "session": dict(ref.get("session") or {}, camera="+".join(c.camera for c in syncs),
                        fps=max(fps) if fps else None,
                        hoop=next(((r.get("session") or {}).get("hoop") for r in reps
                                   if (r.get("session") or {}).get("hoop")), None),
                        hoop_marks=next(((r.get("session") or {}).get("hoop_marks") for r in reps
                                         if (r.get("session") or {}).get("hoop_marks")), None)),
        "view_estimate": {"view": "side" if any(c.view == "side" and c.synced for c in syncs) else
                          (ref.get("view_estimate") or {}).get("view"),
                          "yaw_deg": (ref.get("view_estimate") or {}).get("yaw_deg")},
        "hand": ref.get("hand"),
        "arm_visibility": ref.get("arm_visibility"),
        "camera_hands": [dict(r["hand"], camera=c.camera) for k, (r, c) in enumerate(zip(reps, syncs))
                         if k != reference and (r.get("hand") or {}).get("source") == "auto"],
        "warnings": [f"Cámara {c.camera}: {w}" for c in syncs for w in c.warnings],
        "shots": shots,
    }
    # build_report vuelve a valorar cada métrica con la vista del tiro combinado: los ángulos solo
    # reciben veredicto si hay una cámara lateral (de la que salen).
    return build_report(analysis, cfg)


# ---------------------------------------------------------------------------------------
# Vídeo combinado
# ---------------------------------------------------------------------------------------


def combined_video(dirs: list[Path], syncs: list[CameraSync], out: Path, cfg: SyncConfig) -> Path:
    """Vídeo con todas las cámaras sincronizadas, lado a lado (verticales) o una encima de otra (horizontales)."""
    inputs, metas = [], []
    for d in dirs:
        meta = _read(d, "video_meta.json")["normalized"]
        metas.append(meta)
        src = d / "overlay.mp4" if (d / "overlay.mp4").is_file() else d / "normalized.mp4"
        inputs += ["-i", str(src)]
    fps = min(cfg.combined_fps_max, max(m["fps"] for m in metas))
    landscape = all(m["width"] > m["height"] for m in metas)
    def build_graph(labels_on: bool) -> str:
        chains = []
        for k, (cs, m) in enumerate(zip(syncs, metas)):
            o = cs.offset_s
            size = f"scale={cfg.combined_size}:-2" if landscape else f"scale=-2:{cfg.combined_size}"
            shift = (f"tpad=start_duration={o:.4f}:start_mode=add:color=black" if o > 0
                     else f"trim=start={-o:.4f},setpts=PTS-STARTPTS" if o < 0 else "null")
            label = (f",drawtext=text='{cs.camera}':x=10:y=h-th-24:fontsize=24:fontcolor=white:box=1:"
                     f"boxcolor=black@0.5") if labels_on else ""
            chains.append(f"[{k}:v]{shift},{size},setsar=1,fps={fps:g}{label}[v{k}]")
        labels = "".join(f"[v{k}]" for k in range(len(dirs)))
        stack = "vstack" if landscape else "hstack"
        return ";".join(chains) + f";{labels}{stack}=inputs={len(dirs)}:shortest=0[out]"

    ref_k = next(k for k, c in enumerate(syncs) if c.method == "referencia")
    for labels_on in (True, False):  # sin fuentes instaladas, drawtext falla: se repite sin rótulos
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
               "-filter_complex", build_graph(labels_on), "-map", "[out]", "-map", f"{ref_k}:a:0?",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-movflags", "+faststart", str(out)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            break
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg falló generando el vídeo combinado: {res.stderr.strip()}")
    return out


# ---------------------------------------------------------------------------------------
# Grupo multicámara
# ---------------------------------------------------------------------------------------


def create_group(dirs: list[Path], cfg: Config, name: str | None = None, reference: int = 0,
                 out_root: Path | None = None, replace: Path | None = None) -> Path:
    """Sincroniza varias sesiones de cámara y crea la carpeta del grupo con el informe combinado.

    `replace`: carpeta de un grupo que ya existe, para rehacerlo en el mismo sitio.
    """
    from shotlab.pipeline import make_session_dir, say, slugify, write_json
    from shotlab.report import plot_consistency

    dirs = [Path(d) for d in dirs]
    if len(dirs) < 2:
        raise ValueError("Hacen falta al menos dos sesiones (una por cámara)")
    for d in dirs:
        if not (d / "report.json").is_file():
            raise ValueError(f"{d} no tiene report.json: analízala primero")
    out_root = out_root or dirs[reference].parent
    ref_ses = _read(dirs[reference], "session.json")
    syncs = compute_sync(dirs, cfg.sync, reference)
    from datetime import datetime

    when = datetime.fromisoformat(ref_ses["recorded_at"]) if ref_ses.get("recorded_at") else datetime.now()
    gdir = replace or make_session_dir(out_root, ref_ses.get("player", "x"), when,
                                       Path(f"multi-{len(dirs)}cam"), slugify(name) if name else None)
    say(f"Grupo multicámara: {gdir}")
    for c in syncs:
        txt = "referencia" if c.method == "referencia" else \
            f"{c.offset_s:+.3f} s ({c.method})" if c.synced else "SIN SINCRONIZAR"
        res = f" · releases emparejados {len(c.release_pairs)}, residuo {c.release_residual_ms} ms" \
            if c.method != "referencia" and c.synced else ""
        say(f"  {c.camera:<10} {txt}{res}")
        for w in c.warnings:
            say(f"    ⚠ {w}")

    guide_missing_shots(dirs, syncs, reference, cfg)
    all_synced = all(c.synced for c in syncs)
    any_synced = any(c.synced for k, c in enumerate(syncs) if k != reference)
    if not all_synced:
        say("⚠ Sin sincronizar: " + ", ".join(c.camera for c in syncs if not c.synced))

    report = combine_reports(dirs, syncs, reference, cfg)
    focus = _read(dirs[reference], "report.json").get("focus")
    if focus:
        report["focus"] = focus  # «qué trabajar» sale de la cámara de referencia (la lateral, si la hay)
    sync_info = {
        "reference": syncs[reference].session,
        "convention": "t_referencia = t_camara + offset_s",
        "cameras": [asdict(c) for c in syncs],
    }
    session = {
        "type": "multi",
        "player": ref_ses.get("player"),
        "player_height_cm": ref_ses.get("player_height_cm"),
        "recorded_at": ref_ses.get("recorded_at"),
        "analyzed_at": datetime.now().isoformat(timespec="seconds"),
        "video": " + ".join(_read(d, "session.json").get("video", d.name) for d in dirs),
        "camera": "+".join(c.camera for c in syncs),
        "view": "multi",
        "n_shots": len(report["shots"]),
        "fps": report["session"].get("fps"),
        "sessions": [d.name for d in dirs],
        "synced": all_synced,
        "counts": any_synced,  # en el historial cuenta el grupo, no cada cámara (storage.is_group)
    }
    report["session"] = dict(report["session"], **session)
    report["sync"] = sync_info
    write_json(gdir / "sync.json", sync_info)
    # El vídeo antes que el informe: los clips se cortan de él y el informe los enlaza.
    # Una cámara sin sincronizar no entra en el vídeo combinado: saldría desalineada sin que se note.
    ok = [(d, c) for d, c in zip(dirs, syncs) if c.synced]
    (gdir / "combined.mp4").unlink(missing_ok=True)
    if cfg.sync.combined_video and len(ok) > 1:
        from shotlab.clips import make_group_clips

        say("Vídeo combinado sincronizado…")
        try:
            combined_video([d for d, _ in ok], [c for _, c in ok], gdir / "combined.mp4", cfg.sync)
            if cfg.clips.enabled:
                session["group_clips"] = make_group_clips(gdir, report["shots"], cfg)
                say(f"  {len(session['group_clips'])} clip(s), uno por tiro")
        except RuntimeError as e:
            say(f"  ⚠ {e}")
    report["session"] = dict(report["session"], **session)
    write_json(gdir / "session.json", session)
    write_json(gdir / "report.json", report)
    (gdir / "plots").mkdir(exist_ok=True)
    try:
        plot_consistency(report, cfg, gdir / "plots" / "2_consistencia.png")
    except Exception as e:  # noqa: BLE001 - una gráfica no debe tirar el grupo
        log.warning("Sin gráfica de consistencia: %s", e)

    # Cada cámara sabe a qué grupo pertenece y su desfase
    for d, c in zip(dirs, syncs):
        ses = _read(d, "session.json")
        ses["sync"] = {"group": gdir.name, "reference": syncs[reference].session, "offset_s": c.offset_s,
                       "method": c.method, "synced": c.synced, "counted": any_synced and c.synced}
        write_json(d / "session.json", ses)
        for fname in ("analysis.json", "report.json"):
            if (d / fname).is_file():
                data = _read(d, fname)
                data["session"] = ses
                write_json(d / fname, data)
    if cfg.storage.enabled:
        from shotlab.storage import delete_session, is_group, save_session_dir

        try:
            # Primero se guarda y después se borra: borrar la última sesión de un jugador borra al jugador
            covered = {d: is_group(_read(d, "report.json")) for d in (*dirs, gdir)}
            for d in (d for d, c in covered.items() if not c):
                save_session_dir(cfg.storage.db_path, d)
            for d in (d for d, c in covered.items() if c):
                delete_session(cfg.storage.db_path, d.name)
        except Exception as e:  # noqa: BLE001
            say(f"  ⚠ No se pudo actualizar la base de datos: {e}")
    from shotlab.pipeline import print_observations

    print_observations(report)
    return gdir
