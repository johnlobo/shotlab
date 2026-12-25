"""Orquestación del análisis de un vídeo (comando `analyze`).

Etapas: normalizar → pose a `pose_fps` → suavizar → mano de tiro y escala →
ángulos → tiros y fases → release afinado a fps completo → métricas por tiro.

Las etapas futuras (fase 2: balón y aro; render, informe y SQLite) se
añadirán aquí como pasos adicionales que leen y completan los mismos datos.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shotlab import __version__
from shotlab.config import Config
from shotlab.metrics import arm_visibility, body_scale, compute_angles, detect_shooting_hand, estimate_view, shot_metrics
from shotlab.models import Shot
from shotlab.phases import add_guided_shots, detect_shots, refine_release
from shotlab.pose import run_pose, run_pose_windows, track_seed_at
from shotlab.signals import smooth_keypoints
from shotlab.video import extract_audio, normalize, probe, subsample_step


class AnalysisError(RuntimeError):
    pass


def say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def slugify(text: str) -> str:
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    t = re.sub(r"[^A-Za-z0-9]+", "-", t).strip("-").lower()
    return t or "x"


def recording_datetime(creation_time: str | None, path: Path) -> datetime:
    if creation_time:
        try:
            return datetime.fromisoformat(creation_time.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime)


def make_session_dir(out_root: Path, player: str, when: datetime, video: Path, name: str | None) -> Path:
    base = name or f"{slugify(player)}_{when:%Y-%m-%d_%H%M%S}_{slugify(video.stem)}"
    base = slugify(base) if name else base
    d = out_root / base
    i = 2
    while d.exists():
        d = out_root / f"{base}-{i}"
        i += 1
    d.mkdir(parents=True)
    return d


def _write_table(df: pd.DataFrame, path: Path, csv: bool) -> None:
    df.to_parquet(path.with_suffix(".parquet"), index=False)
    if csv:
        df.to_csv(path.with_suffix(".csv"), index=False, float_format="%.4f")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"no serializable: {type(o)}")


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def run_analysis(
    video: Path,
    player: str,
    out_root: Path,
    cfg: Config,
    camera: str = "cam1",
    write_csv: bool = False,
    session_name: str | None = None,
) -> Path:
    video = Path(video)
    src_info = probe(video)
    when = recording_datetime(src_info.creation_time, video)
    sdir = make_session_dir(Path(out_root), player, when, video, session_name)
    warnings: list[str] = []
    say(f"Sesión: {sdir}")

    # 1. Normalización
    say("1/6 Normalizando vídeo (FFmpeg)…")
    norm_path = sdir / "normalized.mp4"
    vmeta = normalize(video, norm_path, cfg.video, src_info)
    write_json(sdir / "video_meta.json", vmeta)
    warnings += vmeta["warnings"]
    has_audio = vmeta["normalized"]["has_audio"] and extract_audio(norm_path, sdir / "audio.wav", cfg.video.audio_rate)
    fps = float(vmeta["normalized"]["fps"])
    n_frames = int(vmeta["normalized"]["nb_frames"] or round(vmeta["normalized"]["duration"] * fps))
    width = int(vmeta["normalized"]["width"])
    say(f"    {vmeta['normalized']['width']}x{vmeta['normalized']['height']} · {fps:g} fps · {n_frames} frames"
        f" · rotación aplicada {src_info.rotation}°{' · HDR→SDR' if vmeta['normalized']['hdr_tonemapped'] else ''}")

    # 2. Pose a pose_fps
    step = subsample_step(fps, cfg.pose.pose_fps)
    fs = fps / step
    say(f"2/6 Pose ({cfg.pose.backend}/{cfg.pose.model}) a {fs:g} fps (1 de cada {step} frames)…")
    raw = run_pose(norm_path, range(0, n_frames, step), fps, width, cfg.pose, label="pose")
    _write_table(raw, sdir / "keypoints_raw", write_csv)

    sdir = analyze_keypoints(
        sdir, raw, vmeta, cfg, player=player, recorded_at=when.isoformat(), video_name=video.name,
        camera=camera, write_csv=write_csv, warnings=warnings, has_audio=bool(has_audio),
    )
    # Un clip por tiro, cada uno con su propio análisis
    if cfg.clips.enabled:
        rep = json.loads((sdir / "report.json").read_text(encoding="utf-8"))
        if len(rep.get("shots", [])) >= cfg.clips.min_shots:
            from shotlab.clips import make_clips

            say(f"\nCortando y analizando {len(rep['shots'])} clips (uno por tiro)…")
            make_clips(sdir, video, cfg, player, camera)
    return sdir


def analyze_keypoints(
    sdir: Path,
    raw: pd.DataFrame,
    vmeta: dict,
    cfg: Config,
    player: str,
    recorded_at: str,
    video_name: str,
    camera: str = "cam1",
    write_csv: bool = False,
    warnings: list[str] | None = None,
    has_audio: bool = False,
    session_extra: dict | None = None,
    expected_shots: list[dict[str, float]] | None = None,
) -> Path:
    """Etapas 3-6 a partir de keypoints ya calculados (las usa `analyze` y `reanalyze`)."""
    base_warnings = list(warnings or [])  # avisos de normalización: se conservan al reanalizar
    warnings = list(base_warnings)
    norm_path = sdir / "normalized.mp4"
    fps = float(vmeta["normalized"]["fps"])
    n_frames = int(vmeta["normalized"]["nb_frames"] or round(vmeta["normalized"]["duration"] * fps))
    width = int(vmeta["normalized"]["width"])
    frames = raw["frame"].to_numpy()
    step = int(np.median(np.diff(frames))) if len(frames) > 1 else 1
    fs = fps / step
    found = float(raw["found"].mean()) if len(raw) else 0.0
    if found == 0:
        raise AnalysisError("No se ha detectado a ninguna persona en el vídeo.")
    if found < 0.7:
        warnings.append(f"Solo se detecta al tirador en el {found:.0%} de los frames.")

    # 3. Suavizado
    say("3/6 Limpieza y suavizado…")
    smooth, sinfo = smooth_keypoints(raw, fs, cfg.signals)
    _write_table(smooth, sdir / "keypoints_smooth", write_csv)
    warnings += sinfo.warnings

    # 4. Mano, escala y ángulos
    say("4/6 Ángulos…")
    if cfg.metrics.hand == "auto":
        hand = detect_shooting_hand(smooth)
        side = hand.side
        hand_info = {"side": side, "source": "auto", "confidence": round(hand.confidence, 3),
                     "method": hand.method, "scores": hand.scores}
        if hand.confidence < cfg.metrics.hand_min_margin:
            warnings.append(f"Mano de tiro dudosa (detectada {side}, confianza {hand.confidence:.2f}): "
                            f"usa --hand left|right si no es correcta.")
    else:
        side = cfg.metrics.hand
        hand_info = {"side": side, "source": "parametro"}
    try:
        scale = body_scale(smooth, cfg.metrics)
    except ValueError as e:
        raise AnalysisError(str(e)) from e
    if cfg.metrics.height_cm and not scale.stature_torso:
        warnings.append("No se pudo estimar la estatura en píxeles (tobillos o nariz poco visibles): sin valores en cm.")
    if cfg.metrics.view != "side":
        warnings.append("Vista declarada no lateral: los ángulos de codo y rodilla son proyecciones 2D poco fiables.")
    ang = compute_angles(smooth, side, scale, fs, cfg.signals)
    _write_table(ang, sdir / "angles", write_csv)

    # 5. Tiros y fases
    say("5/6 Detección de tiros y fases…")
    shots = detect_shots(ang, fs, cfg.phases, camera=camera)
    say(f"    {len(shots)} tiro(s) detectado(s)")
    if expected_shots:
        n_own = len(shots)
        shots = add_guided_shots(shots, ang, expected_shots, cfg.phases, camera)
        say(f"    {len(shots) - n_own} tiro(s) más, con los tiempos de la otra cámara")

    # 6. Release a fps completo
    release_windows: dict[int, pd.DataFrame] = {}
    if shots and step > 1 and cfg.pose.refine_release:
        say(f"6/6 Afinando el release a {fps:g} fps…")
        release_windows = _refine_releases(norm_path, [s for s in shots if not s.guided], raw, scale, side,
                                           fps, fs, width, n_frames, cfg)
        if release_windows:
            allwin = pd.concat([w.assign(shot=i) for i, w in release_windows.items()], ignore_index=True)
            _write_table(allwin, sdir / "release_windows", write_csv)
    else:
        say("6/6 Release: sin afinado (la pose ya está a fps completo)" if step == 1 else "6/6 Release: afinado desactivado")

    # Vista estimada (por tiro y global) frente a la declarada con --view
    t = ang["t"].to_numpy()
    shot_mask = np.zeros(len(ang), dtype=bool)
    for s in shots:
        m = (t >= s.start.t) & (t <= s.end.t)
        shot_mask |= m
        s.view_estimate = estimate_view(smooth, cfg.metrics, m)
    view_est = estimate_view(smooth, cfg.metrics, shot_mask if shot_mask.any() else None)
    if view_est["view"] and view_est["view"] != cfg.metrics.view:
        names = {"side": "lateral", "diagonal": "diagonal", "front": "frontal", "back": "trasera"}
        warnings.append(
            f"La vista parece {names[view_est['view']]} (jugador girado ~{view_est['yaw_deg']:.0f}° respecto a "
            f"la cámara; lateral = 90°), no {names.get(cfg.metrics.view, cfg.metrics.view)}. Los ángulos de codo y "
            f"rodilla en 2D tienen error por escorzo; los que no son fiables se omiten."
        )

    # Fase 2: balón (afina el release), ángulo de salida y acierto
    if shots and cfg.ball.enabled:
        say("Balón: detección, trayectoria y acierto…")
        try:
            ball_stage(sdir, shots, smooth, ang, side, fps, n_frames, cfg)
        except RuntimeError as e:
            warnings.append(f"Balón no analizado: {e}")
            say(f"  ⚠ {e}")
    baskets = []
    if cfg.ball.enabled and cfg.ball.auto_hoop and cfg.ball.scan_baskets and len(cfg.ball.hoop) < 3 \
            and not cfg.ball.hoop_marks:
        say("Canastas: buscando el aro y el balón que lo atraviesa…")
        try:
            baskets = basket_stage(sdir, shots, fps, n_frames, cfg, smooth)
        except RuntimeError as e:
            say(f"  · Búsqueda de canastas no disponible: {e}")
    apply_manual_made(shots, cfg)

    for s in shots:
        ball_metrics = {k: v for k, v in s.metrics.items() if k.startswith("launch_")}
        s.metrics = shot_metrics(ang, s, scale, release_windows.get(s.index), cfg.metrics.min_reliable_frac)
        s.metrics.update(ball_metrics)

    session = {
        "shotlab_version": __version__,
        "player": player,
        "player_height_cm": cfg.metrics.height_cm,
        "recorded_at": recorded_at,
        "analyzed_at": datetime.now().isoformat(timespec="seconds"),
        "video": video_name,
        "camera": camera,
        "view": cfg.metrics.view,
        "view_estimated": view_est["view"],
        "n_shots": len(shots),
        "fps": fps,
        "has_audio": bool(has_audio),
        "hoop": list(cfg.ball.hoop) if cfg.ball.hoop else None,
        "made_manual": list(cfg.ball.made_manual) if cfg.ball.made_manual else None,
        "hoop_marks": list(cfg.ball.hoop_marks) or None,
        "made_marks": list(cfg.ball.made_marks) or None,
        **(session_extra or {}),
    }
    write_json(sdir / "session.json", session)
    analysis = {
        "session": session,
        "hand": hand_info,
        "arm_visibility": arm_visibility(raw, [s.release.t for s in shots], cfg.signals.min_confidence),
        "body_scale": scale.to_dict(),
        "view_estimate": view_est,
        "pose": {"backend": cfg.pose.backend, "model": cfg.pose.model, "pose_fps": fs, "step": step,
                 "frames": len(raw), "tracked_frac": round(found, 3)},
        "smoothing": sinfo.to_dict(),
        "units": {
            "angulos": "grados (180 = articulación extendida)",
            "alturas_torso": "múltiplos de la longitud del torso (hombros-caderas)",
            "alturas_rel": "fracción de la estatura estimada",
            "tiempos": "segundos",
        },
        "warnings": warnings,
        "base_warnings": base_warnings,
        "shots": [s.to_dict() for s in shots],
        "baskets": baskets,
        "config": cfg.to_dict(),
    }
    write_json(sdir / "analysis.json", analysis)
    print_summary(shots, warnings, fps)

    # Informe (valoración, consistencia, gráficas) y vídeo con esqueleto
    from shotlab.report import write_report

    say("Informe y gráficas…")
    report = write_report(sdir, analysis, ang, cfg, write_json)
    print_observations(report)
    if cfg.storage.enabled:
        from shotlab.storage import is_group, save_session_dir

        try:
            if not is_group({"session": json.loads((sdir / "session.json").read_text(encoding="utf-8"))}):
                save_session_dir(cfg.storage.db_path, sdir)
        except Exception as e:  # la base de datos es un volcado: no debe perder el análisis
            say(f"  ⚠ No se pudo guardar en {cfg.storage.db_path}: {e} (se puede rehacer con 'db sync')")
    # Fase 5: qué trabajar (fallo prioritario, ejercicios y mini-rutina). Si falla, el análisis sigue.
    if cfg.coach.enabled:
        from shotlab.coach import coach_session, format_focus

        try:
            focus = coach_session(sdir, cfg)
            say(format_focus(focus))
            report = json.loads((sdir / "report.json").read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            say(f"  ⚠ No se pudo generar el feedback (coach): {e}")
    if cfg.render.enabled:
        from shotlab.render import render_overlay

        say("Vídeo con esqueleto (overlay.mp4)…")
        try:
            render_overlay(sdir, smooth, ang, report["shots"], side, fps, n_frames, width,
                           int(vmeta["normalized"]["height"]), cfg)
        except Exception as e:  # el vídeo es un extra: no debe perder el análisis
            say(f"  ⚠ No se pudo generar overlay.mp4: {e}")
    return sdir


def print_observations(report: dict) -> None:
    icons = {"ok": "✓", "warn": "!", "bad": "✗", "info": "·"}
    obs = report.get("observations") or []
    if obs:
        say("\nResumen:")
        for o in obs:
            say(f"  {icons.get(o['level'], '·')} {o['text']}")


def ball_stage(sdir: Path, shots: list[Shot], smooth: pd.DataFrame, ang: pd.DataFrame, side: str, fps: float,
               n_frames: int, cfg: Config) -> None:
    """Detecta y sigue el balón en cada tiro; rellena ángulo/velocidad de salida y, con aro, el acierto."""
    from shotlab.ball import (ball_release_time, create_ball_detector, detect_in_frames, extend_with_parabola,
                              fit_trajectory, hoop_at, judge_made, track_ball, window_frames)
    from shotlab.models import Event

    bc = cfg.ball
    cache_path = sdir / "ball_detections.parquet"
    meta_path = sdir / "ball_detections.json"
    key = {"model": bc.model, "imgsz": bc.imgsz, "conf": bc.conf}
    cache = None
    if cache_path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == key:
        cache = pd.read_parquet(cache_path)
    frames = sorted({f for s in shots for f in window_frames(s.release.frame, fps, n_frames, bc)})
    done = set() if cache is None else set(cache["frame"].astype(int))
    detector = create_ball_detector(bc, cfg.pose.models_dir) if set(frames) - done else None
    dets = detect_in_frames(sdir / "normalized.mp4", frames, fps, detector, cache) if detector else cache
    dets.to_parquet(cache_path, index=False)
    meta_path.write_text(json.dumps(key))

    t_s = smooth["t"].to_numpy(float)
    hoop = tuple(bc.hoop) if len(bc.hoop) >= 3 else None
    # Aro automático: solo si no se ha marcado a mano
    hoop_dets = None
    if hoop is None and not bc.hoop_marks and bc.auto_hoop:
        from shotlab.ball import create_hoop_detector, detect_hoops

        hpath, hmeta = sdir / "hoop_detections.parquet", sdir / "hoop_detections.json"
        hkey = {"model": bc.hoop_model, "imgsz": bc.hoop_imgsz, "conf": bc.hoop_conf}
        hcache = pd.read_parquet(hpath) if (hpath.exists() and hmeta.exists()
                                            and json.loads(hmeta.read_text()) == hkey) else None
        hstep = max(1, int(round(fps / bc.hoop_fps)))
        hframes = sorted({f for s in shots for f in window_frames(s.release.frame, fps, n_frames, bc)[::hstep]})
        hdone = set() if hcache is None else set(hcache["frame"].astype(int))
        try:
            hdet = create_hoop_detector(bc, cfg.pose.models_dir) if set(hframes) - hdone else None
            hoop_dets = detect_hoops(sdir / "normalized.mp4", hframes, fps, hdet, hcache) if hdet else hcache
            if hoop_dets is not None:
                hoop_dets.to_parquet(hpath, index=False)
                hmeta.write_text(json.dumps(hkey))
        except RuntimeError as e:
            say(f"  · Aro automático no disponible: {e}")
    for s in shots:
        wx = float(np.interp(s.release.t, t_s, smooth[f"{side}_wrist_x"].to_numpy(float)))
        wy = float(np.interp(s.release.t, t_s, smooth[f"{side}_wrist_y"].to_numpy(float)))
        torso = float(np.interp(s.release.t, ang["t"].to_numpy(float), ang["torso_px"].to_numpy(float)))
        win = dets[(dets["t"] >= s.release.t - bc.window_before_s) & (dets["t"] <= s.release.t + bc.window_after_s)]
        track = track_ball(win, s.release.t, (wx, wy), torso, bc)
        release_body = s.release
        if track and bc.release_from_ball:
            t_sep = ball_release_time(track, t_s, smooth[f"{side}_wrist_x"].to_numpy(float),
                                      smooth[f"{side}_wrist_y"].to_numpy(float), s.release.t, bc)
            if t_sep is not None:
                s.release = Event(frame=int(round(t_sep * fps)), t=float(t_sep), method="separacion_balon")
                if s.release.t <= s.load_end.t:  # el fin de carga no puede ser posterior al release
                    s.warnings.append("release por el balón anterior al fin de carga estimado")
        traj = fit_trajectory(track, s.release.t, bc) if track else None
        full = extend_with_parabola(track, win, traj, torso, bc) if traj else track
        s.ball = {
            "detected": bool(track),
            "n_points": len(full),
            "points": [[p.frame, round(p.t, 4), round(p.x, 1), round(p.y, 1), round(p.r, 1)] for p in full],
            "trajectory": traj.to_dict() if traj else None,
            "release_body": {"t": release_body.t, "method": release_body.method},
            "release_shift_ms": round(1000 * (s.release.t - release_body.t), 1),
        }
        if not track:
            s.warnings.append("balón no localizado junto a la mano en el release")
        elif traj is None:
            s.warnings.append("balón visto, pero con pocos puntos para ajustar la trayectoria")
        elif traj.quality != "ok":
            s.warnings.append(f"trayectoria del balón poco fiable ({traj.quality.replace('_', ' ')})")
        if traj is not None and traj.quality == "ok":
            s.launch_angle_deg = round(traj.launch_angle_deg, 1)
            s.metrics["launch_angle_deg"] = round(traj.launch_angle_deg, 1)
            if traj.speed_ms is not None:
                s.metrics["launch_speed_ms"] = round(traj.speed_ms, 2)
        shot_hoop = hoop or hoop_at(bc.hoop_marks, s.release.t)
        if shot_hoop is not None and full:
            res = judge_made(full, shot_hoop, s.release.t, bc)
            s.made, s.made_source = res.made, ("auto" if res.made is not None else None)
            s.ball["result_reason"] = res.reason
            s.ball["cross"] = [res.cross_x, res.cross_t]
            s.ball["hoop"] = {"source": "manual"}
        elif hoop_dets is not None:
            from shotlab.ball import hoop_track, judge_made_tracked

            from shotlab.ball import drop_hoops_on_player

            hw = hoop_dets[(hoop_dets["t"] >= s.release.t - bc.window_before_s)
                           & (hoop_dets["t"] <= s.release.t + bc.window_after_s)]
            hw = drop_hoops_on_player(hw, [(t_s, smooth[f"{sd}_wrist_x"].to_numpy(float),
                                            smooth[f"{sd}_wrist_y"].to_numpy(float)) for sd in ("left", "right")])
            ht = hoop_track(hw, bc)
            if ht is None:
                s.ball["hoop"] = {"source": "auto", "visible": False}
            else:
                s.ball["hoop"] = {"source": "auto", "visible": True, "n_frames": ht.n_frames,
                                  "first_t": round(ht.first_t, 3), "track": ht.to_list()}
                if full:
                    res = judge_made_tracked(full, ht, s.release.t, bc)
                    s.made, s.made_source = res.made, ("auto_aro" if res.made is not None else None)
                    s.ball["result_reason"] = res.reason
                    s.ball["cross"] = [res.cross_x, res.cross_t]


def basket_stage(sdir: Path, shots: list[Shot], fps: float, n_frames: int, cfg: Config,
                 smooth: pd.DataFrame | None = None) -> list[dict]:
    """Canastas vistas (balón que atraviesa el aro) en todo el vídeo, asociadas a los tiros si se puede."""
    from shotlab.ball import create_hoop_detector, scan_baskets

    bc = cfg.ball
    path, meta = sdir / "basket_scan.parquet", sdir / "basket_scan.json"
    key = {"model": bc.hoop_model, "imgsz": bc.hoop_imgsz, "conf": bc.hoop_conf, "hoop_fps": bc.hoop_fps}
    cache = pd.read_parquet(path) if path.exists() and meta.exists() and json.loads(meta.read_text()) == key else None
    wrists = []
    if smooth is not None:
        t = smooth["t"].to_numpy(float)
        wrists = [(t, smooth[f"{s}_wrist_x"].to_numpy(float), smooth[f"{s}_wrist_y"].to_numpy(float))
                  for s in ("left", "right")]
    events, dets = scan_baskets(sdir / "normalized.mp4", fps, n_frames, bc, create_hoop_detector(bc, cfg.pose.models_dir),
                                cache, wrists)
    dets.to_parquet(path, index=False)
    meta.write_text(json.dumps(key))
    out = []
    for e in events:
        cands = [s for s in shots if e.t - bc.basket_link_s <= s.release.t <= e.t]
        shot = max(cands, key=lambda s: s.release.t) if cands else None
        if shot is not None and shot.made is None:
            shot.made, shot.made_source = e.made, "auto_aro"
            shot.ball["result_reason"] = e.reason
        out.append({"t": round(e.t, 3), "made": e.made, "reason": e.reason,
                    "shot": shot.index if shot is not None else None})
    n_made = sum(1 for e in out if e["made"])
    say(f"  {len(out)} llegada(s) del balón al aro: {n_made} canasta(s)"
        + (f"; {sum(1 for e in out if e['shot'] is None)} sin tiro detectado" if out else ""))
    return out


def apply_manual_made(shots: list[Shot], cfg: Config) -> None:
    """--made 1,0,?,1: resultado indicado a mano por tiro (en orden). Manda sobre el automático."""
    for s, v in zip(shots, cfg.ball.made_manual or ()):
        if v is None or not np.isfinite(v) or v < 0:
            continue
        s.made, s.made_source = bool(v), "manual"
    marks = cfg.ball.made_marks or ()
    for t, v in zip(marks[::2], marks[1::2]):
        if shots:
            s = min(shots, key=lambda x: abs(x.release.t - t))
            if abs(s.release.t - t) <= cfg.ball.made_mark_max_s:
                s.made, s.made_source = bool(v), "manual"


def reanalyze_session(sdir: Path, cfg_overrides: list[str], config_file: Path | None = None,
                      write_csv: bool = False, expected_shots: list[dict[str, float]] | None = None,
                      **direct: object) -> Path:
    """Repite las etapas 3-6 de una sesión con otros umbrales, reutilizando los keypoints guardados.

    Parte de la configuración por defecto, conserva los datos de la sesión (jugador,
    estatura, vista, mano forzada, cámara) y aplica después --config y --set.
    """
    from shotlab.config import apply_overrides, load_toml, set_value

    sdir = Path(sdir)
    for f in ("keypoints_raw.parquet", "video_meta.json", "session.json", "analysis.json"):
        if not (sdir / f).is_file():
            raise AnalysisError(f"{sdir} no parece una sesión completa: falta {f}")
    session = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
    prev = json.loads((sdir / "analysis.json").read_text(encoding="utf-8"))
    vmeta = json.loads((sdir / "video_meta.json").read_text(encoding="utf-8"))
    cfg = Config()
    cfg.metrics.height_cm = session.get("player_height_cm")
    cfg.metrics.view = session.get("view", cfg.metrics.view)
    if session.get("hoop"):
        cfg.ball.hoop = tuple(float(v) for v in session["hoop"])
    if session.get("made_manual"):
        cfg.ball.made_manual = tuple(float(v) for v in session["made_manual"])
    for k in ("hoop_marks", "made_marks"):
        if session.get(k):
            setattr(cfg.ball, k, tuple(float(v) for v in session[k]))
    if (prev.get("hand") or {}).get("source") == "parametro":
        cfg.metrics.hand = prev["hand"]["side"]
    if config_file is not None:
        load_toml(cfg, config_file)
    for key, value in direct.items():
        if value is not None:
            set_value(cfg, key.replace("__", "."), value)
    apply_overrides(cfg, cfg_overrides)
    raw = pd.read_parquet(sdir / "keypoints_raw.parquet")
    say(f"Reanalizando {sdir} con los keypoints guardados ({len(raw)} frames)…")
    return analyze_keypoints(
        sdir, raw, vmeta, cfg, player=session["player"], recorded_at=session.get("recorded_at", ""),
        video_name=session.get("video", ""), camera=session.get("camera", "cam1"), write_csv=write_csv,
        warnings=prev.get("base_warnings", vmeta.get("warnings", [])), has_audio=bool(session.get("has_audio")),
        expected_shots=expected_shots,
        session_extra={k: session[k] for k in ("sync", "clips", "parent", "clip_index", "clip_start_s",
                                                "clip_end_s", "expected_release_s") if session.get(k) is not None},
    )


def _refine_releases(norm_path, shots: list[Shot], raw, scale, side, fps, fs, width, n_frames, cfg: Config):
    before = int(round(cfg.pose.refine_before_s * fps))
    after = int(round(cfg.pose.refine_after_s * fps))
    windows, seeds = [], []
    for s in shots:
        a = max(0, s.release.frame - before)
        b = min(n_frames - 1, s.release.frame + after)
        windows.append(list(range(a, b + 1)))
        seeds.append(track_seed_at(raw, a / fps))
    dfs = run_pose_windows(norm_path, windows, fps, width, cfg.pose, seeds)
    out: dict[int, pd.DataFrame] = {}
    coarse_tol = 1.5 / fs
    for s, wdf in zip(shots, dfs):
        if len(wdf) < 10 or wdf["found"].mean() < 0.5:
            s.warnings.append("no se pudo afinar el release a fps completo (tirador no detectado en la ventana)")
            continue
        sm, _ = smooth_keypoints(wdf, fps, cfg.signals)
        wang = compute_angles(sm, side, scale, fps, cfg.signals)
        res = refine_release(wang, s.release.t, fps, cfg.phases)
        if res is None:
            s.warnings.append("no se pudo afinar el release a fps completo")
            continue
        ev, method = res
        if abs(ev.t - s.release.t) > coarse_tol:
            s.warnings.append(
                f"el release afinado difiere {1000 * (ev.t - s.release.t):+.0f} ms del estimado a {fs:g} fps"
            )
        ev.method = f"{method}@{fps:g}fps"
        s.release = ev
        s.release_refined = True
        out[s.index] = wang
    return out


def print_summary(shots: list[Shot], warnings: list[str], fps: float) -> None:
    if warnings:
        say("\nAvisos:")
        for w in warnings:
            say(f"  - {w}")
    if not shots:
        say("\nNo se ha detectado ningún tiro. Revisa el encuadre o baja phases.min_wrist_speed con --set.")
        return
    say("\nTiro  release(s)  codo carga  codo set  codo release  flex. rodilla  altura rel.  subida(s)  conf")
    for s in shots:
        m = s.metrics

        def f(k: str, nd: int = 0) -> str:
            v = m.get(k)
            return "—" if v is None else f"{v:.{nd}f}"

        say(f"{s.index:>4}  {s.release.t:>10.3f}  {f('elbow_at_load_deg'):>10}  {f('elbow_set_point_deg'):>8}"
            f"  {f('elbow_at_release_deg'):>12}  {f('knee_flexion_deg'):>13}  {f('release_height_rel_stature', 2):>11}"
            f"  {f('rise_duration_s', 3):>9}  {s.confidence:.2f}")
        for w in s.warnings:
            say(f"        ⚠ {w}")
