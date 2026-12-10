"""Fase 5: feedback accionable. Detecta el fallo de técnica más relevante y propone ejercicios.

Se ejecuta DESPUÉS del análisis, sobre los ficheros de la sesión (no recalcula la pose):
  - report.json (tiros, eventos, métricas de las fases 1-3)
  - keypoints_smooth.parquet y angles.parquet (series temporales)

Pasos:
1. `coach_features`: métricas nuevas por tiro (prefijo `coach_`) que se añaden a
   `metrics`, para que la base de datos las guarde y formen la línea base futura.
2. `baseline`: mediana y desviación robusta de los MEJORES tiros del propio jugador
   (acertados si hay resultado) en sesiones anteriores; si no hay historial, de la
   propia sesión. Nunca rangos ideales universales.
3. `detect`: un fallo cuenta si afecta a suficientes tiros (40 % con series de 10 o
   más; la mitad con menos) y supera un umbral relativo a la desviación del jugador.
   Además, signos físicos ("patrones") que no dependen de la línea base.
4. `focus`: hasta 2 prioridades ordenadas por impacto y fiabilidad, con evidencia
   numérica, ejercicios del catálogo y una mini-rutina de ~10 minutos.

Todo es orientativo, no un diagnóstico.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shotlab.config import CoachConfig, Config
from shotlab.faults import FAULTS, Fault

RISE_EPS = 0.1
"""Torsos por encima de su punto más bajo a partir de los cuales la muñeca 'ya está subiendo'."""

DISCLAIMER = ("Orientativo: son pistas a partir de vídeo 2D comparando con tus propios tiros, no un diagnóstico. "
              "Si algo no encaja con lo que ves, manda lo que ves.")


# ---------------------------------------------------------------------------------------
# 1. Métricas del coach por tiro
# ---------------------------------------------------------------------------------------


def _interp(t: np.ndarray, v: np.ndarray, tq: float) -> float | None:
    ok = np.isfinite(v)
    if ok.sum() < 2 or tq < t[ok][0] or tq > t[ok][-1]:
        return None
    return float(np.interp(tq, t[ok], v[ok]))


def _win(t: np.ndarray, a: float, b: float) -> np.ndarray:
    return (t >= a) & (t <= b)


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def coach_features(shot: dict, smooth: pd.DataFrame, ang: pd.DataFrame, side: str, facing: int,
                   view: str | None, hoop: list | None) -> dict[str, float | None]:
    """Métricas del coach para un tiro, a partir de las series de la sesión."""
    t = ang["t"].to_numpy(float)
    ts = smooth["t"].to_numpy(float)
    T = ang["torso_px"].to_numpy(float) if "torso_px" in ang else np.full(len(ang), np.nan)
    tl = shot["load_end"]["t"]
    tr = shot["release"]["t"]
    t0 = shot["start"]["t"]
    te = shot["end"]["t"]
    with warnings.catch_warnings():  # filas sin hombros o tobillos visibles: NaN, sin ruido en consola
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return _coach_features(shot, smooth, ang, side, facing, view, hoop, t, ts, T, tl, tr, t0, te)


def _coach_features(shot, smooth, ang, side, facing, view, hoop, t, ts, T, tl, tr, t0, te):
    out: dict[str, float | None] = {}

    # --- timing_potencia ---
    # Inicio de la subida de la muñeca: último instante antes del release en que sigue a menos de
    # `RISE_EPS` torsos de su punto más bajo (vale con dip marcado y con muñeca quieta antes del tiro).
    rise_t = None
    wh = ang["wrist_h"].to_numpy(float)
    m = _win(t, min(t0, tl) - 0.3, tr)
    if m.any() and np.isfinite(wh[m]).any():
        tw, vw = t[m], wh[m]
        lo = np.nanmin(vw)
        below = np.flatnonzero(np.isfinite(vw) & (vw <= lo + RISE_EPS))
        if below.size:
            rise_t = float(tw[below[-1]])
    out["coach_wrist_rise_lag_s"] = _r(rise_t - tl) if rise_t is not None else None
    kv = ang["knee_vel"].to_numpy(float)
    m = _win(t, tl, tr)
    peak = float(np.nanmax(kv[m])) if m.any() and np.isfinite(kv[m]).any() else None
    at_rel = _interp(t, kv, tr)
    knee_ok = ang["knee_ok"].to_numpy(bool) if "knee_ok" in ang else np.ones(len(t), bool)
    knee_reliable = bool(m.any() and knee_ok[m].mean() >= 0.5)
    out["coach_knee_drive_at_release"] = (_r(at_rel / peak) if (peak and peak > 30 and at_rel is not None
                                                                 and knee_reliable) else None)

    # --- balon_lejos_cuerpo (solo con vista lateral tiene sentido la componente horizontal) ---
    def col(name: str) -> np.ndarray:
        return smooth[name].to_numpy(float) if name in smooth else np.full(len(smooth), np.nan)

    Ts = np.interp(ts, t, np.nan_to_num(T, nan=np.nanmedian(T) if np.isfinite(T).any() else 1.0))
    wx = col(f"{side}_wrist_x")
    shx = np.nanmean(np.vstack([col("left_shoulder_x"), col("right_shoulder_x")]), axis=0) \
        if np.isfinite(col("left_shoulder_x")).any() or np.isfinite(col("right_shoulder_x")).any() \
        else np.full(len(ts), np.nan)
    nose = col("nose_x")
    ms = _win(ts, tl, tr)
    if view == "side" and ms.any():
        fwd = facing * (wx[ms] - shx[ms]) / Ts[ms]
        out["coach_wrist_forward_max_torso"] = _r(float(np.nanmax(np.abs(fwd)))) if np.isfinite(fwd).any() else None
        beh = -facing * (wx[ms] - nose[ms]) / Ts[ms]
        out["coach_wrist_behind_head_torso"] = (_r(max(0.0, float(np.nanmax(beh))))
                                                if np.isfinite(beh).any() else None)
    else:
        out["coach_wrist_forward_max_torso"] = None
        out["coach_wrist_behind_head_torso"] = None

    # --- equilibrio_caida: desplazamiento horizontal de los tobillos entre inicio y final ---
    ax = np.nanmean(np.vstack([col("left_ankle_x"), col("right_ankle_x")]), axis=0)
    a0, a1 = _interp(ts, ax, t0), _interp(ts, ax, te)
    T0 = _interp(t, T, t0)
    out["coach_landing_drift_torso"] = (_r(abs(a1 - a0) / T0)
                                        if None not in (a0, a1, T0) and T0 and view in ("side", "diagonal") else None)

    # --- codo_alineacion (vista frontal): separación lateral codo-muñeca en el armado ---
    if view in ("front", "back"):
        el_t = tl
        m2 = _win(t, tl, tr)
        if m2.any() and np.isfinite(ang["elbow"].to_numpy(float)[m2]).any():
            el_t = float(t[m2][np.nanargmin(ang["elbow"].to_numpy(float)[m2])])
        ex, wxx, Tq = _interp(ts, col(f"{side}_elbow_x"), el_t), _interp(ts, wx, el_t), _interp(t, T, el_t)
        out["coach_elbow_out_torso"] = _r(abs(ex - wxx) / Tq) if None not in (ex, wxx, Tq) and Tq else None
    else:
        out["coach_elbow_out_torso"] = None

    # --- desvio_lateral: cruce del balón con el aro (necesita aro y vista frontal/trasera) ---
    cross = (shot.get("ball") or {}).get("cross") or [None, None]
    if hoop and cross[0] is not None and view in ("front", "back"):
        out["coach_lateral_miss_diam"] = _r(abs(cross[0] - hoop[0]) / hoop[2])
    else:
        out["coach_lateral_miss_diam"] = None
    return out


# ---------------------------------------------------------------------------------------
# 2. Línea base del propio jugador
# ---------------------------------------------------------------------------------------


def robust_sd(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    if v.size < 2:
        return 0.0
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def baseline_values(key: str, session_shots: list[dict], history: list[dict], cfg: CoachConfig) -> tuple[
        np.ndarray, str]:
    """Valores de referencia para una métrica: historial (mejores tiros) o, si no hay, la propia sesión."""
    hist = [h for h in history if h["key"] == key]
    if cfg.baseline_prefer_made and any(h.get("made") is not None for h in hist):
        made = [h for h in hist if h.get("made")]
        if len(made) >= cfg.baseline_min_shots:
            hist = made
    if len(hist) >= cfg.baseline_min_shots:
        return np.array([h["value"] for h in hist], float), "historial"
    vals = [s for s in session_shots if (s.get("metrics") or {}).get(key) is not None]
    if cfg.baseline_prefer_made:
        made = [s for s in vals if s.get("made")]
        if len(made) >= cfg.min_shots:
            vals = made
    return np.array([s["metrics"][key] for s in vals], float), "sesion"


# ---------------------------------------------------------------------------------------
# 3. Detección
# ---------------------------------------------------------------------------------------


def required_count(n: int, cfg: CoachConfig) -> int:
    frac = cfg.min_frac_large if n >= cfg.large_series else cfg.min_frac_small
    return max(1, math.ceil(frac * n - 1e-9))


def _view_of(shots: list[dict], report: dict) -> str | None:
    views = [((s.get("view_estimate") or {}).get("view")) for s in shots]
    views = [v for v in views if v]
    if views:
        return max(set(views), key=views.count)
    return (report.get("view_estimate") or {}).get("view")


def reliability(fault: Fault, view: str | None, n_valid: int, n_total: int) -> tuple[float, list[str]]:
    notes = []
    r = 1.0
    if view not in fault.views:
        r *= 0.5
        names = {"side": "lateral", "front": "frontal", "back": "trasera", "diagonal": "diagonal"}
        notes.append(f"medido en vista {names.get(view, view or 'desconocida')}; para este fallo hace falta vista "
                     + " o ".join(names.get(v, v) for v in fault.views))
    if fault.always_orientative:
        r *= 0.6
        notes.append("con pose 2D no se ven los dedos: es una pista, no una certeza")
    if n_total and n_valid / n_total < 0.7:
        r *= 0.8
        notes.append(f"solo {n_valid} de {n_total} tiros tienen esta medida")
    return round(r, 2), notes


def _structural(fault: Fault, shot: dict, cfg: CoachConfig) -> bool | None:
    """Signos físicos independientes de la línea base. None si no se puede evaluar."""
    m = shot.get("metrics") or {}
    if fault.id == "timing_potencia":
        lag, drive = m.get("coach_wrist_rise_lag_s"), m.get("coach_knee_drive_at_release")
        if lag is None or drive is None:
            return None
        return lag > cfg.timing_lag_s and drive < cfg.timing_knee_drive_max
    if fault.id == "balon_lejos_cuerpo":
        b = m.get("coach_wrist_behind_head_torso")
        return None if b is None else b > cfg.behind_head_torso
    return None


def detect(shots: list[dict], history: list[dict], report: dict, cfg: CoachConfig) -> list[dict]:
    """Evalúa cada fallo. Devuelve una entrada por fallo con su estado y evidencia."""
    shots = [s for s in shots if s.get("included", True)]
    view = _view_of(shots, report)
    results = []
    for fault in FAULTS:
        evidence = []
        n_total = len(shots)
        best_valid = 0
        for sig in fault.signals:
            vals = np.array([(s.get("metrics") or {}).get(sig.key) for s in shots], dtype=float)
            ok = np.isfinite(vals)
            n = int(ok.sum())
            best_valid = max(best_valid, n)
            if n < cfg.min_shots:
                continue
            base_vals, base_src = baseline_values(sig.key, shots, history, cfg)
            if base_vals.size < cfg.min_shots:
                continue
            base = float(np.median(base_vals))
            sd = max(robust_sd(base_vals), sig.min_delta / cfg.z_threshold)
            dev = sig.direction * (vals[ok] - base)
            thr = max(cfg.z_threshold * sd, sig.min_delta)
            affected = int((dev > thr).sum())
            need = required_count(n, cfg)
            evidence.append({
                "kind": "linea_base", "signal": sig.key, "label": sig.label, "unit": sig.unit,
                "n_valid": n, "n_affected": affected, "n_required": need,
                "value_median": _r(float(np.median(vals[ok])), sig.nd + 1),
                "baseline": _r(base, sig.nd + 1), "baseline_source": base_src, "sd": _r(sd, sig.nd + 1),
                "effect": _r(float(np.median(dev[dev > thr])) / sd if affected else 0.0, 2),
                "detected": affected >= need,
            })
        if cfg.structural_rules:
            flags = [_structural(fault, s, cfg) for s in shots]
            flags = [f for f in flags if f is not None]
            if len(flags) >= cfg.min_shots:
                need = required_count(len(flags), cfg)
                aff = int(sum(flags))
                evidence.append({"kind": "patron", "signal": fault.id, "label": _pattern_label(fault, cfg),
                                 "n_valid": len(flags), "n_affected": aff, "n_required": need, "effect": 2.0,
                                 "detected": aff >= need})
                best_valid = max(best_valid, len(flags))
        rel, rel_notes = reliability(fault, view, best_valid, n_total)
        hits = [e for e in evidence if e["detected"]]
        if not evidence:
            status = "sin_datos"
        elif hits:
            status = "detectado"
        else:
            status = "no_detectado"
        score = 0.0
        if hits:
            frac = max(e["n_affected"] / e["n_valid"] for e in hits)
            eff = max(min(1.0, (e["effect"] or 0) / 2.0) for e in hits)
            score = round(fault.impact * rel * frac * max(eff, 0.5), 3)
        results.append({"fault_id": fault.id, "name": fault.name, "status": status, "score": score,
                        "reliability": rel, "reliability_notes": rel_notes, "view": view,
                        "evidence": evidence})
    return results


def _pattern_label(fault: Fault, cfg: CoachConfig) -> str:
    if fault.id == "timing_potencia":
        return (f"La muñeca empieza a subir más de {cfg.timing_lag_s * 1000:.0f} ms después de que las rodillas "
                f"empiecen a estirarse y en el release queda menos del {cfg.timing_knee_drive_max:.0%} del empuje "
                f"de piernas")
    if fault.id == "balon_lejos_cuerpo":
        return f"Muñeca más de {cfg.behind_head_torso:g} torsos por detrás de la línea de la cabeza"
    return "Patrón"


# ---------------------------------------------------------------------------------------
# 4. Prioridades, ejercicios y rutina
# ---------------------------------------------------------------------------------------


def shot_review(shots: list[dict], history: list[dict], cc: CoachConfig) -> list[dict]:
    """Cada métrica de cada tiro frente a la línea base del jugador (sin exigir repetición)."""
    from shotlab.faults import FAULTS

    out = []
    for fault in FAULTS:
        for sig in fault.signals:
            hist = np.array([h["value"] for h in history if h["key"] == sig.key], float)
            if hist.size < cc.min_shots:
                continue
            base = float(np.median(hist))
            sd = max(robust_sd(hist), sig.min_delta / cc.z_threshold)
            thr = max(cc.z_threshold * sd, sig.min_delta)
            for s in shots:
                v = (s.get("metrics") or {}).get(sig.key)
                if v is None:
                    continue
                dev = sig.direction * (v - base)
                out.append({"shot": s.get("index"), "fault_id": fault.id, "fault": fault.name, "signal": sig.key,
                            "label": sig.label, "unit": sig.unit, "value": _r(v, sig.nd + 1),
                            "baseline": _r(base, sig.nd + 1), "n_history": int(hist.size),
                            "deviates": bool(dev > thr), "z": _r(dev / sd, 2)})
    return out


def _evidence_text(e: dict) -> str:
    if e["kind"] == "patron":
        return f"{e['label']}: {e['n_affected']} de {e['n_valid']} tiros."
    unit = "" if not e["unit"] else (e["unit"] if e["unit"] == "°" else " " + e["unit"])
    src = "tus mejores tiros anteriores" if e["baseline_source"] == "historial" else "la mediana de esta sesión"
    return (f"{e['label']}: {e['n_affected']} de {e['n_valid']} tiros se alejan de lo habitual "
            f"(mediana {e['value_median']}{unit} frente a {e['baseline']}{unit} de {src}).")


def build_focus(report: dict, history: list[dict], cfg: Config, catalog: list | None = None) -> dict:
    from shotlab.drills import drills_for, mini_routine
    from shotlab.faults import FAULT_BY_ID

    cc = cfg.coach
    shots = [s for s in report.get("shots", []) if s.get("included", True)]
    focus: dict[str, Any] = {"version": 1, "disclaimer": DISCLAIMER, "n_shots": len(shots), "priorities": []}
    if len(shots) < cc.min_shots and history:
        # Un solo tiro (p. ej. un clip): no se puede hablar de fallos repetidos, pero sí de cómo se
        # compara este tiro con la forma habitual del jugador.
        focus["status"] = "tiro_individual"
        focus["message"] = ("Un fallo se define por repetirse en varios tiros; aquí se compara este tiro con tu "
                            "forma habitual (tus tiros anteriores).")
        focus["shot_review"] = shot_review(shots, history, cc)
        focus["checked"] = []
        return focus
    if len(shots) < cc.min_shots:
        focus["status"] = "insuficiente"
        focus["message"] = (f"Solo hay {len(shots)} tiro(s) válido(s): hacen falta al menos {cc.min_shots} "
                            f"para señalar un fallo con algo de fundamento.")
        focus["checked"] = []
        return focus
    results = detect(shots, history, report, cc)
    found = sorted([r for r in results if r["status"] == "detectado"], key=lambda r: -r["score"])
    focus["checked"] = [{k: r[k] for k in ("fault_id", "name", "status", "reliability")} for r in results]
    hist_sessions = len({h["session_dir"] for h in history})
    focus["baseline"] = {"history_sessions": hist_sessions, "history_shots": len(history)}
    height = (report.get("session") or {}).get("player_height_cm")
    level = "iniciación" if height and height < cc.child_height_cm else None
    for r in found[:cc.max_priorities]:
        fault = FAULT_BY_ID[r["fault_id"]]
        hits = [e for e in r["evidence"] if e["detected"]]
        notes = list(r["reliability_notes"])
        orientative = r["reliability"] < cc.min_reliability
        if fault.id in ("timing_potencia", "arco_plano") and height and height < cc.child_height_cm:
            notes.append("En niños, un tiro corto puede ser falta de fuerza y no de técnica: acércate al aro "
                         "hasta que el gesto salga cómodo antes de alejarte.")
        drills = drills_for(catalog or [], fault.id, level=level)[: cc.max_drills]
        focus["priorities"].append({
            "fault_id": fault.id, "name": fault.name, "why": fault.why, "score": r["score"],
            "reliability": r["reliability"], "orientative": orientative,
            "headline": ("Posible " if orientative else "") + fault.name.lower(),
            "evidence": hits, "evidence_text": [_evidence_text(e) for e in hits], "notes": notes,
            "drills": [{"id": d.id, "name": d.name, "steps": d.steps, "duration_min": d.duration_min,
                        "level": d.level, "needs_hoop": d.needs_hoop, "home_friendly": d.home_friendly,
                        "source_url": d.source_url, "draft": d.draft} for d in drills],
        })
    if focus["priorities"]:
        from shotlab.drills import Drill

        first = focus["priorities"][0]["drills"]
        extra = focus["priorities"][1]["drills"][:1] if len(focus["priorities"]) > 1 else []
        chosen = [Drill(**{k: d[k] for k in ("id", "name", "steps", "duration_min", "level", "needs_hoop",
                                            "home_friendly")}, fault_ids=[]) for d in (first[:2] + extra)]
        focus["routine"] = mini_routine(chosen, cc.routine_min, cc.max_drills) if chosen else None
        focus["status"] = "con_prioridades"
    else:
        focus["status"] = "sin_fallos"
        focus["message"] = ("No se ve ningún fallo claro que se repita en varios tiros respecto a tu forma habitual. "
                            "Sigue con tu rutina y vuelve a medir.")
    return focus


# ---------------------------------------------------------------------------------------
# Sesión: leer ficheros, calcular, escribir
# ---------------------------------------------------------------------------------------


def coach_session(sdir: Path, cfg: Config, write: bool = True) -> dict:
    """Calcula (o recalcula) el feedback de una sesión ya analizada, sin recalcular la pose."""
    from shotlab.drills import load_catalog
    from shotlab.storage import player_metric_history

    sdir = Path(sdir)
    rep_path = sdir / "report.json"
    if not rep_path.is_file():
        raise ValueError(f"{sdir} no tiene report.json: analízala primero")
    report = json.loads(rep_path.read_text(encoding="utf-8"))
    if (report.get("session") or {}).get("type") == "multi":
        raise ValueError("Es un grupo multicámara: ejecuta coach en la sesión de cada cámara")
    analysis_path = sdir / "analysis.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8")) if analysis_path.is_file() else report
    smooth = pd.read_parquet(sdir / "keypoints_smooth.parquet")
    ang = pd.read_parquet(sdir / "angles.parquet")
    side = (analysis.get("hand") or {}).get("side", "right")
    facing = -1 if (analysis.get("body_scale") or {}).get("facing") == "izquierda" else 1
    hoop = (report.get("session") or {}).get("hoop")
    for s in report.get("shots", []):
        view = (s.get("view_estimate") or {}).get("view") or (report.get("view_estimate") or {}).get("view")
        s.setdefault("metrics", {}).update(coach_features(s, smooth, ang, side, facing, view, hoop))
    ses = report.get("session") or {}
    keys = sorted({sig.key for f in FAULTS for sig in f.signals})
    history = player_metric_history(cfg.storage.db_path, ses.get("player", ""), keys, ses.get("recorded_at"),
                                    sdir.name, cfg.coach.baseline_sessions)
    catalog = load_catalog(cfg.coach.drills_path)
    focus = build_focus(report, history, cfg, catalog)
    parent = ses.get("parent")
    if parent and (sdir.parent / parent / "report.json").is_file():
        pf = (json.loads((sdir.parent / parent / "report.json").read_text(encoding="utf-8")).get("focus") or {})
        if pf.get("priorities"):
            p0 = pf["priorities"][0]
            focus["parent_priority"] = {"fault_id": p0["fault_id"], "name": p0["name"],
                                        "orientative": p0.get("orientative", False)}
            for r in focus.get("shot_review", []):
                r["is_parent_priority"] = r["fault_id"] == p0["fault_id"]
    report["focus"] = focus
    report["observations"] = focus_observations(focus) + [
        o for o in report.get("observations", []) if o.get("kind") != "focus"]
    if write:
        rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=_json_default),
                            encoding="utf-8")
        if analysis_path.is_file() and analysis is not report:
            by_idx = {s["index"]: s for s in report["shots"]}
            for s in analysis.get("shots", []):
                if s["index"] in by_idx:
                    s["metrics"] = by_idx[s["index"]]["metrics"]
            analysis["focus"] = focus
            analysis_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False, default=_json_default),
                                     encoding="utf-8")
        if cfg.storage.enabled and not (report.get("session") or {}).get("clips"):
            from shotlab.storage import save_session_dir

            try:
                save_session_dir(cfg.storage.db_path, sdir)
            except Exception as e:  # noqa: BLE001 - la BD es un volcado
                focus.setdefault("warnings", []).append(f"No se pudo guardar en la base de datos: {e}")
    return focus


def focus_observations(focus: dict) -> list[dict[str, str]]:
    """Líneas de "Prioridad de la sesión" para el resumen del informe (van al principio)."""
    out = []
    for i, p in enumerate(focus.get("priorities", []), start=1):
        rel = " (orientativo)" if p["orientative"] else ""
        drills = ", ".join(d["name"] for d in p["drills"][:2])
        txt = f"Prioridad {i} de la sesión: {p['name'].lower()}{rel}. " + (p["evidence_text"][0] if p["evidence_text"] else "")
        if drills:
            txt += f" Ejercicios: {drills}."
        out.append({"level": "warn" if not p["orientative"] else "info", "text": txt, "kind": "focus"})
    if focus.get("status") == "tiro_individual":
        dev = [r for r in focus.get("shot_review", []) if r["deviates"]]
        pp = focus.get("parent_priority")
        txt = ("Este tiro frente a tu forma habitual: " + (
            "se desvía en " + ", ".join(sorted({r["label"].lower() for r in dev})) if dev else "sin desviaciones claras")
               + ".")
        if pp and any(r.get("is_parent_priority") for r in dev):
            txt += f" Coincide con la prioridad del vídeo completo ({pp['name'].lower()})."
        out.append({"level": "warn" if dev else "ok", "text": txt, "kind": "focus"})
    if not out and focus.get("status") == "sin_fallos":
        out.append({"level": "ok", "text": "Prioridad de la sesión: ningún fallo claro que se repita; sigue igual.",
                    "kind": "focus"})
    return out


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"no serializable: {type(o)}")


def format_focus(focus: dict) -> str:
    """Texto para la consola."""
    lines = ["", "Qué trabajar:"]
    if focus.get("status") in ("insuficiente", "sin_fallos", "tiro_individual"):
        lines.append(f"  · {focus.get('message')}")
    for r in focus.get("shot_review", []):
        if r["deviates"]:
            lines.append(f"     - {r['label']}: {r['value']} frente a {r['baseline']} habitual ({r['fault'].lower()})")
    for i, p in enumerate(focus.get("priorities", []), start=1):
        rel = " (orientativo, fiabilidad baja)" if p["orientative"] else ""
        lines.append(f"  {i}. {p['name']}{rel}")
        for e in p["evidence_text"]:
            lines.append(f"     - {e}")
        for n in p["notes"]:
            lines.append(f"     ⚠ {n}")
        for d in p["drills"]:
            lines.append(f"     → {d['name']} ({d['duration_min']:g} min){' [borrador]' if d['draft'] else ''}")
    r = focus.get("routine")
    if r:
        lines.append(f"  Mini-rutina (~{r['total_min']:g} min): "
                     + " · ".join(f"{b['min']:g}' {b['what'][:40]}" for b in r["blocks"]))
    lines.append(f"  {focus.get('disclaimer', DISCLAIMER)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# Evolución del fallo prioritario entre sesiones (perfil del jugador, fase 4 + 5)
# ---------------------------------------------------------------------------------------


def priority_trend(sessions: list[dict], history: list[dict]) -> dict | None:
    """¿Ha mejorado el fallo prioritario de una sesión en la siguiente?

    `sessions`: [{session_dir, recorded_at, focus}] en orden cronológico.
    `history`: filas de `storage.history` (media por sesión y métrica).
    Compara la última sesión con la anterior que tenía una prioridad. Si la prioridad es
    de la última sesión, devuelve el estado "pendiente" (se medirá en la próxima).
    """
    from shotlab.faults import FAULT_BY_ID

    with_prio = [s for s in sessions if (s.get("focus") or {}).get("priorities")]
    if not with_prio:
        return None
    src = with_prio[-1]
    later = [s for s in sessions if s["recorded_at"] > src["recorded_at"]
             or (s["recorded_at"] == src["recorded_at"] and s["session_dir"] > src["session_dir"])]
    prio = src["focus"]["priorities"][0]
    fault = FAULT_BY_ID.get(prio["fault_id"])
    if fault is None:
        return None
    # La métrica a seguir: la primera de la evidencia con línea base, o la primera señal del fallo con datos
    keys = [e["signal"] for e in prio.get("evidence", []) if e.get("kind") == "linea_base"]
    keys += [s.key for s in fault.signals]
    by = {(h["session_dir"], h["key"]): h for h in history}
    sig = next((s for k in keys for s in fault.signals if s.key == k
                and (src["session_dir"], k) in by), None) or fault.signals[0]
    out = {"fault_id": fault.id, "name": fault.name, "from_session": src["session_dir"],
           "from_date": src["recorded_at"], "signal": sig.key, "label": sig.label, "unit": sig.unit,
           "nd": sig.nd, "direction": sig.direction, "orientative": prio.get("orientative", False)}
    if not later:
        return {**out, "status": "pendiente",
                "text": f"Prioridad actual: {fault.name.lower()}. Se verá si mejora en la próxima sesión."}
    dst = later[-1]
    still = any(c.get("fault_id") == fault.id and c.get("status") == "detectado"
                for c in (dst.get("focus") or {}).get("checked", []))
    prev_v = (by.get((src["session_dir"], sig.key)) or {}).get("mean")
    last_v = (by.get((dst["session_dir"], sig.key)) or {}).get("mean")
    out.update(to_session=dst["session_dir"], to_date=dst["recorded_at"], prev_value=prev_v, last_value=last_v,
               still_detected=still)
    if prev_v is None or last_v is None:
        status = "mejorado" if (dst.get("focus") or {}).get("checked") and not still else "sin_datos"
    else:
        change = sig.direction * (last_v - prev_v)
        if change < -sig.min_delta:
            status = "mejorado"
        elif change > sig.min_delta:
            status = "empeorado"
        else:
            status = "se_mantiene" if still else "mejorado"
    words = {"mejorado": "ha mejorado", "empeorado": "ha empeorado", "se_mantiene": "se mantiene",
             "sin_datos": "no se puede comparar (falta la medida en la última sesión)"}
    fmt = (lambda v: f"{v:.{sig.nd}f}".replace(".", ",")) if sig.nd >= 0 else str
    detail = (f" ({sig.label.lower()}: {fmt(prev_v)} → {fmt(last_v)}{'' if not sig.unit else ' ' + sig.unit})"
              if prev_v is not None and last_v is not None else "")
    out.update(status=status, text=f"{fault.name}: {words[status]}{detail}.")
    return out
