"""Informe: valoración de métricas, consistencia entre tiros, resumen en frases y gráficas PNG.

Estados de una métrica (se muestran con símbolo + texto, nunca solo con color):
- ok      ✓ dentro del rango orientativo
- near    ~ fuera, pero a menos de `reference.near_margin`
- out     ✗ fuera del rango
- na      — no medible (escorzo/oclusión) o sin dato
- info    sin rango de referencia (solo cuenta su consistencia)
- approx  ≈ ángulo medido en una vista no lateral: valor aproximado, sin veredicto
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shotlab.config import Config, ReferenceConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MetricDef:
    key: str
    label: str
    unit: str
    nd: int
    ref_field: str | None = None
    sd_field: str | None = None
    hint_low: str = ""
    hint_high: str = ""


# Explicación breve de cada métrica para las gráficas y tablas: qué mide y cómo leerla.
EXPLAIN: dict[str, str] = {
    "elbow_at_release_deg": ("Cuánto está estirado el brazo de tiro al soltar el balón (180° = brazo recto). "
                             "Casi estirado hace el tiro más largo y repetible; más bajo suele indicar que el "
                             "brazo empuja en lugar de terminar el gesto."),
    "elbow_set_point_deg": ("Ángulo del codo con el balón armado, justo antes de empujar hacia arriba. Alrededor de "
                            "90° (la 'L') es lo habitual; muy cerrado o muy abierto cambia la dirección del tiro."),
    "knee_flexion_deg": ("Cuánto se doblan las rodillas al cargar. Las piernas dan la fuerza del tiro: con poca "
                         "flexión el brazo tiene que compensar, y con demasiada se pierde ritmo."),
    "trunk_lean_at_release_deg": ("Inclinación del tronco al soltar (0° = recto; positivo = hacia delante, negativo "
                                  "= hacia atrás). Subir recto ayuda a que el tiro salga igual cada vez."),
    "launch_angle_deg": ("Ángulo con que sale el balón respecto al suelo. Con más arco el aro 'se ve' más grande "
                         "al caer; muy bombeado exige más fuerza y precisión."),
    "launch_speed_ms": ("Velocidad del balón al salir de la mano. Depende de la distancia: compárala solo entre "
                        "tiros desde el mismo sitio."),
    "release_height_rel_stature": ("Altura de la mano al soltar, en proporción a tu estatura (1,0 = a la altura de "
                                   "tu cabeza). Lo importante es que sea constante; depende del tipo de tiro."),
    "load_to_release_s": ("Tiempo desde que empiezas a cargar hasta que sueltas el balón. Un gesto rápido y "
                          "siempre igual es mejor que uno lento o irregular."),
    "rise_duration_s": "Tiempo de la subida: desde las rodillas más dobladas hasta soltar el balón.",
    "coach_wrist_rise_lag_s": ("Cuánto tarda la muñeca en empezar a subir después de que las rodillas empiecen a "
                               "estirarse. Negativo o cerca de 0 = piernas y brazos a la vez (bien); positivo = el "
                               "balón sube tarde y se pierde la fuerza de las piernas."),
    "coach_knee_drive_at_release": ("Cuánto empuje de piernas queda en el momento de soltar (1 = todavía empujando, "
                                    "0 = las piernas ya terminaron). Muy bajo indica piernas y brazos desconectados."),
    "coach_landing_drift_torso": ("Cuánto te desplazas entre el inicio y el final del tiro (en 'torsos'). Lo ideal "
                                  "es caer cerca de donde despegas."),
    "coach_wrist_forward_max_torso": ("Separación máxima de la muñeca respecto a los hombros mientras sube el balón. "
                                      "Más separado = balón lejos del cuerpo."),
    "coach_wrist_behind_head_torso": "Cuánto queda la muñeca por detrás de la cabeza al armar (0 = nada).",
    "height_cm": "Tu estatura registrada en cada sesión: sirve para comparar sesiones mientras creces.",
    "made_pct": "Porcentaje de tiros que entran, entre los que tienen resultado conocido.",
}


METRICS: tuple[MetricDef, ...] = (
    MetricDef("elbow_at_release_deg", "Codo en el release", "°", 0, "elbow_at_release_deg", "sd_elbow_at_release_deg",
              hint_low="el brazo no llega a extenderse del todo al soltar"),
    MetricDef("elbow_set_point_deg", "Codo en el set point", "°", 0, "elbow_set_point_deg", "sd_elbow_set_point_deg",
              hint_low="codo muy cerrado al armar", hint_high="codo muy abierto al armar (empuja más que lanza)"),
    MetricDef("knee_flexion_deg", "Flexión de rodillas", "°", 0, "knee_flexion_deg", "sd_knee_flexion_deg",
              hint_low="usa poco las piernas: el tiro sale sobre todo del brazo",
              hint_high="se hunde mucho: puede perder ritmo"),
    MetricDef("trunk_lean_at_release_deg", "Tronco en el release", "°", 0, "trunk_lean_at_release_deg",
              "sd_trunk_lean_at_release_deg", hint_low="se echa hacia atrás al soltar",
              hint_high="se inclina hacia delante al soltar"),
    MetricDef("launch_angle_deg", "Ángulo de salida del balón", "°", 0, "launch_angle_deg", "sd_launch_angle_deg",
              hint_low="trayectoria plana: el balón entra con poco ángulo en el aro",
              hint_high="trayectoria muy bombeada: necesita más fuerza y precisión"),
    MetricDef("launch_speed_ms", "Velocidad de salida del balón", "m/s", 1, None, "sd_launch_speed_ms"),
    MetricDef("release_height_rel_stature", "Altura del release", "× estatura", 2, None,
              "sd_release_height_rel_stature"),
    MetricDef("load_to_release_s", "Tiempo carga → release", "s", 2, None, "sd_load_to_release_s"),
    MetricDef("rise_duration_s", "Duración de la subida", "s", 2, None, "sd_rise_duration_s"),
)
METRIC_BY_KEY = {m.key: m for m in METRICS}


def _ref(cfg: ReferenceConfig, name: str | None) -> tuple[float, float] | None:
    if not name:
        return None
    v = getattr(cfg, name, None)
    if not v or len(v) < 2:
        return None
    return float(v[0]), float(v[1])


def assess_value(value: float | None, ref: tuple[float, float] | None, margin: float) -> str:
    if value is None or not np.isfinite(value):
        return "na"
    if ref is None:
        return "info"
    lo, hi = ref
    if lo <= value <= hi:
        return "ok"
    if lo - margin <= value <= hi + margin:
        return "near"
    return "out"


def consistency_rating(sd: float | None, thr: tuple[float, float] | None) -> str | None:
    if sd is None or thr is None:
        return None
    good, ok = thr
    if sd <= good:
        return "buena"
    if sd <= ok:
        return "aceptable"
    return "irregular"


def _fmt(v: float | None, nd: int) -> str:
    return "—" if v is None else f"{v:.{nd}f}".replace(".", ",")


def build_report(analysis: dict[str, Any], cfg: Config) -> dict[str, Any]:
    """Añade valoraciones, consistencia y observaciones a los datos de `analysis.json`."""
    rc = cfg.reference
    shots = analysis.get("shots", [])
    for s in shots:
        s["included"] = bool(s.get("confidence", 0) >= rc.min_shot_confidence)
        s["assessment"] = {}
        side_view = ((s.get("view_estimate") or {}).get("view") or "side") == "side"
        for md in METRICS:
            v = (s.get("metrics") or {}).get(md.key)
            st = assess_value(v, _ref(rc, md.ref_field), rc.near_margin)
            if not side_view and md.unit == "°" and st in ("ok", "near", "out"):
                st = "approx"
            s["assessment"][md.key] = st

    included = [s for s in shots if s["included"]]
    consistency: dict[str, Any] = {}
    for md in METRICS:
        vals = [s["metrics"].get(md.key) for s in included if s["metrics"].get(md.key) is not None]
        mean = float(np.mean(vals)) if vals else None
        sd = float(np.std(vals, ddof=1)) if len(vals) >= 2 else None
        consistency[md.key] = {
            "label": md.label,
            "unit": md.unit,
            "n": len(vals),
            "mean": None if mean is None else round(mean, md.nd + 2),
            "sd": None if sd is None else round(sd, md.nd + 2),
            "rating": consistency_rating(sd, _ref(rc, md.sd_field)) if len(vals) >= 3 else None,
            "reference": _ref(rc, md.ref_field),
            "assessment_mean": ("approx" if any(s["assessment"][md.key] == "approx" for s in included)
                                else assess_value(mean, _ref(rc, md.ref_field), rc.near_margin)),
        }

    report = dict(analysis)
    report["consistency"] = consistency
    report["metric_defs"] = [
        {"key": md.key, "label": md.label, "unit": md.unit, "nd": md.nd, "reference": _ref(rc, md.ref_field),
         "explain": EXPLAIN.get(md.key, "")}
        for md in METRICS
    ]
    report["observations"] = observations(analysis, shots, included, consistency, cfg)
    return report


ARM_HIDDEN = 0.4
ARM_SEEN = 0.7
HAND_CONFLICT_CONF = 0.5
_ARM = {"right": "derecho", "left": "izquierdo"}
_HAND = {"right": "derecha", "left": "izquierda"}


def hand_observations(analysis: dict) -> list[dict[str, str]]:
    """Avisos de cámara lateral en el lado contrario al brazo que tira y de mano de tiro dudosa."""
    hand = analysis.get("hand") or {}
    side = hand.get("side")
    if side not in _ARM:
        return []
    other = "left" if side == "right" else "right"
    vis = analysis.get("arm_visibility") or {}
    declared_side = (analysis.get("session") or {}).get("view") == "side"
    if declared_side and vis.get(side, 1) < ARM_HIDDEN and vis.get(other, 0) >= ARM_SEEN:
        return [{"level": "bad", "text":
                 f"La cámara lateral está en el lado contrario al brazo que tira: el {_ARM[side]} solo se ve en el "
                 f"{vis[side]:.0%} de los fotogramas del tiro. No te fíes de las medidas de codo, muñeca ni salida, y "
                 f"reprocesar no lo arregla: la próxima vez, graba desde la {_HAND[side]} del jugador."}]
    if hand.get("source") != "auto":
        return []
    cams = [c for c in analysis.get("camera_hands") or []
            if c["side"] == other and (c.get("confidence") or 0) >= HAND_CONFLICT_CONF
            and c["confidence"] > (hand.get("confidence") or 0)]
    if cams:
        return [{"level": "bad", "text":
                 f"Las cámaras no coinciden en la mano de tiro: se ha medido el brazo {_ARM[side]}, pero la cámara "
                 f"{cams[0]['camera']} apunta a que tira con la {_HAND[other]}. Si es así, estas medidas son del brazo "
                 f"de apoyo: confirma la mano en «Corregir mano, aro y resultado»."}]
    if declared_side and vis.get(other, 1) < ARM_HIDDEN and vis.get(side, 0) >= ARM_SEEN:
        return [{"level": "warn", "text":
                 f"Solo se ve bien el brazo {_ARM[side]}, y es el que se ha medido. Si tira con la {_HAND[other]}, las "
                 f"medidas son del brazo de apoyo: confirma la mano en «Corregir mano, aro y resultado»."}]
    return []


def observations(analysis: dict, shots: list[dict], included: list[dict], consistency: dict,
                 cfg: Config) -> list[dict[str, str]]:
    """Frases de resumen, de más a menos importante. level: bad | warn | ok | info."""
    rc = cfg.reference
    out: list[dict[str, str]] = []
    names = {"side": "lateral", "diagonal": "diagonal", "front": "frontal", "back": "trasera"}

    bk = analysis.get("baskets") or []
    if bk:
        n_made = sum(1 for b in bk if b["made"])
        loose = sum(1 for b in bk if b["shot"] is None)
        out.append({"level": "info", "text":
                    f"Canastas vistas en el vídeo: {n_made} de {len(bk)} llegadas del balón al aro"
                    + (f" ({loose} sin un tiro detectado: la pose no lo reconoció)" if loose else "") + "."})

    if not shots:
        out.append({"level": "warn", "text": "No se ha detectado ningún tiro en el vídeo."})
        return out

    excluded = len(shots) - len(included)
    txt = f"{len(shots)} tiro{'s' if len(shots) != 1 else ''} detectado{'s' if len(shots) != 1 else ''}"
    if excluded:
        txt += (f"; {excluded} con confianza baja (< {rc.min_shot_confidence:.1f}) que no cuentan en medias "
                f"ni consistencia")
    out.append({"level": "info", "text": txt + "."})

    out += hand_observations(analysis)

    # Un resultado indicado a mano cuenta aunque la pose del tiro sea dudosa: lo ha visto una persona
    known = [x for x in shots if x.get("made") is not None
             and (x in included or str(x.get("made_source") or "").startswith("manual"))]
    if known:
        n_made = sum(1 for x in known if x["made"])
        pct = 100 * n_made / len(known)
        unknown = len(shots) - len(known)
        out.append({"level": "ok" if pct >= 50 else "info", "text":
                    f"Aciertos: {n_made} de {len(known)} ({pct:.0f} %)"
                    + (f"; {unknown} sin determinar" if unknown else "") + "."})
    elif not analysis.get("baskets"):
        marked = any((analysis.get("session") or {}).get(k) for k in ("hoop", "hoop_marks"))
        if marked:
            out.append({"level": "info", "text":
                        "Con el aro marcado, tampoco se ve si el balón entra. Indica el resultado de cada tiro en "
                        "«Corregir mano, aro y resultado»."})
        elif any((x.get("ball") or {}).get("detected") for x in shots):
            out.append({"level": "info", "text":
                        "No se sabe si los tiros entraron. En la web, abre «Corregir mano, aro y resultado» y marca "
                        "el aro o indica el resultado de cada tiro."})

    ve = analysis.get("view_estimate") or {}
    if ve.get("view") and ve["view"] != "side":
        yaw = (f" (jugador girado ~{ve['yaw_deg']:.0f}° respecto a la cámara)"
               if ve.get("yaw_deg") is not None else "")
        out.append({"level": "warn", "text":
                    f"Vídeo en vista {names.get(ve['view'], ve['view'])}{yaw}. Para medir bien codo y rodillas, graba de lado (90°)."})
    fps = (analysis.get("session") or {}).get("fps")
    if fps and fps < cfg.video.min_reliable_fps:
        out.append({"level": "warn", "text":
                    f"Vídeo a {fps:g} fps: los tiempos y el instante del release son aproximados (±{1000 / fps / 2:.0f} ms). "
                    f"Graba a 60 fps o más."})

    for md in METRICS:
        c = consistency[md.key]
        ref = c["reference"]
        n_total = len(included)
        if c["n"] == 0:
            if ref is not None and n_total:
                out.append({"level": "info", "text":
                            f"{md.label}: no se puede medir en este vídeo (escorzo u oclusión)."})
            continue
        unit = "" if md.unit == "s" else (md.unit if md.unit.startswith("°") else f" {md.unit}")
        mean_txt = f"{_fmt(c['mean'], md.nd)}{unit}" + (" s" if md.unit == "s" else "")
        if ref is not None and any(s["assessment"][md.key] == "approx" for s in included):
            lo, hi = ref
            out.append({"level": "info", "text":
                        f"{md.label}: {mean_txt} de media (aproximado: vista no lateral, sin valorar frente al "
                        f"rango orientativo {_fmt(lo, 0)}–{_fmt(hi, 0)}{md.unit})."})
        elif ref is not None:
            statuses = [s["assessment"][md.key] for s in included if s["assessment"][md.key] != "na"]
            n_ok = sum(st == "ok" for st in statuses)
            lo, hi = ref
            base = (f"{md.label}: {mean_txt} de media; {n_ok} de {len(statuses)} tiros en el rango orientativo "
                    f"({_fmt(lo, 0)}–{_fmt(hi, 0)}{md.unit}).")
            level = "ok" if n_ok == len(statuses) else ("warn" if n_ok >= len(statuses) / 2 else "bad")
            if level != "ok" and c["mean"] is not None:
                hint = md.hint_low if c["mean"] < lo else (md.hint_high if c["mean"] > hi else "")
                if hint:
                    base += f" Posible causa: {hint}."
            out.append({"level": level, "text": base})
        if c["rating"]:
            sd_unit = md.unit if md.unit.startswith("°") else f" {md.unit}"
            level = {"buena": "ok", "aceptable": "info", "irregular": "warn"}[c["rating"]]
            out.append({"level": level, "text":
                        f"Consistencia de {md.label.lower()}: {c['rating']} "
                        f"(desviación entre tiros {_fmt(c['sd'], md.nd + 1)}{sd_unit})."})
    order = {"bad": 0, "warn": 1, "ok": 2, "info": 3}
    first = out[:1]
    rest = sorted(out[1:], key=lambda o: order[o["level"]])
    return first + rest


# ----------------------------------------------------------------------------------------
# Gráficas
# ----------------------------------------------------------------------------------------

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES = "#257de0"
SHOT_LINE = "#a6a6a6"
BAND = "#ececec"


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelsize=9)


def plot_aligned(ang: pd.DataFrame, shots: list[dict], cfg: Config, path: Path) -> Path | None:
    """Codo, rodilla y altura de la muñeca de cada tiro, alineados en el release (t = 0)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rc = cfg.reference
    panels = [
        ("elbow", "elbow_ok", "Codo de tiro (°)", _ref(rc, "elbow_at_release_deg")),
        ("knee", "knee_ok", "Rodillas (°)", None),
        ("wrist_h_floor_rel", None, "Altura de la muñeca (× estatura)", None),
    ]
    use = [s for s in shots if s.get("included", True)]
    if not use:
        return None
    grid = np.linspace(-1.2, 0.6, 181)
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, 8.2), sharex=True, dpi=130)
    fig.patch.set_facecolor("white")
    starts = [s["start"]["t"] - s["release"]["t"] for s in use]
    loads = [s["load_end"]["t"] - s["release"]["t"] for s in use]
    t_all = ang["t"].to_numpy(float)
    for ax, (col, ok_col, title, ref) in zip(axes, panels):
        _style(ax)
        if col not in ang:
            continue
        mean_stack = []
        for s in use:
            tr = s["release"]["t"]
            v = ang[col].to_numpy(float)
            ok = ang[ok_col].to_numpy(bool) if ok_col and ok_col in ang else np.ones(len(v), bool)
            x = t_all - tr
            m = (x >= grid[0] - 0.1) & (x <= grid[-1] + 0.1)
            if m.sum() < 3:
                continue
            xs, vs, oks = x[m], v[m], ok[m]
            reliable = np.where(oks, vs, np.nan)
            unreliable = np.where(~oks, vs, np.nan)
            ax.plot(xs, reliable, color=SHOT_LINE, linewidth=1.2, solid_capstyle="round")
            ax.plot(xs, unreliable, color=SHOT_LINE, linewidth=1.0, linestyle=(0, (1, 2)), alpha=0.8)
            mean_stack.append(np.interp(grid, xs, reliable, left=np.nan, right=np.nan))
        if mean_stack:
            with np.errstate(all="ignore"):
                import warnings

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    stack = np.vstack(mean_stack)
                    mean = np.nanmean(stack, axis=0)
                    need = max(1, int(np.ceil(0.67 * len(mean_stack))))
                    mean[np.isfinite(stack).sum(axis=0) < need] = np.nan
            ax.plot(grid, mean, color=SERIES, linewidth=2.2, solid_capstyle="round")
        if ref is not None:
            ax.fill_between([-0.12, 0.12], ref[0], ref[1], color="#d9d9d9", zorder=0, linewidth=0)
            ax.annotate("rango orientativo\nen el release", xy=(0.12, (ref[0] + ref[1]) / 2),
                        xytext=(0.2, ref[0] - 0.35 * (ref[1] - ref[0]) - 20), fontsize=8, color=TEXT_2,
                        va="top", arrowprops={"arrowstyle": "-", "color": "#9e9e9e", "linewidth": 0.8})
        ax.axvline(0, color=TEXT, linewidth=1.0)
        ax.axvspan(float(np.median(starts)), float(np.median(loads)), color="#f5f5f5", zorder=0)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=6)
    axes[0].text(0, 1.02, "release", transform=axes[0].get_xaxis_transform(), ha="center", va="bottom",
                 fontsize=8, color=TEXT)
    mid_load = (np.median(starts) + np.median(loads)) / 2
    axes[0].text(mid_load, 1.02, "carga", transform=axes[0].get_xaxis_transform(), ha="center", va="bottom",
                 fontsize=8, color=TEXT_2)
    axes[-1].set_xlabel("Tiempo respecto al release (s)", fontsize=9, color=TEXT_2)
    axes[-1].set_xlim(grid[0], grid[-1])
    fig.suptitle("Cada línea gris es un tiro; la azul, la media. Punteado: ángulo en escorzo (no fiable).",
                 fontsize=9, color=TEXT_2, x=0.02, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def plot_consistency(report: dict, cfg: Config, path: Path) -> Path | None:
    """Valor de cada métrica tiro a tiro (una mini-gráfica por métrica) con su rango orientativo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shots = [s for s in report.get("shots", []) if s.get("included")]
    mdefs = [md for md in METRICS if report["consistency"][md.key]["n"] >= 1]
    if not shots or not mdefs:
        return None
    ncol = 2
    nrow = int(np.ceil(len(mdefs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.5, 2.3 * nrow), dpi=130, squeeze=False)
    fig.patch.set_facecolor("white")
    idx = [s["index"] for s in shots]
    for ax, md in zip(axes.flat, mdefs):
        _style(ax)
        vals = [s["metrics"].get(md.key) for s in shots]
        xs = [i for i, v in zip(idx, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        ref = _ref(cfg.reference, md.ref_field)
        if ref is not None:
            ax.axhspan(ref[0], ref[1], color=BAND, zorder=0)
        c = report["consistency"][md.key]
        if c["mean"] is not None:
            ax.axhline(c["mean"], color=SERIES, linewidth=1.2, linestyle="--")
        ax.plot(xs, ys, linestyle="none", marker="o", markersize=7, color=SERIES,
                markeredgecolor="white", markeredgewidth=1.5)
        unit = f" ({md.unit})" if md.unit else ""
        title = f"{md.label}{unit}"
        if c["sd"] is not None:
            title += f"\nDE {_fmt(c['sd'], md.nd + 1)}" + (f" · {c['rating']}" if c["rating"] else "")
        ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)
        span_min = None
        thr = _ref(cfg.reference, md.sd_field)
        if thr is not None:
            span_min = 4 * thr[1]
        if ys and span_min:
            lo_v = min(ys + ([ref[0]] if ref else []))
            hi_v = max(ys + ([ref[1]] if ref else []))
            mid = (lo_v + hi_v) / 2
            half = max((hi_v - lo_v) / 2 * 1.25, span_min / 2)
            ax.set_ylim(mid - half, mid + half)
        ax.set_xticks(idx)
        ax.set_xticklabels([f"#{i}" for i in idx])
        ax.margins(x=0.15)
    for ax in list(axes.flat)[len(mdefs):]:
        ax.axis("off")
    fig.suptitle("Tiro a tiro. Banda gris: rango orientativo; línea discontinua: media.",
                 fontsize=9, color=TEXT_2, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def write_report(sdir: Path, analysis: dict, ang: pd.DataFrame, cfg: Config, write_json) -> dict:
    report = build_report(analysis, cfg)
    plots = sdir / "plots"
    plots.mkdir(exist_ok=True)
    for old in plots.glob("*.png"):
        if not old.name.startswith("0_"):  # 0_marcar_aro.png lo genera hoop-grid: se conserva
            old.unlink()
    try:
        plot_aligned(ang, report["shots"], cfg, plots / "1_angulos_alineados.png")
        plot_consistency(report, cfg, plots / "2_consistencia.png")
    except Exception as e:  # una gráfica fallida no debe tirar el análisis
        log.warning("No se pudieron generar las gráficas: %s", e)
        report.setdefault("warnings", []).append(f"No se pudieron generar las gráficas: {e}")
    write_json(sdir / "report.json", report)
    return report
