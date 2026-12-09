"""Fase 5: catálogo de ejercicios (drills) y mini-rutinas.

El catálogo vive en `data/drills.json` (FUERA de git: se construye a partir de las
publicaciones guardadas del usuario). `drills build` genera un BORRADOR seleccionando,
para cada fallo, publicaciones candidatas por etiqueta y palabras clave. Las
descripciones (`steps`) quedan vacías o como borrador: se escriben a mano, con
palabras propias, nunca copiadas de la publicación.

Formato de cada ejercicio:
    id, fault_ids, name, steps, duration_min, level, needs_hoop, home_friendly,
    source_code, source_url, draft
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from shotlab.faults import FAULT_BY_ID, FAULTS

LEVELS = ("iniciación", "intermedio", "avanzado")
REQUIRED = ("id", "fault_ids", "name", "steps", "duration_min", "level", "needs_hoop", "home_friendly")


@dataclass
class Drill:
    id: str
    fault_ids: list[str]
    name: str
    steps: str
    duration_min: float
    level: str
    needs_hoop: bool
    home_friendly: bool
    source_code: str | None = None
    source_url: str | None = None
    draft: bool = False
    """True mientras nadie ha revisado y escrito la descripción a mano."""
    extra: dict[str, Any] = field(default_factory=dict)


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", t)


def _slug(text: str, n: int = 28) -> str:
    return re.sub(r"[^a-z0-9]+", "-", _norm(text)).strip("-")[:n].strip("-") or "x"


# ---------------------------------------------------------------------------------------
# Construcción del borrador desde las publicaciones guardadas
# ---------------------------------------------------------------------------------------

HOOP_WORDS = ("aro", "canasta", "tablero", "rebote", "triple", "media distancia", "tiro libre", "bandeja")
HOME_WORDS = ("en casa", "pared", "silla", "sin aro", "sin canasta", "tumbado", "sentado", "techo",
              "espacio reducido", "salón")


def _text_of(reel: dict) -> str:
    parts = [reel.get("title", ""), reel.get("summary", ""), " ".join(reel.get("tags") or [])]
    for e in reel.get("exercises") or []:
        parts += [e.get("nombre", ""), e.get("detalle", "")]
    return _norm(" ".join(parts))


SHOOTING_TAGS = {"mecánica de tiro", "colocación de manos", "tiro libre", "técnica de tiro", "tiro",
                 "recepción y tiro", "tiro tras bote", "tiro lejano", "equilibrio", "piernas y potencia"}


def is_shooting(reel: dict) -> bool:
    """Publicación de baloncesto que trata del tiro (no solo bote, defensa o físico)."""
    if not reel.get("basket"):
        return False
    tags = set(reel.get("tags") or [])
    title = _norm(reel.get("title", ""))
    return bool(tags & SHOOTING_TAGS) or "tiro" in title or "lanzamiento" in title


def score_reel(reel: dict, fault) -> int:
    """Puntuación de una publicación como fuente de ejercicios para un fallo."""
    if not is_shooting(reel):
        return 0
    txt = _text_of(reel)
    tags = set(reel.get("tags") or [])
    s = sum(2 for t in fault.tags if t in tags)
    s += sum(3 for k in fault.keywords if _norm(k) in txt)
    if "ejercicio" in tags:
        s += 1
    return s


def _exercise_score(ex: dict, fault) -> int:
    txt = _norm(ex.get("nombre", "") + " " + ex.get("detalle", ""))
    return sum(1 for k in fault.keywords if _norm(k) in txt)


def build_draft(reels: list[dict], per_fault: int = 6, per_reel: int = 2, min_score: int = 4) -> list[Drill]:
    """Borrador de catálogo: para cada fallo, los ejercicios de las publicaciones más afines.

    No copia descripciones: `steps` queda vacío y `draft=True` hasta que se revise a mano.
    """
    drills: dict[str, Drill] = {}
    for fault in FAULTS:
        ranked = sorted(((score_reel(r, fault), r) for r in reels), key=lambda x: (-x[0], x[1].get("n", 0)))
        for score, reel in [x for x in ranked if x[0] >= min_score][:per_fault]:
            exs = reel.get("exercises") or []
            matching = [e for e in exs if _exercise_score(e, fault) > 0]
            exs = sorted(matching, key=lambda e: -_exercise_score(e, fault))[:per_reel] if matching else exs[:1]
            txt = _text_of(reel)
            for k, ex in enumerate(exs):
                did = f"{_slug(ex.get('nombre', 'ejercicio'))}-{reel.get('code', 'x')[:6].lower()}-{k}"
                if did in drills:
                    if fault.id not in drills[did].fault_ids:
                        drills[did].fault_ids.append(fault.id)
                    continue
                ex_txt = _norm(ex.get("nombre", "") + " " + ex.get("detalle", ""))
                level = reel.get("level") if reel.get("level") in LEVELS else "intermedio"
                drills[did] = Drill(
                    id=did,
                    fault_ids=[fault.id],
                    name=(ex.get("nombre") or "Ejercicio")[:80],
                    steps="",
                    duration_min=3.0,
                    level=level,
                    needs_hoop=any(w in ex_txt or w in txt for w in HOOP_WORDS),
                    home_friendly=any(w in ex_txt or w in txt for w in HOME_WORDS) or
                    "en casa" in (reel.get("tags") or []),
                    source_code=reel.get("code"),
                    source_url=reel.get("url"),
                    draft=True,
                    extra={"score": score},
                )
    return list(drills.values())


def build_catalog(source: Path, out: Path, force: bool = False, **kw) -> dict:
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    reels = data["reels"] if isinstance(data, dict) else data
    if out.exists() and not force:
        raise FileExistsError(f"{out} ya existe (puede tener cambios a mano). Usa --force para sobrescribirlo.")
    drills = build_draft(reels, **kw)
    catalog = {
        "version": 1,
        "generated": datetime.now().isoformat(timespec="seconds"),
        "note": ("Borrador generado automáticamente. Revisa cada ejercicio, escribe 'steps' con tus propias "
                 "palabras (no copies la publicación), ajusta duración y nivel, y pon draft=false."),
        "drills": [asdict(d) for d in drills],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    return catalog


# ---------------------------------------------------------------------------------------
# Lectura, validación y consulta
# ---------------------------------------------------------------------------------------


def validate(catalog: dict) -> list[str]:
    """Problemas del catálogo (lista vacía si está bien)."""
    errs = []
    ids = set()
    for i, d in enumerate(catalog.get("drills", [])):
        where = f"ejercicio {i + 1} ({d.get('id', '?')})"
        for k in REQUIRED:
            if k not in d:
                errs.append(f"{where}: falta '{k}'")
        if d.get("id") in ids:
            errs.append(f"{where}: id repetido")
        ids.add(d.get("id"))
        for f in d.get("fault_ids", []):
            if f not in FAULT_BY_ID:
                errs.append(f"{where}: fallo desconocido '{f}'")
        if d.get("level") not in LEVELS:
            errs.append(f"{where}: nivel no válido '{d.get('level')}'")
        if not isinstance(d.get("duration_min"), (int, float)) or d.get("duration_min", 0) <= 0:
            errs.append(f"{where}: duration_min debe ser un número positivo")
    return errs


def load_catalog(path: str | Path) -> list[Drill]:
    """Carga el catálogo. Si no existe, lista vacía (el feedback se da igual, sin ejercicios)."""
    p = Path(path)
    if not p.is_file():
        return []
    cat = json.loads(p.read_text(encoding="utf-8"))
    errs = validate(cat)
    if errs:
        raise ValueError(f"Catálogo {p} con errores: " + "; ".join(errs[:5]))
    known = {f.name for f in Drill.__dataclass_fields__.values()}
    return [Drill(**{k: v for k, v in d.items() if k in known}) for d in cat["drills"]]


def drills_for(catalog: list[Drill], fault_id: str, level: str | None = None, home: bool | None = None,
               include_drafts: bool = True) -> list[Drill]:
    out = [d for d in catalog if fault_id in d.fault_ids and (include_drafts or not d.draft)]
    if home is not None:
        out = [d for d in out if d.home_friendly == home or (home and not d.needs_hoop)]
    if level is not None and level in LEVELS:
        lim = LEVELS.index(level)
        out = [d for d in out if LEVELS.index(d.level) <= lim] or out
    # Primero los revisados, luego los más cortos
    return sorted(out, key=lambda d: (d.draft, d.duration_min, d.id))


WARMUP = ("Calentamiento de mecánica: tiros a una mano muy cerca del aro (o contra la pared), "
          "buscando el mismo gesto en cada uno.")
CLOSE = ("Cierre: 10 tiros normales desde una distancia cómoda, pensando solo en la corrección del día. "
         "Apunta cuántos entran.")


def mini_routine(drills: list[Drill], total_min: float = 10.0, max_drills: int = 3) -> dict:
    """Rutina de ~10 minutos: calentamiento, 2-3 ejercicios para el fallo y cierre."""
    chosen = drills[:max_drills]
    warm, close = 2.0, 2.0
    body = max(total_min - warm - close, 2.0)
    raw = [max(d.duration_min, 1.0) for d in chosen]
    scale = body / sum(raw) if raw else 0
    blocks = [{"min": warm, "what": WARMUP}]
    for d, r in zip(chosen, raw):
        blocks.append({"min": round(r * scale * 2) / 2, "drill_id": d.id, "what": d.name})
    blocks.append({"min": close, "what": CLOSE})
    return {"total_min": round(sum(b["min"] for b in blocks), 1), "blocks": blocks}
