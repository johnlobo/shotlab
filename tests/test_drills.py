import json
from pathlib import Path

import pytest

from shotlab.drills import build_catalog, build_draft, drills_for, load_catalog, mini_routine, validate

EXAMPLE = Path(__file__).resolve().parent.parent / "drills.example.json"

REELS = [
    {"n": 1, "code": "AAA111", "url": "https://example.org/p/AAA111", "basket": True, "level": "intermedio",
     "title": "Tiros cortos por falta de potencia de piernas", "summary": "Sincroniza piernas y brazos",
     "tags": ["mecánica de tiro", "piernas y potencia", "ejercicio"],
     "exercises": [{"nombre": "Dip y subida en un solo movimiento", "detalle": "Ritmo continuo cerca del aro"},
                   {"nombre": "Saltos sin balón", "detalle": "Calentamiento"}]},
    {"n": 2, "code": "BBB222", "url": "https://example.org/p/BBB222", "basket": True, "level": "iniciación",
     "title": "Equilibrio al caer", "summary": "Caída estable en casa contra la pared",
     "tags": ["equilibrio", "ejercicio", "en casa"],
     "exercises": [{"nombre": "Tiro a una pierna", "detalle": "Equilibrio y caída recta"}]},
    {"n": 3, "code": "CCC333", "url": "https://example.org/p/CCC333", "basket": False, "level": "iniciación",
     "title": "Receta de cocina con potencia", "summary": "", "tags": ["cocina"], "exercises": []},
]


def test_example_catalog_is_valid_and_loads():
    cat = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert validate(cat) == []
    assert len(load_catalog(EXAMPLE)) == 3


def test_build_draft_selects_by_fault_without_copying_text(tmp_path):
    drills = build_draft(REELS, min_score=3)
    by_fault = {f: [d for d in drills if f in d.fault_ids] for f in ("timing_potencia", "equilibrio_caida")}
    assert any(d.source_code == "AAA111" for d in by_fault["timing_potencia"])
    assert any(d.source_code == "BBB222" for d in by_fault["equilibrio_caida"])
    assert all(d.source_code != "CCC333" for d in drills)  # no es de baloncesto
    assert all(d.steps == "" and d.draft for d in drills)  # nada copiado: se escribe a mano
    eq = next(d for d in by_fault["equilibrio_caida"])
    assert eq.home_friendly
    src = tmp_path / "data.json"
    src.write_text(json.dumps({"reels": REELS}), encoding="utf-8")
    out = tmp_path / "drills.json"
    build_catalog(src, out, min_score=3)
    assert validate(json.loads(out.read_text())) == []
    with pytest.raises(FileExistsError):
        build_catalog(src, out)  # no pisa cambios a mano sin --force


def test_validate_reports_errors():
    bad = {"drills": [{"id": "a", "fault_ids": ["no_existe"], "name": "x", "steps": "", "duration_min": 0,
                       "level": "pro", "needs_hoop": False, "home_friendly": True},
                      {"id": "a"}]}
    errs = " ".join(validate(bad))
    assert "fallo desconocido" in errs and "nivel" in errs and "duration_min" in errs and "repetido" in errs


def test_drills_for_and_routine():
    cat = load_catalog(EXAMPLE)
    ds = drills_for(cat, "arco_plano")
    assert [d.id for d in ds] == ["tiro-alto-una-mano"]
    assert drills_for(cat, "timing_potencia", home=True)[0].home_friendly
    r = mini_routine(drills_for(cat, "timing_potencia") + drills_for(cat, "arco_plano"))
    assert 9 <= r["total_min"] <= 11
    assert r["blocks"][0]["what"].startswith("Calentamiento") and "drill_id" in r["blocks"][1]
    assert load_catalog("/no/existe.json") == []
