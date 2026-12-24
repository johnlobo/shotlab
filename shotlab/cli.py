"""Interfaz de línea de comandos: python -m shotlab <comando>."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

import typer

from shotlab.config import Config, apply_overrides, load_toml, to_toml

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="ShotLab: análisis de la mecánica de tiro en baloncesto.",
)


class Hand(str, Enum):
    auto = "auto"
    left = "left"
    right = "right"


class View(str, Enum):
    side = "side"
    front = "front"
    back = "back"


def parse_made(text: Optional[str]) -> Optional[str]:
    """'1,0,?,1' -> '1,0,-1,1' (formato de ball.made_manual)."""
    if text is None:
        return None
    vals = []
    for v in text.split(","):
        v = v.strip().lower()
        if v in ("1", "si", "sí", "s", "y", "dentro"):
            vals.append("1")
        elif v in ("0", "no", "n", "fuera"):
            vals.append("0")
        elif v in ("?", "-1", "", "x"):
            vals.append("-1")
        else:
            raise typer.BadParameter(f"--made: valor no válido {v!r} (usa 1, 0 o ?)")
    return ",".join(vals)


def parse_hoop(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise typer.BadParameter("--hoop necesita x,y,diámetro en píxeles (p. ej. 512,180,60)")
    try:
        [float(p) for p in parts]
    except ValueError as e:
        raise typer.BadParameter(f"--hoop: {e}") from e
    return ",".join(parts)


def build_config(
    config_file: Optional[Path],
    overrides: list[str],
    **direct: object,
) -> Config:
    """Orden de prioridad: valores por defecto < --config < opciones directas < --set."""
    cfg = Config()
    if config_file is not None:
        load_toml(cfg, config_file)
    from shotlab.config import set_value

    for key, value in direct.items():
        if value is not None:
            set_value(cfg, key.replace("__", "."), value)
    apply_overrides(cfg, overrides)
    return cfg


@app.command()
def analyze(
    video: Path = typer.Argument(..., exists=True, dir_okay=False, help="Vídeo de entrada (.mov, .mp4…)."),
    player: str = typer.Option(..., "--player", "-p", help="Nombre del jugador."),
    out: Path = typer.Option(Path("data/out"), "--out", "-o", help="Carpeta raíz de resultados."),
    hand: Hand = typer.Option(Hand.auto, help="Mano de tiro; auto la detecta."),
    view: View = typer.Option(View.side, help="Vista de la cámara."),
    height_cm: Optional[float] = typer.Option(None, help="Estatura del jugador hoy (cm), opcional."),
    pose_fps: Optional[float] = typer.Option(None, help="Fps para la pose (por defecto 60)."),
    camera: str = typer.Option("cam1", help="Identificador de la cámara (para varias cámaras, fase 3)."),
    config_file: Optional[Path] = typer.Option(None, "--config", exists=True, help="Fichero TOML con umbrales."),
    overrides: list[str] = typer.Option([], "--set", help="Sobrescribe un parámetro: seccion.campo=valor (repetible)."),
    csv: bool = typer.Option(False, "--csv", help="Guardar también los datos en CSV."),
    session_name: Optional[str] = typer.Option(None, help="Nombre de la carpeta de sesión (por defecto automático)."),
    no_render: bool = typer.Option(False, "--no-render", help="No generar el vídeo con esqueleto (más rápido)."),
    hoop: Optional[str] = typer.Option(None, help="Aro: x,y,diámetro en px del vídeo normalizado (ver hoop-grid)."),
    made: Optional[str] = typer.Option(None, help="Resultado a mano por tiro, en orden: p. ej. 1,0,?,1."),
    no_ball: bool = typer.Option(False, "--no-ball", help="No analizar el balón (fase 2)."),
    no_clips: bool = typer.Option(False, "--no-clips", help="No cortar ni analizar un clip por tiro."),
) -> None:
    """Analiza un vídeo de tiro: normaliza, extrae pose, suaviza, calcula ángulos y detecta tiros y fases."""
    try:
        cfg = build_config(
            config_file,
            overrides,
            metrics__hand=hand.value,
            metrics__view=view.value,
            metrics__height_cm=height_cm,
            pose__pose_fps=pose_fps,
            render__enabled=False if no_render else None,
            ball__enabled=False if no_ball else None,
            ball__hoop=parse_hoop(hoop),
            ball__made_manual=parse_made(made),
            clips__enabled=False if no_clips else None,
        )
    except (KeyError, ValueError) as e:
        raise typer.BadParameter(str(e)) from e

    from shotlab.pipeline import run_analysis

    session_dir = run_analysis(
        video=video,
        player=player,
        out_root=out,
        cfg=cfg,
        camera=camera,
        write_csv=csv,
        session_name=session_name,
    )
    typer.echo(f"\nResultados en: {session_dir}")


@app.command()
def reanalyze(
    session_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Carpeta de una sesión ya analizada."),
    hand: Optional[Hand] = typer.Option(None, help="Forzar la mano de tiro."),
    view: Optional[View] = typer.Option(None, help="Vista de la cámara."),
    height_cm: Optional[float] = typer.Option(None, help="Estatura del jugador ese día (cm)."),
    config_file: Optional[Path] = typer.Option(None, "--config", exists=True, help="Fichero TOML con umbrales."),
    overrides: list[str] = typer.Option([], "--set", help="Sobrescribe un parámetro: seccion.campo=valor (repetible)."),
    csv: bool = typer.Option(False, "--csv", help="Guardar también los datos en CSV."),
    no_render: bool = typer.Option(False, "--no-render", help="No regenerar el vídeo con esqueleto."),
    hoop: Optional[str] = typer.Option(None, help="Aro: x,y,diámetro en px (ver hoop-grid). 'none' lo quita."),
    made: Optional[str] = typer.Option(None, help="Resultado a mano por tiro, en orden: p. ej. 1,0,?,1."),
    no_ball: bool = typer.Option(False, "--no-ball", help="No analizar el balón."),
) -> None:
    """Repite suavizado, ángulos, tiros y fases de una sesión con otros umbrales, sin recalcular la pose.

    Sobrescribe los resultados de la sesión (keypoints suavizados, ángulos, analysis.json).
    Si la pose se calculó a menos fps que el vídeo, el afinado del release sí vuelve a usar el modelo.
    """
    from shotlab.pipeline import AnalysisError, reanalyze_session

    try:
        sdir = reanalyze_session(
            session_dir, overrides, config_file, write_csv=csv,
            metrics__hand=hand.value if hand else None,
            metrics__view=view.value if view else None,
            metrics__height_cm=height_cm,
            render__enabled=False if no_render else None,
            ball__enabled=False if no_ball else None,
            ball__hoop=("" if hoop and hoop.strip().lower() == "none" else parse_hoop(hoop)),
            ball__made_manual=parse_made(made),
        )
    except (KeyError, ValueError, AnalysisError) as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"\nResultados actualizados en: {sdir}")


@app.command()
def sync(
    sessions: list[Path] = typer.Argument(..., help="Carpetas de sesión de cada cámara (la primera es la referencia)."),
    name: Optional[str] = typer.Option(None, help="Nombre de la carpeta del grupo (por defecto automático)."),
    config_file: Optional[Path] = typer.Option(None, "--config", exists=True),
    overrides: list[str] = typer.Option([], "--set", help="seccion.campo=valor (p. ej. sync.max_lag_s=60)."),
) -> None:
    """Sincroniza varias cámaras ya analizadas (palmada + releases) y crea un grupo con informe y vídeo combinados."""
    from shotlab.sync import create_group

    for d in sessions:
        if not d.is_dir():
            raise typer.BadParameter(f"{d} no es una carpeta de sesión")
    cfg = build_config(config_file, overrides)
    try:
        gdir = create_group(sessions, cfg, name=name)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"\nGrupo en: {gdir}")


@app.command()
def regroup(
    group_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Carpeta de un grupo multicámara."),
    config_file: Optional[Path] = typer.Option(None, "--config", exists=True),
    overrides: list[str] = typer.Option([], "--set", help="seccion.campo=valor (p. ej. sync.max_lag_s=60)."),
) -> None:
    """Rehace en su sitio un grupo ya creado: sincronización, informe, vídeo combinado y clips."""
    import json as _json

    from shotlab.sync import create_group

    ses = _json.loads((group_dir / "session.json").read_text(encoding="utf-8"))
    if ses.get("type") != "multi":
        raise typer.BadParameter(f"{group_dir} no es un grupo multicámara")
    dirs = [group_dir.parent / Path(str(n)).name for n in ses.get("sessions") or []]
    try:
        create_group(dirs, build_config(config_file, overrides), replace=group_dir)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"\nGrupo en: {group_dir}")


@app.command("analyze-multi")
def analyze_multi(
    videos: list[Path] = typer.Argument(..., exists=True, dir_okay=False,
                                        help="Un vídeo por cámara, grabados a la vez (el primero es la referencia)."),
    player: str = typer.Option(..., "--player", "-p"),
    out: Path = typer.Option(Path("data/out"), "--out", "-o"),
    camera: list[str] = typer.Option([], "--camera", help="Nombre de cada cámara, en orden (p. ej. lateral, frontal)."),
    view: list[View] = typer.Option([], "--view", help="Vista de cada cámara, en orden (side, front o back)."),
    hand: Hand = typer.Option(Hand.auto),
    height_cm: Optional[float] = typer.Option(None),
    hoop: list[str] = typer.Option([], "--hoop", help="Aro de cada cámara, en orden ('-' si no se ve)."),
    name: Optional[str] = typer.Option(None, help="Nombre del grupo."),
    config_file: Optional[Path] = typer.Option(None, "--config", exists=True),
    overrides: list[str] = typer.Option([], "--set"),
) -> None:
    """Analiza los vídeos de varias cámaras (cada uno en 2D por separado) y los sincroniza en un grupo.

    Los clips por tiro se cortan del vídeo combinado, no de cada cámara: así no se repiten los tiros.
    Si falla el análisis de una cámara, sigue con las demás.
    """
    import json as _json

    from shotlab.pipeline import AnalysisError, run_analysis
    from shotlab.sync import create_group

    n = len(videos)
    if n < 2:
        raise typer.BadParameter("Pasa al menos dos vídeos")
    cams = camera or [f"cam{i + 1}" for i in range(n)]
    if len(cams) != n or (view and len(view) != n) or (hoop and len(hoop) != n):
        raise typer.BadParameter("--camera, --view y --hoop deben repetirse una vez por vídeo")
    dirs = []
    for i, v in enumerate(videos):
        typer.echo(f"\n===== Cámara {cams[i]} · {v.name}")
        h = hoop[i] if hoop else None
        cfg = build_config(
            config_file, overrides, metrics__hand=hand.value, metrics__height_cm=height_cm,
            metrics__view=(view[i].value if view else None),
            ball__hoop=None if h in (None, "-", "") else parse_hoop(h), clips__enabled=False,
        )
        try:
            dirs.append(run_analysis(video=v, player=player, out_root=out, cfg=cfg, camera=cams[i]))
        except (AnalysisError, RuntimeError, ValueError) as e:
            typer.echo(f"⚠ No se pudo analizar la cámara {cams[i]}: {e}")
    if not dirs:
        typer.echo("Error: no se pudo analizar ningún vídeo")
        raise typer.Exit(1)
    if len(dirs) == 1:
        typer.echo("⚠ Solo queda una cámara: no hay nada que sincronizar")
        typer.echo(f"\nResultados en: {dirs[0]}")
        return
    # La referencia es el primer vídeo, salvo que en él no se haya visto ningún tiro
    dirs.sort(key=lambda d: not _json.loads((d / "session.json").read_text(encoding="utf-8")).get("n_shots"))
    typer.echo("\n===== Sincronización")
    gdir = create_group(dirs, build_config(config_file, overrides), name=name)
    typer.echo(f"\nGrupo en: {gdir}")


@app.command("hoop-grid")
def hoop_grid(
    session_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Carpeta de la sesión."),
    t: Optional[float] = typer.Option(None, "--t", help="Segundo del vídeo a usar (por defecto, el primer tiro)."),
    step: int = typer.Option(50, help="Separación de la cuadrícula en píxeles."),
) -> None:
    """Genera plots/0_marcar_aro.png: un fotograma con cuadrícula de coordenadas para leer x, y y el diámetro del aro.

    Ábrelo en el visor, localiza el centro del aro y su anchura, y ejecuta:
    python -m shotlab reanalyze <sesión> --hoop x,y,diámetro
    """
    import json as _json

    import cv2

    from shotlab.video import iter_frames

    fps = _json.loads((session_dir / "video_meta.json").read_text())["normalized"]["fps"]
    if t is None:
        try:
            shots = _json.loads((session_dir / "analysis.json").read_text())["shots"]
            t = shots[0]["release"]["t"] + 0.6 if shots else 1.0
        except (OSError, KeyError, ValueError):
            t = 1.0
    frame = next((f for _, f in iter_frames(session_dir / "normalized.mp4", [int(round(t * fps))])), None)
    if frame is None:
        raise typer.BadParameter(f"No hay fotograma en t={t}")
    h, w = frame.shape[:2]
    for x in range(0, w, step):
        cv2.line(frame, (x, 0), (x, h), (255, 255, 255) if x % (step * 2) == 0 else (180, 180, 180), 1)
        if x % (step * 2) == 0:
            cv2.putText(frame, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.line(frame, (0, y), (w, y), (255, 255, 255) if y % (step * 2) == 0 else (180, 180, 180), 1)
        if y % (step * 2) == 0:
            cv2.putText(frame, str(y), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, str(y), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    try:
        hoop = _json.loads((session_dir / "session.json").read_text()).get("hoop")
    except (OSError, ValueError):
        hoop = None
    if hoop:
        hx, hy, hd = hoop
        cv2.ellipse(frame, (int(hx), int(hy)), (int(hd / 2), max(3, int(hd / 8))), 0, 0, 360, (0, 166, 242), 2)
    out = session_dir / "plots" / "0_marcar_aro.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), frame)
    typer.echo(f"Cuadrícula en {out} (fotograma t={t:.2f} s, {w}x{h} px). Ábrela en el visor y luego:\n"
               f"  python -m shotlab reanalyze {session_dir} --hoop x,y,diámetro")


@app.command()
def coach(
    session_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Carpeta de una sesión analizada."),
    config_file: Optional[Path] = typer.Option(None, "--config", exists=True),
    overrides: list[str] = typer.Option([], "--set", help="seccion.campo=valor (p. ej. coach.z_threshold=2)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Mostrar el resultado sin escribir nada."),
) -> None:
    """Genera o regenera el feedback (qué trabajar y ejercicios) de una sesión, sin recalcular la pose."""
    from shotlab.coach import coach_session, format_focus

    cfg = build_config(config_file, overrides)
    try:
        focus = coach_session(session_dir, cfg, write=not dry_run)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(format_focus(focus))


@app.command()
def clips(
    session_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Sesión ya analizada (vídeo completo)."),
    video: Optional[Path] = typer.Option(None, "--video", exists=True, dir_okay=False,
                                         help="Vídeo original (por defecto, data/videos/<nombre del vídeo>)."),
    config_file: Optional[Path] = typer.Option(None, "--config", exists=True),
    overrides: list[str] = typer.Option([], "--set"),
) -> None:
    """Corta un clip por tiro de una sesión ya analizada y analiza cada uno como sesión propia."""
    import json as _json

    from shotlab.clips import make_clips

    ses = _json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    if ses.get("parent"):
        raise typer.BadParameter("Esa sesión ya es un clip")
    src = video or Path("data/videos") / ses.get("video", "")
    if not src.is_file():
        raise typer.BadParameter(f"No encuentro el vídeo original ({src}); indícalo con --video")
    cfg = build_config(config_file, overrides)
    if ses.get("hoop"):
        cfg.ball.hoop = tuple(float(v) for v in ses["hoop"])
    if ses.get("player_height_cm"):
        cfg.metrics.height_cm = ses["player_height_cm"]
    out = make_clips(session_dir, src, cfg, ses["player"], ses.get("camera", "cam1"))
    typer.echo(f"\n{len(out)} clip(s): " + ", ".join(o.name for o in out))


drills_app = typer.Typer(help="Catálogo de ejercicios (fase 5).", no_args_is_help=True)
app.add_typer(drills_app, name="drills")


@drills_app.command("build")
def drills_build(
    source: Path = typer.Option(..., "--source", exists=True, dir_okay=False,
                                help="JSON con las publicaciones guardadas (clave 'reels')."),
    out: Path = typer.Option(Path("data/drills.json"), "--out", help="Catálogo a generar (fuera de git)."),
    force: bool = typer.Option(False, "--force", help="Sobrescribir un catálogo existente (perderías cambios a mano)."),
    per_fault: int = typer.Option(6, help="Publicaciones candidatas por fallo."),
) -> None:
    """Genera un BORRADOR del catálogo a partir de las publicaciones guardadas, para revisar a mano."""
    from collections import Counter

    from shotlab.drills import build_catalog

    try:
        cat = build_catalog(source, out, force=force, per_fault=per_fault)
    except FileExistsError as e:
        raise typer.BadParameter(str(e)) from e
    per = Counter(f for d in cat["drills"] for f in d["fault_ids"])
    typer.echo(f"Borrador con {len(cat['drills'])} ejercicios en {out}")
    for f, n in sorted(per.items()):
        typer.echo(f"  {f:<20} {n}")
    typer.echo("Revisa cada ejercicio: escribe 'steps' con tus palabras, ajusta duración/nivel y pon draft=false.")


@drills_app.command("list")
def drills_list(
    fault: Optional[str] = typer.Option(None, "--fault", help="Id del fallo (p. ej. timing_potencia)."),
    catalog: Path = typer.Option(Path("data/drills.json"), "--catalog"),
    home: bool = typer.Option(False, "--home", help="Solo ejercicios para casa (sin aro)."),
) -> None:
    """Consulta el catálogo, por fallo."""
    from shotlab.drills import drills_for, load_catalog
    from shotlab.faults import FAULT_BY_ID, FAULTS

    if fault and fault not in FAULT_BY_ID:
        raise typer.BadParameter(f"Fallo desconocido. Opciones: {', '.join(FAULT_BY_ID)}")
    cat = load_catalog(catalog)
    if not cat:
        typer.echo(f"No hay catálogo en {catalog}. Créalo con: python -m shotlab drills build --source <json>")
        return
    for f in ([FAULT_BY_ID[fault]] if fault else FAULTS):
        ds = drills_for(cat, f.id, home=True if home else None)
        typer.echo(f"\n{f.name} [{f.id}] · {len(ds)} ejercicio(s)")
        for d in ds:
            flags = " ".join(x for x in ("borrador" if d.draft else "", "casa" if d.home_friendly else "",
                                         "aro" if d.needs_hoop else "") if x)
            typer.echo(f"  - {d.name} ({d.duration_min:g} min, {d.level}{', ' + flags if flags else ''})")
            if d.steps:
                typer.echo(f"      {d.steps}")
            if d.source_url:
                typer.echo(f"      {d.source_url}")


@drills_app.command("check")
def drills_check(catalog: Path = typer.Option(Path("data/drills.json"), "--catalog")) -> None:
    """Valida el catálogo (campos, ids, fallos y niveles)."""
    import json as _json

    from shotlab.drills import validate

    if not catalog.is_file():
        raise typer.BadParameter(f"No existe {catalog}")
    errs = validate(_json.loads(catalog.read_text(encoding="utf-8")))
    if errs:
        for e in errs:
            typer.echo(f"  ✗ {e}")
        raise typer.Exit(1)
    typer.echo("Catálogo correcto.")


db_app = typer.Typer(help="Base de datos SQLite (historial de jugadores, sesiones y tiros).", no_args_is_help=True)
app.add_typer(db_app, name="db")


@db_app.command("sync")
def db_sync(
    dir: Path = typer.Option(Path("data/out"), "--dir", help="Carpeta de resultados."),
    db: Path = typer.Option(Path("data/shotlab.db"), "--db", help="Fichero SQLite."),
) -> None:
    """Reconstruye la base de datos desde las carpetas de sesión (importa y elimina las borradas)."""
    from shotlab.storage import sync

    r = sync(db, dir)
    typer.echo(f"Sesiones importadas: {r['importadas']} · eliminadas (sin carpeta): {r['eliminadas']} → {db}")


@app.command()
def players(db: Path = typer.Option(Path("data/shotlab.db"), "--db", help="Fichero SQLite.")) -> None:
    """Lista los jugadores con su nº de sesiones y tiros válidos."""
    from shotlab.storage import players as list_players

    rows = list_players(db)
    if not rows:
        typer.echo("No hay jugadores. Analiza un vídeo o ejecuta 'python -m shotlab db sync'.")
        return
    typer.echo(f"{'Jugador':<16} {'sesiones':>8} {'tiros':>6}  {'última estatura':>15}  última sesión")
    for r in rows:
        h = f"{r['last_height_cm']:.0f} cm" if r["last_height_cm"] else "—"
        typer.echo(f"{r['name']:<16} {r['sessions']:>8} {r['shots']:>6}  {h:>15}  {(r['last'] or '')[:10]}")


@app.command()
def history(
    player: str = typer.Option(..., "--player", "-p", help="Nombre del jugador."),
    metric: list[str] = typer.Option([], "--metric", "-m", help="Métrica(s) a mostrar (por defecto, las principales)."),
    db: Path = typer.Option(Path("data/shotlab.db"), "--db", help="Fichero SQLite."),
) -> None:
    """Evolución de un jugador: media y consistencia (DE) de cada métrica por sesión."""
    from shotlab.report import METRIC_BY_KEY, METRICS
    from shotlab.storage import history as get_history

    keys = metric or [m.key for m in METRICS]
    rows = get_history(db, player, keys)
    if not rows:
        typer.echo(f"Sin datos para {player!r}.")
        return
    sessions: dict[str, dict] = {}
    for r in rows:
        sessions.setdefault(r["session_dir"], {"r": r, "m": {}})["m"][r["key"]] = r
    for key in keys:
        md = METRIC_BY_KEY.get(key)
        label = md.label if md else key
        nd = md.nd if md else 2
        unit = md.unit if md else ""
        typer.echo(f"\n{label} ({unit})")
        typer.echo(f"  {'fecha':<10}  {'vista':<9} {'n':>2}  {'media':>8}  {'DE':>7}")
        for sdir, info in sessions.items():
            r = info["m"].get(key)
            if r is None:
                continue
            sd = "—" if r["sd"] is None else f"{r['sd']:.{nd + 1}f}"
            mark = " ≈" if r["n_approx"] else ""
            typer.echo(f"  {(info['r']['recorded_at'] or '')[:10]:<10}  {info['r']['view_estimated'] or '?':<9}"
                       f" {r['n']:>2}  {r['mean']:>8.{nd}f}  {sd:>7}{mark}")
    typer.echo("\n≈ = ángulo medido en vista no lateral (aproximado). DE = desviación entre tiros de la sesión.")


@app.command("config")
def show_config(
    config_file: Optional[Path] = typer.Option(None, "--config", exists=True),
    overrides: list[str] = typer.Option([], "--set"),
) -> None:
    """Muestra la configuración efectiva en TOML (útil como plantilla para --config)."""
    cfg = build_config(config_file, overrides)
    typer.echo(to_toml(cfg))


@app.command()
def serve(
    dir: Path = typer.Option(Path("data/out"), "--dir", help="Carpeta de resultados a mostrar."),
    host: str = typer.Option("127.0.0.1", help="Interfaz de escucha. Por defecto solo local."),
    port: int = typer.Option(8090, help="Puerto (8080 suele estar ocupado en este VPS)."),
    db: Optional[Path] = typer.Option(None, "--db", help="Base de datos (por defecto, shotlab.db junto a --dir)."),
    write: bool = typer.Option(False, "--write", help="Modo escritura: usuarios, subir vídeos, analizar y borrar "
                                                      "(también con SHOTLAB_WRITE=1)."),
) -> None:
    """Visor web: sesiones, jugadores, historial y evolución; con --write, también crear y analizar sesiones."""
    from shotlab.web.server import run_server

    run_server(results_dir=dir, host=host, port=port, db_path=db, write=write)


user_app = typer.Typer(help="Cuentas de la web en modo escritura (data/web.db).", no_args_is_help=True)
app.add_typer(user_app, name="user")


def _accounts(data: Path):
    from shotlab.web.accounts import Accounts

    return Accounts(data / "web.db")


def _ask_password() -> str:
    p1 = typer.prompt("Contraseña", hide_input=True)
    p2 = typer.prompt("Repite la contraseña", hide_input=True)
    if p1 != p2:
        raise typer.BadParameter("Las contraseñas no coinciden")
    return p1


@user_app.command("add")
def user_add(
    username: str = typer.Argument(..., help="Nombre de usuario (letras, números, . - _)."),
    admin: bool = typer.Option(False, "--admin", help="Administrador: ve y gestiona todo."),
    data: Path = typer.Option(Path("data"), "--data", help="Carpeta de datos (donde está web.db)."),
) -> None:
    """Crea una cuenta (pide la contraseña sin mostrarla)."""
    try:
        u = _accounts(data).create_user(username, _ask_password(), "admin" if admin else "user")
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"Usuario {u['username']} creado ({'administrador' if u['role'] == 'admin' else 'usuario'}).")


@user_app.command("passwd")
def user_passwd(
    username: str = typer.Argument(...),
    data: Path = typer.Option(Path("data"), "--data"),
) -> None:
    """Cambia la contraseña de una cuenta y cierra sus sesiones abiertas."""
    try:
        _accounts(data).update_user(username, password=_ask_password())
    except KeyError:
        raise typer.BadParameter(f"No existe el usuario {username}") from None
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo("Contraseña cambiada.")


@user_app.command("list")
def user_list(data: Path = typer.Option(Path("data"), "--data")) -> None:
    """Lista las cuentas."""
    for u in _accounts(data).users():
        typer.echo(f"{u['username']:<20} {u['role']:<6} {'activo' if u['active'] else 'desactivado':<12} "
                   f"jugadores: {u['players']}  última entrada: {u['last_seen'] or '—'}")


if __name__ == "__main__":
    app()
