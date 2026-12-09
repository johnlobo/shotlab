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
        )
    except (KeyError, ValueError, AnalysisError) as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"\nResultados actualizados en: {sdir}")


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
) -> None:
    """Visor web de solo lectura de los resultados."""
    from shotlab.web.server import run_server

    run_server(results_dir=dir, host=host, port=port)


if __name__ == "__main__":
    app()
