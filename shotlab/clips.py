"""Un clip por tiro, analizado como sesión propia.

Tras analizar el vídeo completo (sesión "padre"), cada tiro se corta del vídeo
ORIGINAL con `clips.pad_s` segundos antes del inicio y después del final; si se
solapa con el tiro vecino, se corta en el punto medio entre ambos. Cada clip se
analiza con el pipeline normal (sesión "hija", sin generar clips de clips).

- La sesión padre guarda la lista de clips (`session.json: clips`) y deja de contar
  en la base de datos: los tiros cuentan una sola vez, en sus clips.
- Cada clip guarda `parent`, `clip_index`, `clip_start_s` (en el vídeo original) y
  el instante esperado del release, para elegir "su" tiro si el clip contiene más.
"""

from __future__ import annotations

import copy
import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

from shotlab.config import Config


def clip_windows(shots: list[dict], duration: float, pad_s: float) -> list[tuple[float, float]]:
    """Ventanas [inicio, fin] (s, vídeo original) de cada tiro, sin solaparse."""
    shots = sorted(shots, key=lambda s: s["release"]["t"])
    wins = []
    for i, s in enumerate(shots):
        a = max(0.0, s["start"]["t"] - pad_s)
        b = min(duration, s["end"]["t"] + pad_s)
        if i > 0:
            prev = shots[i - 1]
            a = max(a, (prev["end"]["t"] + s["start"]["t"]) / 2)
        if i < len(shots) - 1:
            nxt = shots[i + 1]
            b = min(b, (s["end"]["t"] + nxt["start"]["t"]) / 2)
        wins.append((round(a, 3), round(max(b, a + 0.5), 3)))
    return wins


def cut_clip(src: Path, dst: Path, start: float, end: float, creation: datetime | None) -> None:
    """Corta [start, end] del vídeo original re-codificando (exacto al frame), con su audio."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(src),
           "-t", f"{end - start:.3f}", "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "18", "-c:a", "aac", "-map_metadata", "0"]
    if creation is not None:
        cmd += ["-metadata", f"creation_time={creation.isoformat()}"]
    cmd.append(str(dst))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg falló cortando el clip: {res.stderr.strip()}")


def make_group_clips(gdir: Path, shots: list[dict], cfg: Config) -> list[dict]:
    """Un clip por tiro del vídeo combinado (todas las cámaras a la vez). Son solo vídeo, no sesiones.

    El vídeo combinado va en el reloj de la cámara de referencia, el mismo que los tiros del grupo.
    """
    import shutil

    from shotlab.video import probe

    src, out_dir = gdir / "combined.mp4", gdir / "clips"
    if out_dir.is_dir():
        shutil.rmtree(out_dir)
    if not src.is_file() or not shots:
        return []
    shots = sorted(shots, key=lambda s: s["release"]["t"])
    out_dir.mkdir()
    out = []
    for k, (s, (a, b)) in enumerate(zip(shots, clip_windows(shots, float(probe(src).duration), cfg.clips.pad_s)), 1):
        name = f"tiro_{k:02d}.mp4"
        cut_clip(src, out_dir / name, a, b, None)
        out.append({"file": name, "shot": s["index"], "start_s": a, "end_s": b})
    return out


def make_clips(parent: Path, source_video: Path, cfg: Config, player: str, camera: str = "cam1") -> list[Path]:
    """Corta y analiza un clip por cada tiro de la sesión `parent`. Devuelve las carpetas de los clips."""
    from shotlab.pipeline import run_analysis, say, write_json

    rep = json.loads((parent / "report.json").read_text(encoding="utf-8"))
    ses = json.loads((parent / "session.json").read_text(encoding="utf-8"))
    meta = json.loads((parent / "video_meta.json").read_text(encoding="utf-8"))
    duration = float(meta["source"].get("duration") or meta["normalized"]["duration"])
    shots = [s for s in rep.get("shots", []) if s.get("confidence", 0) >= cfg.clips.min_confidence]
    if not shots:
        return []
    when0 = datetime.fromisoformat(ses["recorded_at"]) if ses.get("recorded_at") else None
    wins = clip_windows(shots, duration, cfg.clips.pad_s)
    tmp_dir = parent / "clips_src"
    tmp_dir.mkdir(exist_ok=True)
    child_cfg = copy.deepcopy(cfg)
    child_cfg.clips.enabled = False  # sin clips de clips
    child_cfg.ball.made_manual = ()  # el resultado a mano del padre va por índice de tiro del padre
    out = []
    for k, (s, (a, b)) in enumerate(zip(sorted(shots, key=lambda x: x["release"]["t"]), wins), start=1):
        say(f"\n===== Clip {k}/{len(wins)}: {a:.1f}–{b:.1f} s del vídeo original")
        src = tmp_dir / f"tiro_{k:02d}{source_video.suffix.lower() or '.mp4'}"
        cut_clip(source_video, src, a, b, when0 + timedelta(seconds=a) if when0 else None)
        name = f"{parent.name}_tiro{k:02d}"
        old = parent.parent / name
        if old.exists():  # regenerar: se sustituye la carpeta del clip anterior
            import shutil

            shutil.rmtree(old)
        child_cfg.ball.made_manual = ()
        idx = s["index"]
        manual = list(cfg.ball.made_manual or ())
        if 0 < idx <= len(manual) and manual[idx - 1] >= 0:
            child_cfg.ball.made_manual = (manual[idx - 1],)
        cdir = run_analysis(video=src, player=player, out_root=parent.parent, cfg=child_cfg, camera=camera,
                            session_name=name)
        # Enlace hijo -> padre
        cses = json.loads((cdir / "session.json").read_text(encoding="utf-8"))
        cses.update(parent=parent.name, clip_index=k, clip_start_s=a, clip_end_s=b,
                    expected_release_s=round(s["release"]["t"] - a, 3))
        write_json(cdir / "session.json", cses)
        for fname in ("report.json", "analysis.json"):
            if (cdir / fname).is_file():
                d = json.loads((cdir / fname).read_text(encoding="utf-8"))
                d["session"] = cses
                n = len(d.get("shots", []))
                if n != 1:
                    d.setdefault("warnings", []).append(
                        f"El clip contiene {n} tiros detectados (se esperaba 1 en {s['release']['t'] - a:.1f} s).")
                write_json(cdir / fname, d)
        if cfg.storage.enabled:
            from shotlab.storage import save_session_dir

            save_session_dir(cfg.storage.db_path, cdir)
        out.append(cdir)
        src.unlink(missing_ok=True)
    tmp_dir.rmdir()
    # Enlace padre -> hijos; el padre deja de contar en la base de datos
    ses["clips"] = [c.name for c in out]
    write_json(parent / "session.json", ses)
    for fname in ("report.json", "analysis.json"):
        if (parent / fname).is_file():
            d = json.loads((parent / fname).read_text(encoding="utf-8"))
            d["session"] = ses
            write_json(parent / fname, d)
    if cfg.storage.enabled:
        from shotlab.storage import delete_session

        delete_session(cfg.storage.db_path, parent.name)
    return out
