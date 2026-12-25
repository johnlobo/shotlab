"""Cola de análisis de la web: un hilo que ejecuta los trabajos de uno en uno.

Cada trabajo lanza el CLI en un proceso aparte (`python -m shotlab analyze|reanalyze`):
si el análisis se queda sin memoria o falla, el visor sigue vivo. La salida va a
`data/jobs/<id>.log`, que la web muestra como progreso. Los trabajos se guardan en
`web.db`, así que un reinicio del contenedor los retoma.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from shotlab.web.accounts import Accounts

RESULT_RE = re.compile(r"^(?:Resultados en|Resultados actualizados en|Grupo en):\s*(.+?)\s*$", re.M)
# Avisos de `analyze-multi` que el usuario debe ver aunque el trabajo termine bien
NOTE_RE = re.compile(r"^⚠ ((?:No se pudo analizar la cámara|Solo queda una cámara|Sin sincronizar).*)$", re.M)


class Worker:
    def __init__(self, accounts: Accounts, work_dir: Path, results_dir: Path, logs_dir: Path,
                 python: str = sys.executable, timeout_s: int = 3 * 3600) -> None:
        self.accounts = accounts
        self.work_dir = Path(work_dir)      # carpeta con data/ y models/ (las rutas de config.py son relativas)
        self.results_dir = Path(results_dir)
        self.logs_dir = Path(logs_dir)
        self.python = python
        self.timeout_s = timeout_s
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.current: int | None = None

    def start(self) -> None:
        if self._thread is None:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            self._thread = threading.Thread(target=self._loop, name="shotlab-worker", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def notify(self) -> None:
        self._wake.set()

    def log_path(self, job_id: int) -> Path:
        return self.logs_dir / f"{int(job_id)}.log"

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = self.accounts.next_job()
            if job is None:
                self._wake.wait(timeout=5)
                self._wake.clear()
                continue
            self.run_job(job)

    def command(self, job: dict[str, Any]) -> list[str]:
        p = job["params"]
        base = [self.python, "-m", "shotlab"]
        videos = p.get("videos") or []
        if job["kind"] == "analyze" and len(videos) > 1:
            cmd = base + ["analyze-multi", *(v["path"] for v in videos), "--player", job["player"],
                          "--out", str(self.results_dir), "--hand", p.get("hand") or "auto"]
            for v in videos:
                cmd += ["--camera", v["camera"], "--view", v["view"]]
            if p.get("height_cm"):
                cmd += ["--height-cm", str(float(p["height_cm"]))]
            return cmd
        if job["kind"] == "analyze":
            cmd = base + ["analyze", job["video_path"], "--player", job["player"],
                          "--out", str(self.results_dir), "--camera", p.get("camera") or "cam1",
                          "--view", p.get("view") or "side", "--hand", p.get("hand") or "auto"]
            if p.get("height_cm"):
                cmd += ["--height-cm", str(float(p["height_cm"]))]
            if p.get("no_clips"):
                cmd.append("--no-clips")
            return cmd
        return base + ["reanalyze", str(self.results_dir / job["session_dir"])]

    def run_job(self, job: dict[str, Any]) -> None:
        self.current = job["id"]
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        log = self.log_path(job["id"])
        try:
            if job["kind"] == "reanalyze":
                ok, err = self._reanalyze(job, log)
                self.accounts.finish_job(job["id"], ok, error=err)
                return
            n = max(1, len(job["params"].get("videos") or []))
            rc, out = self._run(self.command(job), log, timeout_s=n * self.timeout_s)
            out = self.clean(out)
            m = RESULT_RE.search(out)
            sdir = Path(m.group(1)).name if m else None
            if rc == 0 and sdir:
                notes = ". ".join(NOTE_RE.findall(out))
                self.accounts.finish_job(job["id"], True, session_dir=sdir, error=notes[:500] or None)
            else:
                self.accounts.finish_job(job["id"], False, session_dir=sdir,
                                         error=_last_error(out) or f"El análisis terminó con código {rc}")
        except Exception as e:  # noqa: BLE001 - el hilo no debe morir nunca
            self.accounts.finish_job(job["id"], False, error=f"Error interno: {e}")
        finally:
            self.current = None

    def _reanalyze(self, job: dict[str, Any], log: Path) -> tuple[bool, str | None]:
        """Reanaliza la sesión y sus clips. Si es de varias cámaras, cada cámara, y rehace el grupo."""
        import json

        sdir = self.results_dir / job["session_dir"]
        dirs, multi = [sdir], False
        try:
            ses = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
            multi = ses.get("type") == "multi"
            if multi:
                dirs = []
            dirs += [self.results_dir / c for c in ses.get("sessions" if multi else "clips") or []
                     if isinstance(c, str) and "/" not in c]
        except (OSError, ValueError):
            pass
        dirs = [d for d in dirs if d.is_dir()]
        steps = [("reanalyze", d) for d in dirs] + ([("regroup", sdir)] if multi else [])
        for i, (cmd, d) in enumerate(steps):
            extra = self._corrections(job["params"], d, sdir) if cmd == "reanalyze" else []
            rc, out = self._run([self.python, "-m", "shotlab", cmd, str(d), *extra], log, append=i > 0)
            out = self.clean(out)
            if rc != 0:
                return False, _last_error(out) or f"El reanálisis de {d.name} terminó con código {rc}"
        return True, None

    def _corrections(self, p: dict[str, Any], d: Path, sdir: Path) -> list[str]:
        """Opciones de `reanalyze` con lo corregido en la web. En un clip, los tiempos van desde su inicio."""
        import json

        out = ["--hand", p["hand"]] if p.get("hand") else []
        hoops, made = p.get("hoops") or {}, p.get("made")
        t0, key = 0.0, d.name
        ses = json.loads((d / "session.json").read_text(encoding="utf-8"))
        if ses.get("parent") == sdir.name:
            t0, key = float(ses.get("clip_start_s") or 0), sdir.name
        if key in hoops:
            flat = [v for t, x, y, dia in hoops[key] for v in (t - t0, x, y, dia)]
            out += ["--set", "ball.hoop_marks=" + ",".join(f"{v:.3f}" for v in flat)]
        # El resultado va en el reloj de la referencia (primera cámara del grupo)
        if made is not None and key == p.get("made_session"):
            out += ["--set", "ball.made_marks=" + ",".join(f"{v:.3f}" for t, m in made for v in (t - t0, m))]
        return out

    def _run(self, cmd: list[str], log: Path, append: bool = False,
             timeout_s: int | None = None) -> tuple[int, str]:
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        with open(log, "a" if append else "w", encoding="utf-8") as f:
            f.write("$ shotlab " + " ".join(_display(cmd[3:])) + "\n")
            f.flush()
            try:
                proc = subprocess.run(cmd, cwd=self.work_dir, stdout=f, stderr=subprocess.STDOUT, env=env,
                                      timeout=timeout_s or self.timeout_s, check=False)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                f.write("\nTiempo máximo agotado: análisis cancelado.\n")
                rc = -1
        return rc, log.read_text(encoding="utf-8", errors="replace")

    def tail(self, job_id: int, max_bytes: int = 6000) -> str:
        f = self.log_path(job_id)
        if not f.is_file():
            return ""
        return self.clean(f.read_bytes()[-max_bytes:].decode("utf-8", errors="replace"))

    def clean(self, text: str) -> str:
        """Sin rutas del servidor en lo que ve el usuario."""
        for prefix in sorted({str(self.results_dir.resolve()), str(self.results_dir), str(self.work_dir.resolve()),
                              str(self.work_dir)}, key=len, reverse=True):
            text = text.replace(prefix.rstrip("/") + "/", "")
        return text


def _display(args: list[str]) -> list[str]:
    """Para el registro visible: solo el nombre del fichero, no rutas del servidor."""
    return [Path(a).name if "/" in a else a for a in args]


def _last_error(out: str) -> str | None:
    lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
    for ln in reversed(lines):
        if any(w in ln for w in ("Error", "error", "No se", "Invalid", "⚠")):
            return ln[:300]
    return lines[-1][:300] if lines else None


def remove_tree(path: Path, root: Path) -> None:
    """Borra una carpeta solo si está dentro de root (y no es un enlace)."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("No se borran enlaces")
    real = path.resolve()
    if real.parent != Path(root).resolve():
        raise ValueError("Ruta fuera de la carpeta de resultados")
    shutil.rmtree(real)
