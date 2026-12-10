"""Vídeo con el esqueleto superpuesto, ángulos, fases y release (overlay.mp4).

- Brazo de tiro en naranja; resto del cuerpo en blanco.
- Ángulos de codo y rodilla junto a la articulación, sobre un recuadro oscuro:
  el valor en grados si es fiable; "?" en gris si está en escorzo (no medible en 2D).
- Franja superior con el tiro y la fase actual (CARGA / SUBIDA / FOLLOW-THROUGH).
- RELEASE: aviso grande y círculo en la muñeca durante `render.release_flash_s`.
- Barra inferior con la línea de tiempo del vídeo, los tiros y la posición actual.

Los keypoints (calculados a `pose_fps`) se interpolan a todos los frames del vídeo.
OpenCV no dibuja acentos: los textos del vídeo van sin tildes.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from shotlab.config import Config
from shotlab.pose.base import KEYPOINTS, SKELETON
from shotlab.video import iter_frames

log = logging.getLogger(__name__)

# Colores BGR
WHITE = (245, 245, 245)
GREY = (150, 150, 150)
ORANGE = (48, 114, 244)      # brazo de tiro (#f47230)
PHASE_COLORS = {
    "CARGA": (224, 125, 37),          # azul  #257de0
    "SUBIDA": (148, 184, 0),          # aqua  #00b894
    "FOLLOW-THROUGH": (226, 76, 106), # violeta #6a4ce2
}
RELEASE_COLOR = (0, 166, 242)         # amarillo #f2a600
BG = (25, 25, 25)


def _dense(df: pd.DataFrame, cols: list[str], n_frames: int, max_gap: int) -> pd.DataFrame:
    """Lleva columnas muestreadas en `df['frame']` a todos los frames, interpolando huecos cortos."""
    d = df.set_index("frame")[cols]
    d = d[~d.index.duplicated()]
    d = d.reindex(range(n_frames))
    num = [c for c in cols if d[c].dtype != bool and d[c].dtype != object]
    d[num] = d[num].astype(float).interpolate(limit=max_gap, limit_area="inside")
    for c in cols:
        if c not in num:
            d[c] = d[c].astype("boolean").ffill(limit=max_gap).fillna(False).astype(bool)
    return d


def _phase_at(shots: list[dict], t: float) -> tuple[dict | None, str | None]:
    for s in shots:
        if s["start"]["t"] <= t <= s["end"]["t"]:
            if t < s["load_end"]["t"]:
                return s, "CARGA"
            if t < s["release"]["t"]:
                return s, "SUBIDA"
            return s, "FOLLOW-THROUGH"
    return None, None


def _text(img, txt, org, scale, color, thick):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _label(img, txt, org, scale, color, thick):
    """Texto sobre un recuadro oscuro semitransparente (legible sobre cualquier fondo)."""
    (w, h), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    pad = max(3, int(h * 0.35))
    x0, y0, x1, y1 = x - pad, y - h - pad, x + w + pad, y + base + pad
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render_overlay(
    sdir: Path,
    smooth: pd.DataFrame,
    ang: pd.DataFrame,
    shots: list[dict],
    side: str,
    fps: float,
    n_frames: int,
    width: int,
    height: int,
    cfg: Config,
    progress: bool = True,
) -> Path:
    src = sdir / "normalized.mp4"
    dst = sdir / "overlay.mp4"
    tmp = sdir / "overlay.tmp.mp4"
    step = int(np.median(np.diff(smooth["frame"]))) if len(smooth) > 1 else 1
    max_gap = max(step * 2, 2)

    kp_cols = [f"{k}_{a}" for k in KEYPOINTS for a in ("x", "y")]
    kp = _dense(smooth, kp_cols, n_frames, max_gap)
    ang_cols = [c for c in ("elbow", "knee", "elbow_ok", "knee_ok") if c in ang]
    an = _dense(ang, ang_cols, n_frames, max_gap)

    s = max(width, height) / 1080.0
    thick = max(2, int(round(3 * s)))
    r_joint = max(3, int(round(5 * s)))
    fscale = 0.8 * s
    fthick = max(2, int(round(2 * s)))
    shoot_segs = {(f"{side}_shoulder", f"{side}_elbow"), (f"{side}_elbow", f"{side}_wrist")}
    duration = n_frames / fps
    bar_h = max(10, int(round(14 * s)))
    flash = cfg.render.release_flash_s

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
        "-i", str(src), "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", cfg.render.preset, "-crf", str(cfg.render.crf),
        "-pix_fmt", "yuv420p", "-g", str(max(1, int(round(fps)))), "-c:a", "copy",
        "-movflags", "+faststart", "-shortest", str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = last = time.time()
    try:
        for f, frame in iter_frames(src):
            if f >= n_frames:
                break
            t = f / fps
            row = kp.iloc[f]
            pts = {k: (row[f"{k}_x"], row[f"{k}_y"]) for k in KEYPOINTS}

            def p(k):
                x, y = pts[k]
                return None if not (np.isfinite(x) and np.isfinite(y)) else (int(round(x)), int(round(y)))

            # Esqueleto
            for a, b in SKELETON:
                pa, pb = p(a), p(b)
                if pa and pb:
                    col = ORANGE if (a, b) in shoot_segs else WHITE
                    cv2.line(frame, pa, pb, (0, 0, 0), thick + 2, cv2.LINE_AA)
                    cv2.line(frame, pa, pb, col, thick, cv2.LINE_AA)
            for k in KEYPOINTS:
                pk = p(k)
                if pk and k != "nose":
                    cv2.circle(frame, pk, r_joint, ORANGE if k.startswith(side) and ("elbow" in k or "wrist" in k)
                               else WHITE, -1, cv2.LINE_AA)

            # Ángulos junto a las articulaciones
            arow = an.iloc[f]
            pe = p(f"{side}_elbow")
            if pe is not None and "elbow" in arow and np.isfinite(arow["elbow"]):
                ok = bool(arow.get("elbow_ok", True))
                _label(frame, f"codo {arow['elbow']:.0f}" if ok else "codo ?",
                       (pe[0] + int(14 * s), pe[1] - int(10 * s)), fscale, WHITE if ok else GREY, fthick)
            knees = [p(f"{sd}_knee") for sd in ("left", "right")]
            knees = [k for k in knees if k]
            if knees and "knee" in arow and np.isfinite(arow["knee"]):
                ok = bool(arow.get("knee_ok", True))
                kx = max(k[0] for k in knees)
                ky = int(np.mean([k[1] for k in knees]))
                _label(frame, f"rodilla {arow['knee']:.0f}" if ok else "rodilla ?",
                       (kx + int(14 * s), ky), fscale, WHITE if ok else GREY, fthick)

            # Fase actual
            shot, phase = _phase_at(shots, t)
            if shot is not None:
                band = int(round(44 * s))
                overlay = frame.copy()
                dudoso = shot.get("included") is False
                cv2.rectangle(overlay, (0, 0), (width, band), GREY if dudoso else PHASE_COLORS[phase], -1)
                frame[:] = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)
                _text(frame, f"TIRO {shot['index']}{' (DUDOSO)' if dudoso else ''}  {phase}",
                      (int(12 * s), int(31 * s)), 0.9 * s, WHITE, max(2, fthick))
                if 0 <= t - shot["release"]["t"] <= flash:
                    pw = p(f"{side}_wrist")
                    if pw:
                        cv2.circle(frame, pw, int(28 * s), RELEASE_COLOR, max(3, thick), cv2.LINE_AA)
                    _text(frame, "RELEASE", (int(12 * s), band + int(48 * s)), 1.4 * s, RELEASE_COLOR,
                          max(3, fthick + 1))
                    el = shot.get("metrics", {}).get("elbow_at_release_deg")
                    if el is not None:
                        _text(frame, f"codo {el:.0f} grados", (int(12 * s), band + int(84 * s)), 0.8 * s,
                              WHITE, fthick)

            # Balón, aro y resultado (fase 2)
            hoop = cfg.ball.hoop if len(cfg.ball.hoop) >= 3 else None
            if hoop:
                hx, hy, hd = hoop
                cv2.ellipse(frame, (int(hx), int(hy)), (int(hd / 2), max(3, int(hd / 8))), 0, 0, 360,
                            RELEASE_COLOR, max(2, thick - 1), cv2.LINE_AA)
            for sh in shots:  # aro detectado automáticamente (se mueve con la cámara)
                tk = ((sh.get("ball") or {}).get("hoop") or {}).get("track")
                if tk and tk[0][0] - 0.3 <= t <= tk[-1][0] + 0.3:
                    arr = np.array(tk, float)
                    hx, hy, hd = (float(np.interp(t, arr[:, 0], arr[:, i])) for i in (1, 2, 3))
                    cv2.ellipse(frame, (int(hx), int(hy)), (int(hd / 2), max(3, int(hd / 8))), 0, 0, 360,
                                RELEASE_COLOR, max(2, thick - 1), cv2.LINE_AA)
            for sh in shots:
                b = sh.get("ball") or {}
                tr = sh["release"]["t"]
                if not b.get("points") or not (tr - 0.05 <= t <= tr + cfg.ball.window_after_s):
                    continue
                traj = b.get("trajectory")
                if traj and traj.get("quality") == "ok":
                    tt = np.linspace(tr, min(t, traj["t_last"] + 0.6), 40)
                    dt_ = tt - traj["t0"]
                    xs = traj["x0"] + traj["vx"] * dt_
                    ys = traj["y0"] + traj["vy"] * dt_ + 0.5 * traj["ay"] * dt_**2
                    pts_ = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(frame, [pts_], False, RELEASE_COLOR, max(1, thick - 1), cv2.LINE_AA)
                for fr_, tb, xb, yb, rb in b["points"]:
                    if t - 0.3 <= tb <= t:
                        cv2.circle(frame, (int(xb), int(yb)), max(4, int(rb)), ORANGE, max(2, thick - 1),
                                   cv2.LINE_AA)
                if sh.get("launch_angle_deg") is not None and 0 <= t - tr <= max(flash, 0.6):
                    _label(frame, f"salida {sh['launch_angle_deg']:.0f} grados", (int(12 * s), int(44 * s) + int(120 * s)),
                           0.8 * s, WHITE, fthick)
                end_t = (b.get("cross") or [None, None])[1] or sh["end"]["t"]
                if sh.get("made") is not None and end_t <= t <= end_t + 1.2:
                    txt, col = ("DENTRO", (35, 172, 10)) if sh["made"] else ("FUERA", (61, 60, 220))
                    (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.4 * s, max(3, fthick + 1))
                    _text(frame, txt, (width - tw - int(16 * s), int(44 * s) + int(48 * s)), 1.4 * s, col,
                          max(3, fthick + 1))

            # Línea de tiempo
            y0 = height - bar_h
            cv2.rectangle(frame, (0, y0), (width, height), BG, -1)
            for sh in shots:
                for name, a, b in (("CARGA", sh["start"]["t"], sh["load_end"]["t"]),
                                   ("SUBIDA", sh["load_end"]["t"], sh["release"]["t"]),
                                   ("FOLLOW-THROUGH", sh["release"]["t"], sh["end"]["t"])):
                    xa, xb = int(a / duration * width), max(int(b / duration * width), int(a / duration * width) + 2)
                    cv2.rectangle(frame, (xa, y0 + 2), (xb, height - 2), PHASE_COLORS[name], -1)
                xr = int(sh["release"]["t"] / duration * width)
                cv2.line(frame, (xr, y0), (xr, height), RELEASE_COLOR, 2)
            xc = int(t / duration * width)
            cv2.line(frame, (xc, y0 - int(6 * s)), (xc, height), WHITE, max(2, thick - 1))

            proc.stdin.write(frame.tobytes())
            now = time.time()
            if progress and (now - last > 5):
                print(f"  [vídeo con esqueleto] {f + 1}/{n_frames} frames · {(f + 1) / (now - t0):.0f} fps",
                      file=sys.stderr, flush=True)
                last = now
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="replace")
        if proc.wait() != 0:
            raise RuntimeError(f"FFmpeg falló generando overlay.mp4: {err}")
    except BaseException:
        proc.kill()
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dst)
    return dst
