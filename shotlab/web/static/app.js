"use strict";
// Visor ShotLab: sin frameworks. Todo el texto se inserta con textContent (nunca innerHTML con datos).

const METRICS = [
  ["elbow_at_load_deg", "Codo en carga", "°", 0],
  ["elbow_set_point_deg", "Codo en set point", "°", 0],
  ["elbow_at_release_deg", "Codo en release", "°", 0],
  ["knee_flexion_deg", "Flexión de rodilla", "°", 0],
  ["knee_min_deg", "Rodilla mínima", "°", 0],
  ["hip_at_release_deg", "Cadera en release", "°", 0],
  ["trunk_lean_at_release_deg", "Tronco en release", "°", 0],
  ["release_height_rel_stature", "Altura release (× estatura)", "", 2],
  ["release_height_torso", "Altura release (torsos)", "", 2],
  ["release_height_cm", "Altura release", " cm", 0],
  ["load_duration_s", "Duración carga", " s", 3],
  ["rise_duration_s", "Duración subida", " s", 3],
  ["load_to_release_s", "Carga → release", " s", 3],
  ["follow_through_s", "Follow-through", " s", 3],
];

const STATUS = {
  ok: { icon: "✓", label: "dentro del rango orientativo" },
  near: { icon: "~", label: "cerca del límite" },
  out: { icon: "✗", label: "fuera del rango" },
  approx: { icon: "≈", label: "aproximado (vista no lateral, sin valorar)" },
  na: { icon: "—", label: "no medible (escorzo u oclusión)" },
  info: { icon: "", label: "sin rango de referencia" },
};
const OBS_ICON = { ok: "✓", warn: "!", bad: "✗", info: "·" };
const OBS_LABEL = { ok: "Bien", warn: "Atención", bad: "A mejorar", info: "Info" };

function statusCell(v, nd, unit, st, dim, bold, srcCam) {
  const s = STATUS[st] || null;
  const txt = v === null || v === undefined || !isFinite(v) ? "—" : fmt(v, nd) + unit;
  const cls = [bold ? "stat" : "", dim ? "lowconf" : ""].filter(Boolean).join(" ") || null;
  const title = [s ? s.label : null, srcCam ? "cámara: " + srcCam : null].filter(Boolean).join(" · ") || null;
  return el("td", { class: cls, title },
    txt, s && s.icon && st !== "na" ? el("span", { class: "st st-" + st, "aria-label": s.label }, s.icon) : null);
}

const app = document.getElementById("app");

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return e;
}

async function getJSON(url) {
  const r = await fetch(url, { credentials: "same-origin" });
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
}

function fmtDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (isNaN(d)) return iso;
  return d.toLocaleString("es-ES", { dateStyle: "medium", timeStyle: "short" });
}

function fmt(v, nd) {
  return v === null || v === undefined || !isFinite(v) ? "—" : Number(v).toFixed(nd).replace(".", ",");
}

function meanSd(vals) {
  const v = vals.filter((x) => x !== null && x !== undefined && isFinite(x));
  if (!v.length) return [null, null];
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  if (v.length < 2) return [m, null];
  const sd = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1));
  return [m, sd];
}

async function renderList() {
  document.title = "ShotLab";
  app.replaceChildren(el("p", { class: "muted" }, "Cargando sesiones…"));
  let items;
  try {
    items = await getJSON("/api/sessions");
  } catch (e) {
    app.replaceChildren(el("p", { class: "warn" }, "No se pudieron cargar las sesiones: " + e.message));
    return;
  }
  if (!items.length) {
    app.replaceChildren(el("h1", {}, "Sesiones"), el("p", { class: "muted" },
      "Aún no hay sesiones. Analiza un vídeo con: python -m shotlab analyze <vídeo> --player <nombre>"));
    return;
  }
  const list = el("ul", { class: "list" }, items.map((s) =>
    el("li", {}, el("a", { class: "card", href: "#/s/" + encodeURIComponent(s.id) },
      el("div", { class: "player" }, s.player || "¿?"),
      el("div", { class: "muted small" }, fmtDate(s.recorded_at)),
      el("div", { class: "small" }, s.video || ""),
      el("div", { class: "badges" },
        el("span", { class: "badge" }, `${s.n_shots ?? 0} tiro${s.n_shots === 1 ? "" : "s"}`),
        s.type === "multi" ? el("span", { class: "badge" }, `${s.n_cameras} cámaras sincronizadas`)
          : el("span", { class: "badge grey" }, s.view === "front" ? "frontal" : "lateral"),
        s.group ? el("span", { class: "badge grey" }, "en grupo") : null,
        s.camera ? el("span", { class: "badge grey" }, s.camera) : null,
        s.has_overlay ? null : el("span", { class: "badge grey" }, "sin esqueleto"),
      ),
    )),
  ));
  app.replaceChildren(el("h1", {}, "Sesiones"), list);
}

async function renderSession(id) {
  app.replaceChildren(el("p", { class: "muted" }, "Cargando…"));
  let d;
  try {
    d = await getJSON("/api/sessions/" + encodeURIComponent(id));
  } catch (e) {
    app.replaceChildren(el("p", {}, el("a", { href: "#/" }, "← Sesiones")),
      el("p", { class: "warn" }, "No se pudo abrir la sesión: " + e.message));
    return;
  }
  const s = d.session || {};
  document.title = `${s.player || "Sesión"} · ShotLab`;
  const parts = [
    el("p", { class: "small" }, el("a", { href: "#/" }, "← Sesiones")),
    el("h1", {}, s.player || id),
    el("p", { class: "muted small" },
      [fmtDate(s.recorded_at), s.video, s.fps ? `${s.fps} fps` : null,
        s.player_height_cm ? `${s.player_height_cm} cm` : null,
        d.hand ? `mano ${d.hand.side === "left" ? "izquierda" : "derecha"}` : null]
        .filter(Boolean).join(" · ")),
  ];

  let video = null;
  if (d.video) {
    video = el("video", { src: d.video, controls: "", playsinline: "", preload: "metadata", muted: "" });
    parts.push(el("div", { class: "video-wrap" }, video));
    const speeds = [1, 0.5, 0.25, 0.1].map((r) =>
      el("button", { type: "button", onclick: () => { video.playbackRate = r; } }, `×${r}`));
    const step = (dir) => () => {
      video.pause();
      const fps = s.fps || 30;
      video.currentTime = Math.max(0, video.currentTime + dir / fps);
    };
    parts.push(el("div", { class: "controls" },
      el("button", { type: "button", onclick: step(-1), "aria-label": "Frame anterior" }, "◀ frame"),
      el("button", { type: "button", onclick: step(1), "aria-label": "Frame siguiente" }, "frame ▶"),
      ...speeds));
    if (d.video_kind !== "overlay.mp4") {
      parts.push(el("p", { class: "muted small" }, "Vídeo normalizado (el vídeo con esqueleto aún no se genera)."));
    }
  } else {
    parts.push(el("p", { class: "muted" }, "Sin vídeo en esta sesión."));
  }

  if (d.sync && d.sync.cameras) {
    parts.push(el("h2", {}, "Cámaras"));
    parts.push(el("ul", { class: "cams" }, d.sync.cameras.map((c) =>
      el("li", {},
        el("a", { href: "#/s/" + encodeURIComponent(c.session) }, c.camera),
        el("span", { class: "muted small" }, " · " + (c.method === "referencia" ? "referencia"
          : `desfase ${fmt(c.offset_s, 3)} s (${c.method.replace(/_/g, " ")})`)
          + (c.view ? ` · vista ${c.view === "side" ? "lateral" : c.view === "front" ? "frontal" : c.view}` : "")
          + (c.release_pairs && c.method !== "referencia" ? ` · ${c.release_pairs.length} tiros emparejados` : "")
          + (c.release_residual_ms !== null && c.release_residual_ms !== undefined && c.method !== "referencia"
            ? ` (±${fmt(c.release_residual_ms, 0)} ms)` : "")),
        c.warnings && c.warnings.length ? el("div", { class: "small", style: null }, "⚠ " + c.warnings.join("; ")) : null))));
    parts.push(el("p", { class: "muted small" },
      "Cada métrica del grupo sale de la cámara que mejor la ve (pasa el ratón por una celda para ver cuál)."));
  }
  if (d.warnings && d.warnings.length) {
    const list = el("ul", {}, d.warnings.map((w) => el("li", {}, w)));
    // Con resumen, los avisos técnicos van plegados (el resumen ya los explica)
    parts.push(d.observations && d.observations.length
      ? el("details", { class: "warn" }, el("summary", {}, `Avisos técnicos del vídeo (${d.warnings.length})`), list)
      : el("div", { class: "warn" }, el("strong", {}, "Avisos"), list));
  }

  const shots = d.shots || [];
  // Resumen (observaciones del informe)
  if (d.observations && d.observations.length) {
    parts.splice(3, 0, el("section", { class: "summary", "aria-label": "Resumen" },
      el("h2", {}, "Resumen"),
      el("ul", { class: "obs" }, d.observations.map((o) =>
        el("li", { class: "obs-" + o.level },
          el("span", { class: "obs-icon", "aria-hidden": "true" }, OBS_ICON[o.level] || "·"),
          el("span", { class: "sr-only" }, OBS_LABEL[o.level] + ": "),
          el("span", {}, o.text))))));
  }

  parts.push(el("h2", {}, `Métricas por tiro (${shots.length})`));
  if (!shots.length) {
    parts.push(el("p", { class: "muted" }, "No se detectaron tiros."));
  } else {
    const seek = (t) => () => {
      if (!video || t === null || t === undefined) return;
      video.currentTime = Math.max(0, t - 0.3);
      video.scrollIntoView({ behavior: "smooth", block: "nearest" });
    };
    const defs = d.metric_defs
      ? d.metric_defs.map((m) => [m.key, m.label, m.unit === "°" ? "°" : (m.unit ? " " + m.unit : ""), m.nd, m.reference])
      : METRICS.map(([k, l, u, nd]) => [k, l, u, nd, null]);
    const cons = d.consistency || {};
    const multi = shots.length > 1;
    const head = el("tr", {}, el("th", {}, "Métrica"), el("th", {}, "Ref."),
      shots.map((sh) => el("th", { class: sh.included === false ? "lowconf" : null },
        el("button", { type: "button", onclick: seek(sh.start_t), title: "Ir al tiro en el vídeo" }, `#${sh.index}`))),
      multi ? [el("th", {}, "Media"), el("th", {}, "DE")] : []);
    const rows = [];
    if (shots.some((sh) => sh.made !== null && sh.made !== undefined)) {
      const known = shots.filter((sh) => sh.included !== false && sh.made !== null && sh.made !== undefined);
      const made = known.filter((sh) => sh.made).length;
      rows.push(el("tr", {}, el("td", {}, "Resultado"), el("td"),
        shots.map((sh) => el("td", {
          class: sh.included === false ? "lowconf" : null,
          title: (sh.made_reason || "") + (sh.made_source === "manual" ? " (indicado a mano)" : ""),
        }, sh.made === true ? el("span", { class: "st st-ok" }, "✓ dentro")
          : sh.made === false ? el("span", { class: "st st-out" }, "✗ fuera") : "?")),
        multi ? [el("td", { class: "stat" }, known.length ? `${made}/${known.length}` : "—"), el("td")] : []));
    }
    rows.push(el("tr", {}, el("td", {}, "Release (s en vídeo)"), el("td"),
      shots.map((sh) => el("td", {}, fmt(sh.release_t, 2))), multi ? [el("td"), el("td")] : []));
    for (const [key, label, unit, nd, ref] of defs) {
      const vals = shots.map((sh) => (sh.metrics || {})[key]);
      const states = shots.map((sh) => (sh.assessment || {})[key]);
      if (vals.every((v) => v === null || v === undefined) && states.every((st) => !st || st === "na")) continue;
      const c = cons[key];
      let m = null, sd = null;
      if (c) { m = c.mean; sd = c.sd; } else { [m, sd] = meanSd(vals); }
      const refTxt = ref ? `${fmt(ref[0], 0)}–${fmt(ref[1], 0)}${unit.trim() === "°" ? "°" : ""}` : "";
      rows.push(el("tr", {}, el("td", {}, label + (unit && unit.trim() !== "°" ? ` (${unit.trim()})` : "")),
        el("td", { class: "muted" }, refTxt),
        vals.map((v, i) => statusCell(v, nd, unit.trim() === "°" ? "°" : "", states[i], shots[i].included === false,
          false, shots[i].metrics_source ? shots[i].metrics_source[key] : null)),
        multi ? [
          statusCell(m, nd, unit.trim() === "°" ? "°" : "", c ? c.assessment_mean : null, false, true),
          el("td", { class: "stat", title: c && c.rating ? `Consistencia ${c.rating}` : "" },
            fmt(sd, nd + 1), c && c.rating ? el("span", { class: "rating rating-" + c.rating }, " " + c.rating) : null),
        ] : []));
    }
    rows.push(el("tr", {}, el("td", {}, "Confianza de la detección"), el("td"),
      shots.map((sh) => el("td", { class: sh.included === false ? "lowconf" : null }, fmt(sh.confidence, 2))),
      multi ? [el("td"), el("td")] : []));
    parts.push(el("div", { class: "table-wrap" }, el("table", {}, el("thead", {}, head), el("tbody", {}, rows))));
    parts.push(el("ul", { class: "legend small" },
      Object.entries(STATUS).filter(([k]) => k !== "info").map(([k, v]) =>
        el("li", {}, el("span", { class: "st st-" + k, "aria-hidden": "true" }, v.icon), " " + v.label))));
    parts.push(el("p", { class: "muted small" },
      "Ref. = rango orientativo (ajustable en la configuración). DE = desviación estándar entre tiros: cuanto menor, " +
      "más consistente. Los tiros atenuados tienen confianza baja y no cuentan en la media. Pulsa #n para ir al tiro."));
    const shotWarnings = shots.filter((sh) => sh.warnings && sh.warnings.length);
    if (shotWarnings.length) {
      parts.push(el("details", { class: "warn" }, el("summary", {}, `Avisos técnicos por tiro (${shotWarnings.length})`),
        el("ul", {}, shotWarnings.map((sh) => el("li", {}, `#${sh.index}: ${sh.warnings.join("; ")}`)))));
    }
  }

  if (d.plots && d.plots.length) {
    parts.push(el("h2", {}, "Gráficas"));
    parts.push(el("div", { class: "plots" }, d.plots.map((p) =>
      el("a", { href: p, target: "_blank", rel: "noopener" },
        el("img", { src: p, loading: "lazy", alt: p.split("/").pop() })))));
  }
  app.replaceChildren(...parts);
}

function route() {
  const m = location.hash.match(/^#\/s\/(.+)$/);
  if (m) renderSession(decodeURIComponent(m[1]));
  else renderList();
}

window.addEventListener("hashchange", route);
route();
