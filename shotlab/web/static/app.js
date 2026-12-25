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
const VIEW_NAMES = { side: "lateral", front: "frontal", back: "trasera", diagonal: "diagonal" };
const syncMethod = (m) => ({ audio_palmada: "por el sonido", audio_completo: "por el sonido", audio_sostenido: "por el silbato",
  releases: "por los tiros, sin sonido común" }[m.replace("+releases", "")] || m) + (m.endsWith("+releases") ? ", afinado con los tiros" : "");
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
  if (r.status === 401 && typeof ME !== "undefined" && ME && ME.write && url !== "/api/me") {
    ME = null;  // la sesión caducó: volver a la página de entrada
    setTimeout(route, 0);
  }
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
  if (!items.length && !(ME && ME.write)) {
    app.replaceChildren(el("h1", {}, "Sesiones"), el("p", { class: "muted" },
      "Aún no hay sesiones. Analiza un vídeo con: python -m shotlab analyze <vídeo> --player <nombre>"));
    return;
  }
  // Los clips se abren desde su vídeo completo, y cada cámara, desde la sesión que las reúne
  const ids = new Set(items.map((s) => s.id));
  items = items.filter((s) => !s.parent && !(s.group && ids.has(s.group)));
  const list = el("ul", { class: "list" }, items.map((s) =>
    el("li", {}, el("a", { class: "card", href: "#/s/" + encodeURIComponent(s.id) },
      el("div", { class: "player" }, s.player || "¿?"),
      el("div", { class: "muted small" }, fmtDate(s.recorded_at)),
      el("div", { class: "small" }, s.video || ""),
      el("div", { class: "badges" },
        el("span", { class: "badge" }, `${s.n_shots ?? 0} tiro${s.n_shots === 1 ? "" : "s"}`),
        s.type === "multi" ? el("span", { class: "badge" }, `${s.n_cameras} cámaras${s.synced === false ? "" : " sincronizadas"}`)
          : el("span", { class: "badge grey" }, VIEW_NAMES[s.view] || "lateral"),
        s.synced === false ? el("span", { class: "badge grey" }, "⚠ sin sincronizar") : null,
        s.n_clips ? el("span", { class: "badge" }, `${s.n_clips} clips`) : null,
        s.camera ? el("span", { class: "badge grey" }, s.camera) : null,
        s.has_overlay ? null : el("span", { class: "badge grey" }, "sin esqueleto"),
      ),
    )),
  ));
  const parts = [];
  try {
    const pl = await getJSON("/api/players");
    if (pl.players && pl.players.length) {
      parts.push(el("h1", {}, "Jugadores"), el("ul", { class: "list" }, pl.players.map((p) =>
        el("li", {}, el(p.id ? "a" : "div", { class: "card", href: p.id ? "#/p/" + p.id : null },
          el("div", { class: "player" }, p.name),
          el("div", { class: "muted small" }, p.id
            ? `${p.sessions} sesión${p.sessions === 1 ? "" : "es"} · ${p.shots} tiros válidos`
            : "Sin sesiones analizadas todavía"),
          el("div", { class: "small" }, p.last ? "Última: " + fmtDate(p.last) : ""),
          el("div", { class: "badges" },
            p.last_height_cm ? el("span", { class: "badge grey" }, `${fmt(p.last_height_cm, 0)} cm`) : null,
            ME && ME.role === "admin" && ME.write ? el("span", { class: "badge grey" }, p.owner || "sin dueño") : null))))));
    }
  } catch (e) { /* sin base de datos: solo sesiones */ }
  parts.push(el("h1", {}, "Sesiones"), items.length ? list : el("p", { class: "muted" },
    "Aún no hay sesiones. ", el("a", { href: "#/new" }, "Crea la primera subiendo un vídeo")));
  app.replaceChildren(...parts);
}

function clipCard(id, n, fullVideo) {
  const card = el("article", { class: "clip-card" }, el("p", { class: "muted small" }, `Tiro ${n}: cargando…`));
  getJSON("/api/sessions/" + encodeURIComponent(id)).then((c) => {
    const ses = c.session || {};
    const sh = (c.shots || [])[0] || null;
    const m = (sh && sh.metrics) || {};
    const loose = (c.baskets || []).filter((b) => b.shot === null || b.shot === undefined);
    const made = sh && sh.made !== null && sh.made !== undefined ? sh.made
      : loose.length ? loose.some((b) => b.made) : null;
    const res = made === true ? el("span", { class: "st st-ok" }, "✓ dentro")
      : made === false ? el("span", { class: "st st-out" }, "✗ fuera") : el("span", { class: "muted" }, "resultado ?");
    const range = ses.clip_start_s !== undefined ? `${fmt(ses.clip_start_s, 1)}–${fmt(ses.clip_end_s, 1)} s` : "";
    const facts = [
      m.elbow_at_release_deg != null ? `codo ${fmt(m.elbow_at_release_deg, 0)}°` : null,
      m.knee_flexion_deg != null ? `rodillas ${fmt(m.knee_flexion_deg, 0)}°` : null,
      m.launch_angle_deg != null ? `salida ${fmt(m.launch_angle_deg, 0)}°` : null,
    ].filter(Boolean).join(" · ");
    const dev = ((c.focus || {}).shot_review || []).filter((r) => r.deviates).length;
    card.replaceChildren(
      c.video ? el("video", { src: c.video, controls: "", playsinline: "", preload: "metadata", muted: "", class: "clip-video" }) : null,
      el("div", { class: "clip-meta" },
        el("strong", {}, `Tiro ${n}`), el("span", { class: "muted small" }, " · " + range), " ", res,
        facts ? el("div", { class: "small" }, facts) : null,
        !sh ? el("div", { class: "small muted" }, "La pose no reconoció el tiro en este recorte"
          + (loose.length ? ", pero se ve el balón llegar al aro." : ".")) : null,
        dev ? el("div", { class: "small" }, `⚠ ${dev} medida${dev === 1 ? "" : "s"} fuera de tu forma habitual`) : null,
        el("div", { class: "clip-actions small" },
          el("a", { href: "#/s/" + encodeURIComponent(id) }, "Ver análisis del tiro →"),
          fullVideo && ses.clip_start_s !== undefined ? el("button", { type: "button", class: "linklike",
            onclick: () => { fullVideo.currentTime = ses.clip_start_s; fullVideo.scrollIntoView({ behavior: "smooth", block: "nearest" }); } },
          "Ver en el vídeo completo") : null)));
  }).catch(() => card.replaceChildren(el("a", { href: "#/s/" + encodeURIComponent(id) }, `Tiro ${n}`)));
  return card;
}

function groupClipCard(id, c, shots, fullVideo) {
  // Clip del vídeo combinado: solo vídeo, las medidas son las del tiro en la sesión
  const sh = shots.find((x) => x.index === c.shot) || {};
  const m = sh.metrics || {};
  const facts = [
    m.elbow_at_release_deg != null ? `codo ${fmt(m.elbow_at_release_deg, 0)}°` : null,
    m.knee_flexion_deg != null ? `rodillas ${fmt(m.knee_flexion_deg, 0)}°` : null,
    m.launch_angle_deg != null ? `salida ${fmt(m.launch_angle_deg, 0)}°` : null,
  ].filter(Boolean).join(" · ");
  return el("article", { class: "clip-card" },
    el("video", { src: `/media/${encodeURIComponent(id)}/clips/${encodeURIComponent(c.file)}`, controls: "", playsinline: "",
      preload: "metadata", muted: "", class: "clip-video" }),
    el("div", { class: "clip-meta" },
      el("strong", {}, `Tiro ${c.shot}`), el("span", { class: "muted small" }, ` · ${fmt(c.start_s, 1)}–${fmt(c.end_s, 1)} s `),
      sh.made === true ? el("span", { class: "st st-ok" }, "✓ dentro")
        : sh.made === false ? el("span", { class: "st st-out" }, "✗ fuera") : el("span", { class: "muted" }, "resultado ?"),
      facts ? el("div", { class: "small" }, facts) : null,
      sh.included === false ? el("div", { class: "small muted" }, "Detección dudosa: no cuenta en las medias") : null,
      fullVideo ? el("div", { class: "clip-actions small" }, el("button", { type: "button", class: "linklike",
        onclick: () => { fullVideo.currentTime = c.start_s; fullVideo.scrollIntoView({ behavior: "smooth", block: "nearest" }); } },
      "Ver en el vídeo completo")) : null));
}

function safeUrl(u) {
  // Solo enlaces http(s) a la publicación original; nada de javascript: ni rutas relativas
  try { const x = new URL(u); return x.protocol === "https:" || x.protocol === "http:" ? x.href : null; }
  catch (e) { return null; }
}

function renderFocus(f) {
  if (!f) return null;
  const sec = el("section", { class: "focus", "aria-label": "Qué trabajar" }, el("h2", {}, "Qué trabajar"));
  if (f.status === "tiro_individual") {
    sec.querySelector("h2").textContent = "Este tiro frente a tu forma habitual";
    sec.append(el("p", { class: "muted small" }, f.message));
    if (f.parent_priority) {
      sec.append(el("p", { class: "small" }, "Prioridad del vídeo completo: ",
        el("strong", {}, f.parent_priority.name), f.parent_priority.orientative ? " (orientativo)" : ""));
    }
    const rows = (f.shot_review || []);
    if (rows.length) {
      sec.append(el("div", { class: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {}, el("th", {}, "Medida"), el("th", {}, "Este tiro"), el("th", {}, "Habitual"),
          el("th", {}, ""))),
        el("tbody", {}, rows.map((r) => el("tr", { class: r.deviates ? "" : "lowconf" },
          el("td", {}, r.label + (r.is_parent_priority ? " ★" : "")),
          el("td", {}, `${fmt(r.value, 2)}${r.unit === "°" ? "°" : r.unit ? " " + r.unit : ""}`),
          el("td", {}, `${fmt(r.baseline, 2)} (${r.n_history} tiros)`),
          el("td", {}, r.deviates ? el("span", { class: "st st-out" }, "✗ se desvía") : el("span", { class: "st st-ok" }, "✓"))))))));
      sec.append(el("p", { class: "muted small" }, "★ = medida del fallo prioritario del vídeo completo."));
    } else {
      sec.append(el("p", { class: "muted small" }, "Aún no hay suficientes tiros anteriores para comparar."));
    }
  } else if (!f.priorities || !f.priorities.length) {
    sec.append(el("p", { class: f.status === "sin_fallos" ? "focus-ok" : "muted" },
      f.status === "sin_fallos" ? "✓ " + f.message : f.message || "Sin datos suficientes."));
  }
  (f.priorities || []).forEach((p, i) => {
    const card = el("article", { class: "focus-card" + (p.orientative ? " orientative" : "") },
      el("div", { class: "focus-head" },
        el("span", { class: "focus-num", "aria-hidden": "true" }, String(i + 1)),
        el("strong", {}, p.name),
        p.orientative ? el("span", { class: "badge grey", title: "Fiabilidad baja: tómalo como una pista" }, "orientativo") : null),
      el("p", { class: "small" }, p.why),
      p.evidence_text && p.evidence_text.length ? el("ul", { class: "focus-ev small" }, p.evidence_text.map((t) => el("li", {}, t))) : null,
      p.notes && p.notes.length ? el("ul", { class: "focus-notes small" }, p.notes.map((t) => el("li", {}, "⚠ " + t))) : null);
    if (p.drills && p.drills.length) {
      card.append(el("h3", {}, "Ejercicios"), el("ol", { class: "drills" }, p.drills.map((dr) => {
        const url = safeUrl(dr.source_url);
        return el("li", {},
          el("strong", {}, dr.name), el("span", { class: "muted small" },
            ` · ${fmt(dr.duration_min, 0)} min · ${dr.level}${dr.home_friendly ? " · en casa" : ""}${dr.needs_hoop ? " · con aro" : ""}`),
          dr.draft ? el("span", { class: "badge grey" }, "borrador") : null,
          dr.steps ? el("div", { class: "small" }, dr.steps) : null,
          url ? el("div", { class: "small" }, el("a", { href: url, target: "_blank", rel: "noopener noreferrer" },
            "Ver la publicación original ↗")) : null);
      })));
    } else {
      card.append(el("p", { class: "muted small" }, "Sin ejercicios en el catálogo para este fallo (python -m shotlab drills build)."));
    }
    sec.append(card);
  });
  if (f.routine && f.routine.blocks) {
    sec.append(el("div", { class: "routine" }, el("h3", {}, `Mini-rutina de ${fmt(f.routine.total_min, 0)} minutos`),
      el("ol", {}, f.routine.blocks.map((b) => el("li", {}, el("span", { class: "routine-min" }, `${fmt(b.min, 1)}′`), " ", b.what)))));
  }
  sec.append(el("p", { class: "muted small" }, f.disclaimer || ""));
  return sec;
}

function shortDate(iso) {
  const d = new Date(iso);
  return isNaN(d) ? (iso || "") : d.toLocaleDateString("es-ES", { day: "numeric", month: "short" });
}

function kpi(label, value, sub) {
  return el("div", { class: "kpi" }, el("div", { class: "kpi-value" }, value), el("div", { class: "kpi-label" }, label),
    sub ? el("div", { class: "kpi-sub muted small" }, sub) : null);
}

async function renderPlayer(id) {
  app.replaceChildren(el("p", { class: "muted" }, "Cargando jugador…"));
  let d;
  try {
    d = await getJSON("/api/players/" + encodeURIComponent(id));
  } catch (e) {
    app.replaceChildren(el("p", {}, el("a", { href: "#/" }, "← Inicio")),
      el("p", { class: "warn" }, "No se pudo abrir el jugador: " + e.message));
    return;
  }
  document.title = `${d.name} · ShotLab`;
  const t = d.totals;
  const h = d.heights || [];
  const hDelta = h.length > 1 ? h[h.length - 1].height_cm - h[0].height_cm : null;
  const madePct = t.made_known ? Math.round((100 * t.made) / t.made_known) : null;
  const parts = [
    el("p", { class: "small" }, el("a", { href: "#/" }, "← Inicio")),
    el("h1", {}, d.name),
    el("p", { class: "muted small" }, t.first ? `${fmtDate(t.first)} → ${fmtDate(t.last)}` : "Sin sesiones"),
    el("div", { class: "kpis" },
      kpi("Sesiones", String(t.sessions)),
      kpi("Tiros válidos", String(t.shots)),
      kpi("Aciertos", madePct === null ? "—" : `${madePct} %`, t.made_known ? `${t.made} de ${t.made_known} con resultado` : "sin aro marcado"),
      kpi("Estatura", h.length ? `${fmt(h[h.length - 1].height_cm, 0)} cm` : "—",
        hDelta ? `${hDelta > 0 ? "+" : ""}${fmt(hDelta, 0)} cm desde ${shortDate(h[0].date)}` : null)),
  ];

  // Fase 5: ¿mejoró el fallo prioritario de la sesión anterior?
  const tr = d.focus_trend;
  if (tr) {
    const icon = { mejorado: ["✓", "st-ok"], empeorado: ["✗", "st-out"], se_mantiene: ["=", "st-near"],
      pendiente: ["·", "st-approx"], sin_datos: ["?", "st-approx"] }[tr.status] || ["·", "st-approx"];
    const card = el("section", { class: "focus trend", "aria-label": "Evolución del fallo prioritario" },
      el("h2", {}, "Fallo prioritario"),
      el("p", {}, el("span", { class: "st " + icon[1], "aria-hidden": "true" }, icon[0]), " ", tr.text,
        tr.orientative ? el("span", { class: "badge grey" }, "orientativo") : null),
      el("p", { class: "muted small" }, tr.to_date
        ? `Prioridad marcada el ${fmtDate(tr.from_date)} y medida de nuevo el ${fmtDate(tr.to_date)}.`
        : `Prioridad marcada el ${fmtDate(tr.from_date)}.`));
    const rows = (d.focus_trend_history || []);
    if (rows.length) {
      const order = new Map(d.sessions.map((s, i) => [s.session_dir, i]));
      const pts = rows.slice().sort((a, b) => (order.get(a.session_dir) ?? 0) - (order.get(b.session_dir) ?? 0))
        .map((r) => ({ label: shortDate(r.recorded_at), tooltipTitle: fmtDate(r.recorded_at), mean: r.mean, sd: r.sd,
          n: r.n, approx: r.n_approx > 0 }));
      const unit = tr.unit === "°" ? "°" : tr.unit;
      card.append(evolutionChart({ title: tr.label + (tr.unit && tr.unit !== "°" ? ` (${tr.unit})` : ""),
        unit, nd: tr.nd, points: pts, explain: tr.explain }));
      card.append(el("p", { class: "muted small" }, tr.direction > 0
        ? "Para este fallo, cuanto más bajo, mejor." : "Para este fallo, cuanto más alto, mejor."));
    }
    parts.push(card);
  }

  // Evolución: una gráfica por métrica con datos
  const sessIndex = new Map(d.sessions.map((s, i) => [s.session_dir, i]));
  const labels = d.sessions.map((s, i) => {
    const sameDay = d.sessions.filter((o) => shortDate(o.recorded_at) === shortDate(s.recorded_at));
    return { label: shortDate(s.recorded_at), sub: sameDay.length > 1 ? `#${sameDay.indexOf(s) + 1}` : "",
      title: fmtDate(s.recorded_at) };
  });
  const charts = [];
  for (const md of d.metrics) {
    const rows = d.history.filter((r) => r.key === md.key);
    if (!rows.length) continue;
    const byS = new Map(rows.map((r) => [r.session_dir, r]));
    const shotsByS = new Map();
    d.shots.filter((x) => x.key === md.key).forEach((x) => {
      if (!shotsByS.has(x.session_dir)) shotsByS.set(x.session_dir, []);
      shotsByS.get(x.session_dir).push(x.value);
    });
    const points = d.sessions.filter((s) => byS.has(s.session_dir)).map((s) => {
      const r = byS.get(s.session_dir);
      const L = labels[sessIndex.get(s.session_dir)];
      const viewTxt = VIEW_NAMES[s.view_estimated] || s.view_estimated || "?";
      return { label: L.label, sub: L.sub, tooltipTitle: L.title, mean: r.mean, sd: r.sd, n: r.n,
        approx: r.n_approx > 0, shots: shotsByS.get(s.session_dir) || [],
        extra: `vista ${viewTxt}${s.fps ? ` · ${fmt(s.fps, 0)} fps` : ""}` };
    });
    const unit = md.unit === "°" ? "°" : md.unit;
    // Tu zona habitual: el 50 % central de todos tus tiros (con al menos 5)
    const all = [].concat(...[...shotsByS.values()]).filter((v) => isFinite(v)).sort((a, b) => a - b);
    const q = (p) => all[Math.min(all.length - 1, Math.max(0, Math.round(p * (all.length - 1))))];
    const personal = all.length >= 5 ? [q(0.25), q(0.75)] : null;
    charts.push(evolutionChart({ title: md.label + (md.unit && md.unit !== "°" ? ` (${md.unit})` : ""),
      unit, nd: md.nd, points, reference: md.reference, personal, explain: md.explain }));
  }
  if (h.length) {
    charts.push(evolutionChart({ title: "Estatura (cm)", unit: "cm", nd: 0, explain: (d.explain || {}).height_cm,
      points: h.map((x) => ({ label: shortDate(x.date), tooltipTitle: fmtDate(x.date), mean: x.height_cm })) }));
  }
  const madeSess = d.sessions.filter((s) => s.made_known > 0);
  if (madeSess.length) {
    charts.push(evolutionChart({ title: "Aciertos por sesión (%)", unit: "%", nd: 0, explain: (d.explain || {}).made_pct,
      points: madeSess.map((s) => ({ label: shortDate(s.recorded_at), tooltipTitle: fmtDate(s.recorded_at),
        mean: (100 * s.made) / s.made_known, n: s.made_known, extra: `${s.made} de ${s.made_known}` })) }));
  }
  parts.push(el("h2", {}, "Evolución"));
  if (charts.length) {
    parts.push(el("p", { class: "muted small" },
      "Cómo leerlas: cada punto azul es la media de una sesión y su barra, lo que varían los tiros entre sí " +
      "(cuanto más corta, más constante); los puntos grises son cada tiro. Banda gris: rango orientativo general " +
      "(referencias de técnica, no normas: dependen de la edad y del tipo de tiro). Banda azul clara: tu zona " +
      "habitual, donde caen la mitad central de tus tiros. Punto hueco (≈): medido en vista no lateral, aproximado. " +
      "Las sesiones van en orden, no a escala de tiempo."),
      el("div", { class: "charts" }, charts));
  } else {
    parts.push(el("p", { class: "muted" }, "Aún no hay métricas guardadas para este jugador."));
  }

  // Sesiones del jugador
  parts.push(el("h2", {}, "Sesiones"));
  parts.push(el("div", { class: "table-wrap" }, el("table", {},
    el("thead", {}, el("tr", {}, el("th", {}, "Fecha"), el("th", {}, "Vídeo"), el("th", {}, "Vista"),
      el("th", {}, "fps"), el("th", {}, "Tiros"), el("th", {}, "Aciertos"))),
    el("tbody", {}, d.sessions.slice().reverse().map((s) => el("tr", {},
      el("td", {}, s.available ? el("a", { href: "#/s/" + encodeURIComponent(s.session_dir) }, fmtDate(s.recorded_at))
        : fmtDate(s.recorded_at)),
      el("td", {}, (s.video || "") + (s.sync_group ? " · en grupo" : "")),
      el("td", {}, VIEW_NAMES[s.view_estimated] || "—"),
      el("td", {}, fmt(s.fps, 0)), el("td", {}, String(s.shots_ok ?? 0)),
      el("td", {}, s.made_known ? `${s.made}/${s.made_known}` : "—")))))));
  app.replaceChildren(...parts);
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
    sessionActions(d, id),
  ];

  let video = null;
  const videoParts = [];
  if (d.video) {
    video = el("video", { src: d.video, controls: "", playsinline: "", preload: "metadata", muted: "" });
    videoParts.push(el("div", { class: "video-wrap" }, video));
    const speeds = [1, 0.5, 0.25, 0.1].map((r) =>
      el("button", { type: "button", onclick: () => { video.playbackRate = r; } }, `×${r}`));
    const step = (dir) => () => {
      video.pause();
      const fps = s.fps || 30;
      video.currentTime = Math.max(0, video.currentTime + dir / fps);
    };
    videoParts.push(el("div", { class: "controls" },
      el("button", { type: "button", onclick: step(-1), "aria-label": "Frame anterior" }, "◀ frame"),
      el("button", { type: "button", onclick: step(1), "aria-label": "Frame siguiente" }, "frame ▶"),
      ...speeds));
    if (d.video_kind === "normalized.mp4") {
      videoParts.push(el("p", { class: "muted small" }, "Vídeo normalizado (el vídeo con esqueleto aún no se genera)."));
    }
  } else {
    videoParts.push(el("p", { class: "muted" }, "Sin vídeo en esta sesión."));
  }
  if (s.clips && s.clips.length) {
    // Panel: el vídeo completo en la cabecera y, dentro, un acceso a cada recorte
    const grid = el("div", { class: "clip-grid" });
    s.clips.forEach((c, i) => grid.append(clipCard(c, i + 1, video)));
    parts.push(el("section", { class: "clip-panel", id: "clip-panel", "aria-label": "Vídeo completo y recortes" },
      el("div", { class: "clip-panel-head" }, el("h2", {}, "Vídeo completo"), ...videoParts),
      el("div", { class: "clip-panel-body" },
        el("h3", {}, `Recortes: un tiro por clip (${s.clips.length})`),
        el("p", { class: "muted small" }, "Cada recorte tiene su propio análisis: vídeo con esqueleto, métricas, resultado y qué trabajar."),
        grid)));
  } else if (s.group_clips && s.group_clips.length) {
    parts.push(el("section", { class: "clip-panel", id: "clip-panel", "aria-label": "Vídeo completo y recortes" },
      el("div", { class: "clip-panel-head" }, el("h2", {}, "Vídeo completo"), ...videoParts),
      el("div", { class: "clip-panel-body" },
        el("h3", {}, `Recortes: un tiro por clip (${s.group_clips.length})`),
        el("p", { class: "muted small" }, "Todas las cámaras a la vez, sincronizadas."),
        el("div", { class: "clip-grid" }, s.group_clips.map((c) => groupClipCard(id, c, d.shots || [], video))))));
  } else {
    parts.push(...videoParts);
  }

  if (d.sync && d.sync.cameras) {
    parts.push(el("h2", {}, "Cámaras"));
    if (s.synced === false) {
      parts.push(el("p", { class: "warn" }, "No se han podido sincronizar todas las cámaras: no se reconoce un mismo sonido claro " +
        "en los vídeos. Cada una tiene su análisis por separado. La próxima vez, da una palmada fuerte o toca el silbato " +
        "cuando ya estén grabando todas."));
    }
    parts.push(el("ul", { class: "cams" }, d.sync.cameras.map((c) =>
      el("li", {},
        el("a", { href: "#/s/" + encodeURIComponent(c.session) }, c.camera),
        el("span", { class: "muted small" }, " · " + (c.method === "referencia" ? "referencia"
          : c.synced === false ? "sin sincronizar" : `desfase ${fmt(c.offset_s, 3)} s (${syncMethod(c.method)})`)
          + (c.view ? ` · vista ${VIEW_NAMES[c.view] || c.view}` : "")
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

  if (s.sync && s.sync.group && s.type !== "multi") {
    parts.splice(1, 0, el("p", { class: "small" }, el("a", { href: "#/s/" + encodeURIComponent(s.sync.group) },
      "↑ Sesión completa, con todas las cámaras")));
  }
  // Cada clip enlaza a su vídeo completo
  if (s.parent) {
    parts.splice(1, 0, el("p", { class: "small" }, el("a", { href: "#/s/" + encodeURIComponent(s.parent) },
      `↑ Tiro ${s.clip_index} del vídeo completo`)));
  }

  const focusBlock = renderFocus(d.focus);
  if (focusBlock) {
    const iSum = parts.findIndex((e) => e && e.getAttribute && e.getAttribute("aria-label") === "Resumen");
    const iMeta = parts.findIndex((e) => e && e.tagName === "H1") + 2;  // tras el título y la línea de datos
    parts.splice(iSum >= 0 ? iSum + 1 : iMeta, 0, focusBlock);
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
      ? d.metric_defs.map((m) => [m.key, m.label, m.unit === "°" ? "°" : (m.unit ? " " + m.unit : ""), m.nd, m.reference, m.explain])
      : METRICS.map(([k, l, u, nd]) => [k, l, u, nd, null, ""]);
    const cons = d.consistency || {};
    const multi = shots.length > 1;
    const head = el("tr", {}, el("th", {}, "Métrica"), el("th", {}, "Ref."),
      shots.map((sh) => el("th", { class: sh.included === false ? "lowconf" : null },
        el("button", { type: "button", onclick: seek(sh.start_t), title: "Ir al tiro en el vídeo" }, `#${sh.index}`))),
      multi ? [el("th", {}, "Media"), el("th", {}, "DE")] : []);
    const rows = [];
    if (shots.some((sh) => sh.made !== null && sh.made !== undefined)) {
      const known = shots.filter((sh) => (sh.included !== false || (sh.made_source || "").startsWith("manual")) && sh.made !== null && sh.made !== undefined);
      const made = known.filter((sh) => sh.made).length;
      rows.push(el("tr", {}, el("td", {}, "Resultado"), el("td"),
        shots.map((sh) => el("td", {
          class: sh.included === false ? "lowconf" : null,
          title: (sh.made_reason || "") + ((sh.made_source || "").startsWith("manual") ? " (indicado a mano)" : ""),
        }, sh.made === true ? el("span", { class: "st st-ok" }, "✓ dentro")
          : sh.made === false ? el("span", { class: "st st-out" }, "✗ fuera") : "?")),
        multi ? [el("td", { class: "stat" }, known.length ? `${made}/${known.length}` : "—"), el("td")] : []));
    }
    rows.push(el("tr", {}, el("td", {}, "Release (s en vídeo)"), el("td"),
      shots.map((sh) => el("td", {}, fmt(sh.release_t, 2))), multi ? [el("td"), el("td")] : []));
    for (const [key, label, unit, nd, ref, explain] of defs) {
      const vals = shots.map((sh) => (sh.metrics || {})[key]);
      const states = shots.map((sh) => (sh.assessment || {})[key]);
      if (vals.every((v) => v === null || v === undefined) && states.every((st) => !st || st === "na")) continue;
      const c = cons[key];
      let m = null, sd = null;
      if (c) { m = c.mean; sd = c.sd; } else { [m, sd] = meanSd(vals); }
      const refTxt = ref ? `${fmt(ref[0], 0)}–${fmt(ref[1], 0)}${unit.trim() === "°" ? "°" : ""}` : "";
      rows.push(el("tr", {}, el("td", { title: explain || null, class: explain ? "has-explain" : null },
        label + (unit && unit.trim() !== "°" ? ` (${unit.trim()})` : "")),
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
      "Pasa el ratón (o mantén pulsado) sobre una métrica para ver qué mide. Ref. = rango orientativo general (ajustable en la configuración). DE = desviación estándar entre tiros: cuanto menor, " +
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
  // El panel del vídeo completo con sus recortes va justo debajo del título
  const iPanel = parts.findIndex((e) => e && e.id === "clip-panel");
  if (iPanel >= 0) {
    const [panel] = parts.splice(iPanel, 1);
    parts.splice(parts.findIndex((e) => e && e.tagName === "H1") + 2, 0, panel);
  }
  app.replaceChildren(...parts);
}

async function route() {
  await loadMe();
  if (ME.write && !ME.logged_in) { renderLogin(); return; }
  const m = location.hash.match(/^#\/s\/(.+)$/);
  const p = location.hash.match(/^#\/p\/(\d+)$/);
  if (m) renderSession(decodeURIComponent(m[1]));
  else if (p) renderPlayer(p[1]);
  else if (location.hash === "#/new") renderNew();
  else if (location.hash === "#/jobs") renderJobs();
  else if (location.hash === "#/users") renderUsers();
  else if (location.hash === "#/account") renderAccount();
  else renderList();
  window.scrollTo(0, 0);
}

window.addEventListener("hashchange", route);
document.addEventListener("DOMContentLoaded", route);  // tras cargar studio.js
