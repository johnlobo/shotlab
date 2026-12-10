"use strict";
// Gráficas SVG sin dependencias para el visor de ShotLab (fase 4).
// Una serie por gráfica (media por sesión ± DE), tiros individuales como puntos tenues,
// banda de rango orientativo, tooltip con ratón y teclado, y tabla equivalente.
// Los colores vienen de variables CSS (modo claro/oscuro); nada de estilos en línea (CSP).

const SVGNS = "http://www.w3.org/2000/svg";

function svg(tag, attrs = {}, ...children) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) e.setAttribute(k, String(v));
  }
  for (const c of children.flat()) if (c) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}

function niceTicks(lo, hi, count = 4) {
  const span = hi - lo || 1;
  const raw = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || 10 * mag;
  const start = Math.ceil(lo / step) * step;
  const out = [];
  for (let v = start; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

/**
 * evolutionChart({ title, unit, nd, points: [{label, sub, mean, sd, n, approx, shots: [v...], extra}],
 *                  reference: [lo, hi] | null, valueFmt })
 * Devuelve un <figure> con el SVG, el tooltip y una tabla desplegable.
 */
function evolutionChart(opts) {
  const { title, unit = "", nd = 0, points, reference = null, personal = null, explain = "" } = opts;
  const fmtV = (v, d = nd) => (v === null || v === undefined || !isFinite(v) ? "—"
    : Number(v).toFixed(d).replace(".", ",") + (unit === "°" ? "°" : unit ? " " + unit : ""));
  const W = 640, H = 236, m = { t: 20, r: 16, b: 38, l: 48 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;

  const vals = [];
  points.forEach((p) => {
    if (isFinite(p.mean)) { vals.push(p.mean); if (isFinite(p.sd)) vals.push(p.mean - p.sd, p.mean + p.sd); }
    (p.shots || []).forEach((v) => isFinite(v) && vals.push(v));
  });
  if (reference) vals.push(reference[0], reference[1]);
  if (personal) vals.push(personal[0], personal[1]);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (!isFinite(lo)) { lo = 0; hi = 1; }
  const pad = (hi - lo) * 0.12 || Math.abs(hi) * 0.1 || 1;
  lo -= pad; hi += pad;
  const n = points.length;
  const x = (i) => m.l + ((i + 0.5) * iw) / n;  // medio hueco de margen a cada lado
  const y = (v) => m.t + ih - ((v - lo) / (hi - lo)) * ih;

  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img",
    "aria-label": `${title}: evolución por sesión` });
  // Rejilla y eje Y (recesivos)
  for (const t of niceTicks(lo, hi)) {
    root.append(svg("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: "grid" }));
    root.append(svg("text", { x: m.l - 6, y: y(t) + 4, class: "tick", "text-anchor": "end" },
      Number(t).toFixed(Math.max(0, nd)).replace(".", ",")));
  }
  // Tu zona habitual (50 % central de tus tiros): banda azul clara, por debajo de la general
  if (personal) {
    const top = y(Math.min(personal[1], hi)), bot = y(Math.max(personal[0], lo));
    if (bot > top) root.append(svg("rect", { x: m.l, y: top, width: iw, height: Math.max(bot - top, 2), class: "personal-band" }));
  }
  // Banda de referencia general (orientativa)
  if (reference) {
    const top = y(Math.min(reference[1], hi)), bot = y(Math.max(reference[0], lo));
    if (bot > top) {
      root.append(svg("rect", { x: m.l, y: top, width: iw, height: bot - top, class: "ref-band" }));
      const above = top - m.t >= 12;  // fuera de la banda si cabe, para no pisar los datos
      root.append(svg("text", { x: W - m.r - 2, y: above ? top - 3 : top + 11, class: "ref-label",
        "text-anchor": "end" }, "rango orientativo"));
    }
  }
  // Etiquetas del eje X (fechas); se aclaran si hay muchas
  const every = Math.max(1, Math.ceil(n / 8));
  points.forEach((p, i) => {
    if (i % every === 0 || i === n - 1) {
      root.append(svg("text", { x: x(i), y: H - m.b + 16, class: "tick", "text-anchor": "middle" }, p.label));
      if (p.sub) root.append(svg("text", { x: x(i), y: H - m.b + 29, class: "tick sub", "text-anchor": "middle" }, p.sub));
    }
  });
  // Tiros individuales (tenues)
  points.forEach((p, i) => (p.shots || []).forEach((v, k) => {
    const jitter = ((k % 5) - 2) * 3;
    root.append(svg("circle", { cx: x(i) + jitter, cy: y(v), r: 2.5, class: "shot-dot" }));
  }));
  // Barras de error ± DE
  points.forEach((p, i) => {
    if (isFinite(p.mean) && isFinite(p.sd) && p.sd > 0) {
      root.append(svg("line", { x1: x(i), x2: x(i), y1: y(p.mean - p.sd), y2: y(p.mean + p.sd), class: "err" }));
    }
  });
  // Línea de medias
  const path = points.map((p, i) => (isFinite(p.mean) ? `${x(i)},${y(p.mean)}` : null)).filter(Boolean);
  if (path.length > 1) root.append(svg("polyline", { points: path.join(" "), class: "mean-line" }));
  // Marcadores (anillo del color de la superficie; huecos si son aproximados)
  points.forEach((p, i) => {
    if (isFinite(p.mean)) {
      root.append(svg("circle", { cx: x(i), cy: y(p.mean), r: 5, class: p.approx ? "mean-dot approx" : "mean-dot" }));
    }
  });

  // Capa interactiva: cruz + tooltip, con zonas amplias y accesibles por teclado
  const cross = svg("line", { x1: 0, x2: 0, y1: m.t, y2: m.t + ih, class: "crosshair", visibility: "hidden" });
  root.append(cross);
  const wrap = el("div", { class: "chart-wrap" });
  const tip = el("div", { class: "tooltip", role: "status", hidden: "" });
  const colW = iw / n;
  const show = (i) => {
    const p = points[i];
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(
      el("strong", {}, p.tooltipTitle || p.label),
      el("div", {}, `Media: ${fmtV(p.mean)}${isFinite(p.sd) ? ` · DE ${fmtV(p.sd, nd + 1)}` : ""}`),
      p.n !== undefined ? el("div", {}, `${p.n} tiro${p.n === 1 ? "" : "s"}${p.approx ? " · ≈ vista no lateral" : ""}`) : null,
      p.extra ? el("div", { class: "muted" }, p.extra) : null);
    tip.hidden = false;
    const leftPct = (x(i) / W) * 100;
    tip.classList.toggle("right", leftPct > 60);
    tip.style.left = leftPct > 60 ? "" : `${leftPct}%`;  // CSSOM: permitido por la CSP (no es style inline)
    tip.style.right = leftPct > 60 ? `${100 - leftPct}%` : "";
  };
  const hide = () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; };
  points.forEach((p, i) => {
    const hit = svg("rect", { x: x(i) - colW / 2, y: m.t, width: colW, height: ih, class: "hit", tabindex: 0,
      "aria-label": `${p.tooltipTitle || p.label}: ${fmtV(p.mean)}` });
    hit.addEventListener("mouseenter", () => show(i));
    hit.addEventListener("focus", () => show(i));
    hit.addEventListener("mouseleave", hide);
    hit.addEventListener("blur", hide);
    hit.addEventListener("touchstart", () => show(i), { passive: true });
    root.append(hit);
  });
  wrap.append(root, tip);

  // Tabla equivalente
  const table = el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Sesión"), el("th", {}, "Media"),
    el("th", {}, "DE"), el("th", {}, "Tiros"))),
  el("tbody", {}, points.map((p) => el("tr", {}, el("td", {}, p.tooltipTitle || p.label),
    el("td", {}, fmtV(p.mean) + (p.approx ? " ≈" : "")), el("td", {}, fmtV(p.sd, nd + 1)),
    el("td", {}, p.n ?? "—")))));
  const legend = [];
  if (reference) legend.push(el("span", { class: "lg" }, el("i", { class: "sw sw-ref" }), " rango orientativo general"));
  if (personal) legend.push(el("span", { class: "lg" }, el("i", { class: "sw sw-personal" }),
    ` tu zona habitual (${fmtV(personal[0])}–${fmtV(personal[1])})`));
  return el("figure", { class: "chart-card" },
    el("figcaption", {}, el("strong", {}, title), explain ? el("p", { class: "chart-explain" }, explain) : null),
    wrap,
    legend.length ? el("div", { class: "chart-legend small" }, legend) : null,
    el("details", { class: "small" }, el("summary", {}, "Ver tabla"), el("div", { class: "table-wrap" }, table)));
}
