"use strict";
// Modo escritura del visor: nueva sesión (subida de vídeos), trabajos, usuarios y acciones de sesión.
// Usa el(), getJSON(), fmtDate() y fmt() de app.js. Todo el texto con textContent (nunca innerHTML).

let ME = null;

async function loadMe(force) {
  if (ME && !force) return ME;
  try { ME = await getJSON("/api/me"); } catch (e) { ME = { write: false, role: "admin", logged_in: true }; }
  renderNav();
  return ME;
}

function renderLogin() {
  document.title = "Entrar · ShotLab";
  const user = el("input", { type: "text", autocomplete: "username", autocapitalize: "none", required: "", maxlength: "40" });
  const pass = el("input", { type: "password", autocomplete: "current-password", required: "" });
  const msg = el("div");
  const go = el("button", { type: "submit", class: "primary" }, "Entrar");
  const form = el("form", { class: "studio login" },
    el("fieldset", {}, el("legend", {}, "Entrar"),
      field("Usuario", user), field("Contraseña", pass), el("div", { class: "row" }, go), msg));
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    msg.replaceChildren();
    go.disabled = true;
    try {
      await api("POST", "/api/login", { username: user.value, password: pass.value });
      await loadMe(true);
      route();
    } catch (e) { msg.replaceChildren(notice("error", e.message)); go.disabled = false; pass.value = ""; pass.focus(); }
  });
  app.replaceChildren(el("h1", {}, "ShotLab"), form,
    ME && ME.has_users === false ? el("p", { class: "muted small" },
      "Aún no hay cuentas. Crea el primer administrador en el servidor: python -m shotlab user add <nombre> --admin") : null);
  user.focus();
}

async function logout() {
  try { await api("POST", "/api/logout"); } catch (e) { /* da igual */ }
  ME = null;
  await loadMe(true);
  location.hash = "#/";
  route();
}

async function renderAccount() {
  document.title = "Mi cuenta · ShotLab";
  const cur = el("input", { type: "password", autocomplete: "current-password" });
  const n1 = el("input", { type: "password", autocomplete: "new-password", minlength: "10" });
  const n2 = el("input", { type: "password", autocomplete: "new-password", minlength: "10" });
  const msg = el("div");
  const form = el("form", { class: "studio" },
    el("fieldset", {}, el("legend", {}, "Cambiar contraseña"),
      field("Contraseña actual", cur), field("Nueva contraseña", n1, "Al menos 10 caracteres."), field("Repite la nueva", n2),
      el("div", { class: "row" }, el("button", { type: "submit", class: "primary" }, "Cambiar"))), msg);
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if (n1.value !== n2.value) { msg.replaceChildren(notice("error", "Las contraseñas nuevas no coinciden.")); return; }
    try {
      await api("POST", "/api/me/password", { current: cur.value, new: n1.value });
      ME = null;
      await loadMe(true);
      app.replaceChildren(notice("ok", "Contraseña cambiada. Entra de nuevo con la nueva."));
      setTimeout(route, 1500);
    } catch (e) { msg.replaceChildren(notice("error", e.message)); }
  });
  app.replaceChildren(el("h1", {}, "Mi cuenta"),
    el("p", { class: "muted" }, `Usuario: ${ME.username}${ME.role === "admin" ? " (administrador)" : ""}`), form);
}

function renderNav() {
  const nav = document.getElementById("nav");
  const sub = document.querySelector("header.top .sub");
  if (!nav) return;
  if (!ME || !ME.write || !ME.logged_in) {
    if (sub) sub.textContent = ME && ME.write ? "" : "visor de sesiones · solo lectura";
    nav.replaceChildren();
    return;
  }
  if (sub) sub.textContent = "";
  nav.replaceChildren(
    el("a", { href: "#/" }, "Sesiones"),
    el("a", { href: "#/new", class: "primary-link" }, "+ Nueva sesión"),
    el("a", { href: "#/jobs" }, "Análisis"),
    ME.role === "admin" ? el("a", { href: "#/users" }, "Usuarios") : null,
    el("a", { href: "#/account", class: "who", title: "Mi cuenta" },
      ME.username + (ME.role === "admin" ? " · admin" : "")),
    el("button", { type: "button", class: "linklike", onclick: logout }, "Salir"));
}

async function api(method, url, body) {
  const r = await fetch(url, {
    method, credentials: "same-origin",
    headers: { "X-ShotLab": "1", ...(body !== undefined ? { "Content-Type": "application/json" } : {}) },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  let data = null;
  try { data = await r.json(); } catch (e) { /* sin cuerpo */ }
  if (!r.ok) throw Object.assign(new Error((data && data.detail) || `${r.status} ${r.statusText}`), { status: r.status });
  return data;
}

function notice(kind, text) {
  return el("p", { class: kind === "error" ? "warn" : "ok-msg", role: kind === "error" ? "alert" : "status" }, text);
}

function field(label, input, help) {
  return el("label", { class: "field" }, el("span", { class: "flabel" }, label), input,
    help ? el("span", { class: "muted small" }, help) : null);
}

// ---------- Nueva sesión ----------

async function renderNew() {
  document.title = "Nueva sesión · ShotLab";
  await loadMe();
  if (!ME.write) { app.replaceChildren(notice("error", "Este visor es de solo lectura.")); return; }
  app.replaceChildren(el("p", { class: "muted" }, "Cargando…"));
  let players = [];
  try { players = (await getJSON("/api/players")).players || []; } catch (e) { /* vacío */ }
  const msg = el("div");

  // --- jugador ---
  const sel = el("select", { required: "" },
    el("option", { value: "" }, players.length ? "Elige jugador…" : "Crea primero un jugador"),
    players.map((p) => el("option", { value: p.name }, p.name + (ME.role === "admin" && p.owner ? ` (${p.owner})` : ""))));
  const byName = Object.fromEntries(players.map((p) => [p.name, p]));
  const height = el("input", { type: "number", min: "80", max: "230", step: "1", inputmode: "numeric", placeholder: "p. ej. 142" });
  const hand = el("select", {}, el("option", { value: "auto" }, "Detectar"),
    el("option", { value: "right" }, "Derecha"), el("option", { value: "left" }, "Izquierda"));
  sel.addEventListener("change", () => {
    const p = byName[sel.value];
    height.value = p && (p.height_cm || p.last_height_cm) ? Math.round(p.height_cm || p.last_height_cm) : "";
    hand.value = (p && p.hand) || "auto";
  });

  const newName = el("input", { type: "text", maxlength: "60", placeholder: "Nombre (p. ej. Ana)" });
  const newHeight = el("input", { type: "number", min: "80", max: "230", step: "1", placeholder: "cm (opcional)" });
  const newHand = el("select", {}, el("option", { value: "" }, "Mano: detectar"),
    el("option", { value: "right" }, "Diestro"), el("option", { value: "left" }, "Zurdo"));
  const newMsg = el("div");
  const addBtn = el("button", { type: "button" }, "Crear jugador");
  addBtn.addEventListener("click", async () => {
    newMsg.replaceChildren();
    try {
      const p = await api("POST", "/api/players", { name: newName.value, height_cm: newHeight.value || null,
        hand: newHand.value || null });
      byName[p.name] = p;
      sel.append(el("option", { value: p.name }, p.name));
      sel.value = p.name;
      sel.dispatchEvent(new Event("change"));
      newName.value = ""; newHeight.value = "";
      newMsg.replaceChildren(notice("ok", `Jugador «${p.name}» creado.`));
    } catch (e) { newMsg.replaceChildren(notice("error", e.message)); }
  });
  const newPlayer = el("details", { class: "newplayer", open: players.length ? null : "" },
    el("summary", {}, "Nuevo jugador"),
    el("div", { class: "row" }, newName, newHeight, newHand, addBtn), newMsg);

  // --- datos de la sesión ---
  // Cada vídeo lleva su vista. Si la subida falla a medias, los ya subidos no se repiten (v.upload).
  const videos = [];
  const clips = el("input", { type: "checkbox", checked: "" });
  const clipsRow = el("label", { class: "check" }, clips, " Separar cada tiro en un clip con su propio análisis (si hay 2 o más)");
  const files = el("input", { type: "file", accept: "video/*,.mov,.mp4,.m4v", multiple: "" });
  const fileList = el("ul", { class: "videos" });
  const syncHelp = el("p", { class: "muted small" },
    "Tendrás un clip por tiro con todas las cámaras a la vez. Con varios vídeos se entiende que las cámaras grabaron a la vez los mismos tiros. Se sincronizan por el sonido: " +
    "da una palmada fuerte o toca el silbato una vez, cuando ya estén grabando todas. Empieza a grabar en todas con menos de " +
    "30 segundos de diferencia. Si los grabaste en momentos distintos, crea una sesión para cada uno.");
  let busy = false;
  const drawVideos = () => {
    fileList.replaceChildren(...videos.map((v) => {
      const sel = el("select", { "aria-label": `Vista de ${v.file.name}`, disabled: busy ? "" : null },
        el("option", { value: "" }, "¿Desde dónde?"),
        Object.entries(VIEW_NAMES).filter(([k]) => k !== "diagonal").map(([k, n]) => el("option", { value: k }, n[0].toUpperCase() + n.slice(1))));
      sel.value = v.view;
      sel.addEventListener("change", () => { v.view = sel.value; });
      const rm = el("button", { type: "button", disabled: busy ? "" : null, "aria-label": `Quitar ${v.file.name}` }, "Quitar");
      rm.addEventListener("click", () => { videos.splice(videos.indexOf(v), 1); drawVideos(); });
      return el("li", {},
        el("div", { class: "vname small" }, v.file.name, el("span", { class: "muted" }, ` · ${(v.file.size / 1048576).toFixed(0)} MB`)),
        sel, v.upload ? el("span", { class: "st st-ok" }, "✓ subido") : v.bar || rm);
    }));
    syncHelp.hidden = videos.length < 2;
    clipsRow.hidden = videos.length > 1;
    files.disabled = busy;
  };
  files.addEventListener("change", () => {
    // Se acumulan: en el móvil es normal elegirlos de uno en uno
    for (const f of files.files) {
      if (!videos.some((v) => v.file.name === f.name && v.file.size === f.size)) videos.push({ file: f, view: "" });
    }
    files.value = "";
    drawVideos();
  });
  drawVideos();
  const placement = el("div", { class: "placement small" });
  const drawPlacement = () => {
    const n = { right: "derecha", left: "izquierda" }[hand.value];
    placement.replaceChildren(el("strong", {}, "Dónde poner las cámaras"),
      el("ul", {},
        el("li", {}, el("strong", {}, "Lateral: "), n ? `a la ${n} del jugador, el lado del brazo que tira`
          : "en el lado del brazo que tira (a la derecha del jugador si es diestro)",
        ", perpendicular al tiro y a la altura del pecho. Desde el otro lado, el cuerpo tapa el brazo y no se puede medir."),
        el("li", {}, el("strong", {}, "Segunda cámara: "), `de frente${n ? `, algo hacia la ${n} del jugador` : ""}, o desde atrás con el aro en el plano para ver si entra.`),
        el("li", {}, "Fijas, a 60 fps o más y con el jugador entero. Empieza a grabar unos segundos antes del primer tiro.")),
      n ? "" : el("p", {}, "Si sabes con qué mano tira, elígela arriba: la detección automática puede equivocarse si solo se ve un brazo."));
  };
  hand.addEventListener("change", drawPlacement);
  sel.addEventListener("change", drawPlacement);
  drawPlacement();

  const go = el("button", { type: "submit", class: "primary" }, "Subir y analizar");
  const form = el("form", { class: "studio", novalidate: "" },
    el("fieldset", {}, el("legend", {}, "1. Jugador"),
      field("Jugador", sel), newPlayer,
      el("div", { class: "row" }, field("Estatura hoy (cm)", height, "Mejora la altura de salida. Los niños crecen: actualízala."),
        field("Mano de tiro", hand))),
    el("fieldset", {}, el("legend", {}, "2. Vídeos de la sesión"),
      field("Añadir vídeos", files, `Hasta ${ME.max_cameras}, uno por cámara. Máximo ${ME.max_upload_mb} MB por vídeo.`),
      fileList, syncHelp, clipsRow, placement),
    el("div", { class: "row" }, go), msg);

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    msg.replaceChildren();
    if (!sel.value) { msg.replaceChildren(notice("error", "Elige o crea un jugador.")); return; }
    const fail = (t) => msg.replaceChildren(notice("error", t));
    if (!videos.length) { fail("Elige al menos un vídeo."); return; }
    if (videos.length > ME.max_cameras) { fail(`Como máximo ${ME.max_cameras} vídeos por sesión.`); return; }
    const big = videos.find((v) => v.file.size > ME.max_upload_mb * 1048576);
    if (big) { fail(`«${big.file.name}» supera ${ME.max_upload_mb} MB.`); return; }
    if (videos.some((v) => !v.view)) { fail("Indica si cada vídeo es lateral, frontal o trasero."); return; }
    go.disabled = true;
    busy = true;
    try {
      for (const v of videos) {
        if (v.upload) continue;
        v.bar = el("progress", { max: "100", value: "0", "aria-label": `Subiendo ${v.file.name}` });
        drawVideos();
        v.upload = (await uploadFile("/api/uploads?" + new URLSearchParams({ filename: v.file.name }), v.file,
          (p) => { v.bar.value = p; })).upload;
        drawVideos();
      }
      await api("POST", "/api/sessions", { player: sel.value, height_cm: height.value || null, hand: hand.value,
        clips: clips.checked, videos: videos.map((v) => ({ upload: v.upload, view: v.view })) });
      location.hash = "#/jobs";
    } catch (e) {
      if (e.status === 410) videos.forEach((v) => { v.upload = null; });  // caducó en el servidor: se sube otra vez
      videos.forEach((v) => { v.bar = null; });
      busy = false;
      go.disabled = false;
      drawVideos();
      fail(e.message);
    }
  });
  app.replaceChildren(el("h1", {}, "Nueva sesión"),
    el("p", { class: "muted" }, "Sube el vídeo de la sesión, o varios si grabaste con varias cámaras a la vez. Cuando terminen de subir puedes cerrar la página: el análisis sigue y lo verás en «Análisis»."),
    form);
}

function uploadFile(url, file, onProgress) {
  // XMLHttpRequest para tener progreso de subida (fetch no lo da)
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", url);
    x.setRequestHeader("X-ShotLab", "1");
    x.setRequestHeader("Content-Type", "application/octet-stream");
    x.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(Math.round((e.loaded / e.total) * 100)); };
    x.onload = () => {
      let d = null;
      try { d = JSON.parse(x.responseText); } catch (e) { /* nada */ }
      if (x.status >= 200 && x.status < 300) resolve(d);
      else reject(new Error((d && d.detail) || `Error ${x.status} subiendo ${file.name}`));
    };
    x.onerror = () => reject(new Error(`Se cortó la subida de ${file.name}`));
    x.send(file);
  });
}

// ---------- Trabajos ----------

const JOB_STATUS = { queued: "En cola", running: "Analizando…", done: "Terminado", error: "Error" };
let jobsTimer = null;

async function renderJobs() {
  document.title = "Análisis · ShotLab";
  await loadMe();
  if (!ME.write) { app.replaceChildren(notice("error", "Este visor es de solo lectura.")); return; }
  const box = el("div", {}, el("p", { class: "muted" }, "Cargando…"));
  const open = new Set();
  app.replaceChildren(el("h1", {}, "Análisis"),
    el("p", { class: "muted" }, "Los vídeos se analizan de uno en uno; un vídeo de un minuto tarda varios minutos. Esta página se actualiza sola."),
    box);
  const refresh = async () => {
    if (!location.hash.startsWith("#/jobs")) { clearInterval(jobsTimer); jobsTimer = null; return; }
    let jobs;
    try { jobs = await getJSON("/api/jobs"); } catch (e) { box.replaceChildren(notice("error", e.message)); return; }
    if (!jobs.length) {
      box.replaceChildren(el("p", {}, "Todavía no hay análisis. ", el("a", { href: "#/new" }, "Sube un vídeo")));
      return;
    }
    const details = await Promise.all(jobs.map((j) =>
      open.has(j.id) || j.status === "running" ? getJSON("/api/jobs/" + j.id).catch(() => j) : j));
    box.replaceChildren(el("ul", { class: "jobs" }, details.map((j) => {
      const what = j.kind === "reanalyze" ? `Reprocesar ${j.session_dir || ""}` : (j.video_name || "vídeo");
      const d = el("details", { open: open.has(j.id) || j.status === "running" ? "" : null },
        el("summary", {}, "Registro"), el("pre", { class: "log" }, j.log || "(sin registro todavía)"));
      d.addEventListener("toggle", () => { if (d.open) open.add(j.id); else open.delete(j.id); });
      return el("li", { class: "job job-" + j.status },
        el("div", { class: "job-head" },
          el("span", { class: "badge job-st" }, JOB_STATUS[j.status] || j.status),
          el("strong", {}, j.player || ""), " · ", what,
          ME.role === "admin" ? el("span", { class: "muted small" }, ` · ${j.owner}`) : null),
        el("div", { class: "muted small" }, [
          "Enviado " + fmtDate(j.created_at),
          j.finished_at ? "terminado " + fmtDate(j.finished_at) : null,
          j.params && j.params.videos && j.params.videos.length > 1
            ? `${j.params.videos.length} cámaras: ${j.params.videos.map((v) => v.camera).join(", ")}`
            : j.params && j.params.view ? VIEW_NAMES[j.params.view] : null,
          j.params && j.params.height_cm ? `${fmt(j.params.height_cm, 0)} cm` : null,
        ].filter(Boolean).join(" · ")),
        j.error ? el("p", { class: "warn small" }, j.error) : null,
        j.status === "done" && j.session_available ? el("p", {},
          el("a", { href: "#/s/" + encodeURIComponent(j.session_dir) }, "Ver la sesión →")) : null,
        d);
    })));
  };
  await refresh();
  clearInterval(jobsTimer);
  jobsTimer = setInterval(refresh, 4000);
}

// ---------- Usuarios (admin) ----------

async function renderUsers() {
  document.title = "Usuarios · ShotLab";
  await loadMe();
  if (ME.role !== "admin" || !ME.write) { app.replaceChildren(notice("error", "Solo para administradores.")); return; }
  const msg = el("div");
  let users, players;
  try {
    [users, players] = await Promise.all([getJSON("/api/users"), getJSON("/api/players")]);
  } catch (e) { app.replaceChildren(notice("error", e.message)); return; }
  players = players.players || [];
  const rows = users.map((u) => {
    const self = u.username.toLowerCase() === ME.username.toLowerCase();
    const role = el("select", { disabled: self ? "" : null },
      el("option", { value: "user" }, "Usuario"), el("option", { value: "admin" }, "Administrador"));
    role.value = u.role;
    const active = el("input", { type: "checkbox", checked: u.active ? "" : null, disabled: self ? "" : null });
    const save = async (body) => {
      msg.replaceChildren();
      try { await api("PATCH", "/api/users/" + encodeURIComponent(u.username), body); msg.replaceChildren(notice("ok", "Guardado.")); }
      catch (e) { msg.replaceChildren(notice("error", e.message)); }
    };
    role.addEventListener("change", () => save({ role: role.value }));
    active.addEventListener("change", () => save({ active: active.checked }));
    const reset = el("button", { type: "button", class: "linklike" }, "Nueva contraseña");
    reset.addEventListener("click", async () => {
      const pw = window.prompt(`Nueva contraseña para ${u.username} (mínimo 10 caracteres). Se cerrarán sus sesiones abiertas.`);
      if (pw) await save({ password: pw });
    });
    return el("tr", {}, el("td", {}, u.username),
      el("td", {}, role), el("td", {}, active), el("td", {}, String(u.players)),
      el("td", { class: "muted small" }, u.last_seen ? fmtDate(u.last_seen) : "—"), el("td", {}, reset));
  });
  const owners = users.map((u) => u.username);
  const prow = players.map((p) => {
    const s = el("select", {}, el("option", { value: "" }, "— sin dueño (solo admin) —"),
      owners.map((o) => el("option", { value: o }, o)));
    s.value = p.owner || "";
    s.addEventListener("change", async () => {
      msg.replaceChildren();
      try { await api("PATCH", "/api/players/by-name/" + encodeURIComponent(p.name), { owner: s.value || null }); msg.replaceChildren(notice("ok", `«${p.name}» asignado.`)); }
      catch (e) { msg.replaceChildren(notice("error", e.message)); }
    });
    return el("tr", {}, el("td", {}, p.name), el("td", {}, String(p.sessions)), el("td", {}, s));
  });
  const nu = el("input", { type: "text", maxlength: "40", autocapitalize: "none", placeholder: "usuario" });
  const np = el("input", { type: "password", autocomplete: "new-password", placeholder: "contraseña (10+)" });
  const nr = el("select", {}, el("option", { value: "user" }, "Usuario"), el("option", { value: "admin" }, "Administrador"));
  const add = el("button", { type: "button", class: "primary" }, "Crear cuenta");
  add.addEventListener("click", async () => {
    msg.replaceChildren();
    try {
      await api("POST", "/api/users", { username: nu.value, password: np.value, role: nr.value });
      renderUsers();
    } catch (e) { msg.replaceChildren(notice("error", e.message)); }
  });
  app.replaceChildren(el("h1", {}, "Usuarios"),
    el("p", { class: "muted" }, "Cada usuario ve y gestiona solo sus jugadores y sus sesiones; los administradores, todo."),
    el("div", { class: "row newuser" }, nu, np, nr, add),
    msg,
    el("div", { class: "table-wrap" }, el("table", {},
      el("thead", {}, el("tr", {}, ["Usuario", "Papel", "Activo", "Jugadores", "Última entrada", ""].map((h) => el("th", {}, h)))),
      el("tbody", {}, rows))),
    el("h2", {}, "Dueño de cada jugador"),
    el("p", { class: "muted small" }, "Los jugadores creados con el CLI no tienen dueño hasta que se lo asignes."),
    el("div", { class: "table-wrap" }, el("table", {},
      el("thead", {}, el("tr", {}, ["Jugador", "Sesiones", "Dueño"].map((h) => el("th", {}, h)))),
      el("tbody", {}, prow))));
}

// ---------- Acciones en una sesión ----------

function sessionActions(d, id) {
  if (!d.can_edit) return null;
  const s = d.session || {};
  const msg = el("span", { class: "small" });
  const isClip = !!s.parent;
  const isMulti = s.type === "multi";
  const inGroup = !isMulti && !!(s.sync && s.sync.group);
  if (inGroup) return null;  // se gestiona desde la sesión completa
  const busy = d.busy;
  const rep = el("button", { type: "button", disabled: busy || isClip ? "" : null,
    title: isClip ? "Se reprocesa desde el vídeo completo" : "Repite el análisis con los ajustes actuales (sin recalcular la pose)" },
  "Reprocesar");
  rep.addEventListener("click", async () => {
    rep.disabled = true;
    try { await api("POST", `/api/sessions/${encodeURIComponent(id)}/reprocess`); location.hash = "#/jobs"; }
    catch (e) { msg.replaceChildren(notice("error", e.message)); rep.disabled = false; }
  });
  const del = el("button", { type: "button", class: "danger", disabled: busy || isClip ? "" : null,
    title: isClip ? "Borra el vídeo completo para borrar sus clips" : null }, "Borrar sesión");
  del.addEventListener("click", async () => {
    const n = (s.clips || []).length;
    const txt = `¿Borrar esta sesión${isMulti ? ` y sus ${(s.sessions || []).length} cámaras` : n ? ` y sus ${n} clips` : ""}, con sus vídeos y resultados? No se puede deshacer.`;
    if (!window.confirm(txt)) return;
    del.disabled = true;
    try { await api("DELETE", `/api/sessions/${encodeURIComponent(id)}`); location.hash = "#/"; }
    catch (e) { msg.replaceChildren(notice("error", e.message)); del.disabled = false; }
  });
  return el("div", {}, el("div", { class: "actions" }, rep, del,
    busy ? el("span", { class: "muted small" }, "Hay un análisis en curso de esta sesión.") : null, msg),
  isClip || busy ? null : correctPanel(d, id));
}

// Mano, aro y resultado indicados a mano. El aro se marca sobre el propio vídeo, en píxeles del vídeo
// normalizado; cada tiro usa la marca más cercana en el tiempo, por si la cámara se movió entre tiros.
function correctPanel(d, id) {
  const body = el("div", { class: "studio" });
  const box = el("details", { class: "correct" }, el("summary", {}, "Corregir mano, aro y resultado"), body);
  box.addEventListener("toggle", async () => {
    if (!box.open || body.childNodes.length) return;
    body.replaceChildren(el("p", { class: "muted" }, "Cargando…"));
    try { await fillCorrectPanel(d, id, body); } catch (e) { body.replaceChildren(notice("error", e.message)); }
  });
  return box;
}

async function fillCorrectPanel(d, id, body) {
  const s = d.session || {};
  const ids = s.type === "multi" ? s.sessions || [] : [id];
  const cams = await Promise.all(ids.map(async (cid) => {
    const c = cid === id ? d : await getJSON("/api/sessions/" + encodeURIComponent(cid));
    const flat = (c.session || {}).hoop_marks || [];
    const marks = [];
    for (let i = 0; i + 3 < flat.length; i += 4) marks.push(flat.slice(i, i + 4));
    return { id: cid, name: (c.session || {}).camera || cid, view: (c.session || {}).view, shots: c.shots || [], marks, touched: false };
  }));
  const ref = cams[0];
  const msg = el("div");

  const auto = d.hand && d.hand.source === "auto";
  const side = d.hand ? d.hand.side : "";
  const hand = el("select", {},
    auto || !side ? el("option", { value: "" }, `Sin confirmar${side ? ` (detectada: ${side === "left" ? "izquierda" : "derecha"})` : ""}`) : null,
    el("option", { value: "right" }, "Derecha"), el("option", { value: "left" }, "Izquierda"));
  hand.value = auto ? "" : side;

  // --- resultado ---
  const saved = (ref.id === id ? s : (await getJSON("/api/sessions/" + encodeURIComponent(ref.id))).session || {}).made_marks || [];
  const made = ref.shots.map((sh) => {
    const sel = el("select", {}, el("option", { value: "" }, "Automático"), el("option", { value: "1" }, "Dentro"),
      el("option", { value: "0" }, "Fuera"));
    for (let i = 0; i + 1 < saved.length; i += 2) if (Math.abs(saved[i] - sh.release_t) <= 1.5) sel.value = String(saved[i + 1]);
    return { t: sh.release_t, first: sel.value, sel };
  });

  // --- aro --- La que mejor ve el aro (frontal o trasera) sale primero
  const byView = [...cams].sort((a, b) => (a.view === "side") - (b.view === "side"));
  let cam = byView[0], t = 0;
  const SVG = "http://www.w3.org/2000/svg";
  const video = el("video", { muted: "", playsinline: "", preload: "auto" });
  const svg = document.createElementNS(SVG, "svg");
  const ring = document.createElementNS(SVG, "circle");
  ring.setAttribute("class", "hoop-ring");
  svg.append(ring);
  const stage = el("div", { class: "hoop-stage", tabindex: "0", role: "application",
    "aria-label": "Fotograma del tiro: toca el centro del aro. Con el teclado, mueve el círculo con las flechas" }, video, svg);
  const size = el("input", { type: "range", "aria-label": "Tamaño del aro" });
  const state = el("p", { class: "muted small", role: "status" });
  const camSel = el("select", { "aria-label": "Cámara" }, byView.map((c) => el("option", { value: c.id }, c.name)));
  const shotRow = el("div", { class: "controls" });
  const clear = el("button", { type: "button" }, "Quitar marcas de esta cámara");
  const nearest = () => cam.marks.reduce((b, m) => (!b || Math.abs(m[0] - t) < Math.abs(b[0] - t) ? m : b), null);
  const own = () => cam.marks.find((m) => m[0] === t);
  const draw = () => {
    const w = video.videoWidth, h = video.videoHeight;
    if (!w) return;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    size.min = Math.round(w * 0.02); size.max = Math.round(w * 0.35);
    const m = nearest();
    ring.style.display = m ? "" : "none";
    size.disabled = !m;
    clear.disabled = !m;
    if (m) {
      ring.setAttribute("cx", m[1]); ring.setAttribute("cy", m[2]); ring.setAttribute("r", m[3] / 2);
      size.value = m[3];
    }
    state.textContent = !m ? "Toca el centro del aro." : own() ? "Aro marcado en este tiro."
      : "Marca heredada de otro tiro. Si el círculo no cae sobre el aro, tócalo aquí.";
  };
  const put = (x, y, dia) => {
    const m = own();
    if (m) { m[1] = x; m[2] = y; m[3] = dia; } else cam.marks.push([t, x, y, dia]);
    cam.touched = true;
    draw();
  };
  stage.addEventListener("click", (ev) => {
    const r = stage.getBoundingClientRect(), m = nearest();
    if (!video.videoWidth) return;
    put(Math.round((ev.clientX - r.left) / r.width * video.videoWidth), Math.round((ev.clientY - r.top) / r.height * video.videoHeight),
      m ? m[3] : Math.round(video.videoWidth * 0.1));
  });
  stage.addEventListener("keydown", (ev) => {
    const k = { ArrowLeft: [-2, 0], ArrowRight: [2, 0], ArrowUp: [0, -2], ArrowDown: [0, 2] }[ev.key];
    if (!k || !video.videoWidth) return;
    ev.preventDefault();
    const m = nearest() || [t, video.videoWidth / 2, video.videoHeight / 2, Math.round(video.videoWidth * 0.1)];
    put(Math.max(0, m[1] + k[0]), Math.max(0, m[2] + k[1]), m[3]);
  });
  size.addEventListener("input", () => { const m = nearest(); if (m) put(m[1], m[2], Number(size.value)); });
  clear.addEventListener("click", () => { cam.marks = []; cam.touched = true; draw(); });
  video.addEventListener("loadeddata", () => { video.currentTime = t + 0.4; draw(); });
  video.addEventListener("error", () => { state.textContent = "No se pudo cargar el vídeo de esta cámara."; });
  const pickShot = (i) => {
    t = cam.shots[i].release_t;
    [...shotRow.children].forEach((b, k) => b.setAttribute("aria-pressed", k === i ? "true" : "false"));
    if (video.readyState >= 1) video.currentTime = t + 0.4;
    draw();
  };
  const pickCam = () => {
    cam = cams.find((c) => c.id === camSel.value);
    video.src = `/media/${encodeURIComponent(cam.id)}/normalized.mp4`;
    shotRow.replaceChildren(...cam.shots.map((sh, i) => el("button", { type: "button", onclick: () => pickShot(i) }, `Tiro ${sh.index}`)));
    stage.hidden = size.hidden = clear.hidden = !cam.shots.length;
    if (cam.shots.length) pickShot(0); else state.textContent = "Esta cámara no tiene tiros detectados.";
  };
  camSel.addEventListener("change", pickCam);

  const save = el("button", { type: "button", class: "primary" }, "Guardar y reprocesar");
  save.addEventListener("click", async () => {
    msg.replaceChildren();
    const req = {};
    if (hand.value && (auto || hand.value !== side)) req.hand = hand.value;
    const touched = cams.filter((c) => c.touched);
    if (touched.length) req.hoops = Object.fromEntries(touched.map((c) => [c.id, c.marks]));
    if (made.some((m) => m.sel.value !== m.first)) {
      req.made = made.filter((m) => m.sel.value !== "").map((m) => [m.t, Number(m.sel.value)]);
    }
    if (!Object.keys(req).length) { msg.replaceChildren(notice("error", "No has cambiado nada.")); return; }
    save.disabled = true;
    try { await api("POST", `/api/sessions/${encodeURIComponent(id)}/corrections`, req); location.hash = "#/jobs"; }
    catch (e) { msg.replaceChildren(notice("error", e.message)); save.disabled = false; }
  });

  body.replaceChildren(
    el("fieldset", {}, el("legend", {}, "Mano de tiro"), field("Tira con la", hand)),
    made.length ? el("fieldset", {}, el("legend", {}, "¿Entró el tiro?"),
      el("p", { class: "muted small" }, "Si lo sabes, indícalo: manda sobre lo que detecte ShotLab."),
      el("div", { class: "row" }, made.map((m, i) => field(`Tiro ${ref.shots[i].index}`, m.sel)))) : "",
    el("fieldset", {}, el("legend", {}, "Aro"),
      el("p", { class: "muted small" }, "Toca el centro del aro y ajusta el tamaño a su anchura. Vale para todos los tiros; " +
        "si la cámara se movió, revisa los demás. ShotLab solo sabrá si entró cuando se vea el balón llegar al aro."),
      cams.length > 1 ? field("Cámara", camSel, "Mejor la frontal o la trasera: de lado, un tiro que pasa por delante del aro parece dentro.") : null,
      shotRow, stage, field("Tamaño", size), state, clear),
    el("div", { class: "row" }, save), msg);
  pickCam();
}
