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
  if (!r.ok) throw new Error((data && data.detail) || `${r.status} ${r.statusText}`);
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
  const view = el("select", {}, el("option", { value: "side" }, "Lateral (recomendada)"),
    el("option", { value: "front" }, "Frontal"));
  const camera = el("input", { type: "text", value: "cam1", maxlength: "20", pattern: "[A-Za-z0-9_-]+" });
  const clips = el("input", { type: "checkbox", checked: "" });
  const files = el("input", { type: "file", accept: "video/*,.mov,.mp4,.m4v", multiple: "" });
  const fileList = el("ul", { class: "uploads" });
  files.addEventListener("change", () => {
    fileList.replaceChildren(...[...files.files].map((f) => el("li", {}, `${f.name} · ${(f.size / 1048576).toFixed(0)} MB`)));
  });

  const go = el("button", { type: "submit", class: "primary" }, "Subir y analizar");
  const form = el("form", { class: "studio", novalidate: "" },
    el("fieldset", {}, el("legend", {}, "1. Jugador"),
      field("Jugador", sel), newPlayer,
      el("div", { class: "row" }, field("Estatura hoy (cm)", height, "Mejora la altura de salida. Los niños crecen: actualízala."),
        field("Mano de tiro", hand))),
    el("fieldset", {}, el("legend", {}, "2. Grabación"),
      el("div", { class: "row" }, field("Vista de la cámara", view), field("Cámara", camera)),
      el("label", { class: "check" }, clips, " Separar cada tiro en un clip con su propio análisis (si hay 2 o más)"),
      el("p", { class: "muted small" }, "Consejo: de lado, con trípode, a 60 fps o más y con el jugador entero en el plano.")),
    el("fieldset", {}, el("legend", {}, "3. Vídeos"),
      field("Vídeos", files, `Uno o varios; cada vídeo es una sesión. Máximo ${ME.max_upload_mb} MB por vídeo.`),
      fileList),
    el("div", { class: "row" }, go), msg);

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    msg.replaceChildren();
    if (!sel.value) { msg.replaceChildren(notice("error", "Elige o crea un jugador.")); return; }
    if (!files.files.length) { msg.replaceChildren(notice("error", "Elige al menos un vídeo.")); return; }
    const big = [...files.files].find((f) => f.size > ME.max_upload_mb * 1048576);
    if (big) { msg.replaceChildren(notice("error", `«${big.name}» supera ${ME.max_upload_mb} MB.`)); return; }
    go.disabled = true;
    const jobs = [];
    try {
      for (const f of files.files) {
        const q = new URLSearchParams({ player: sel.value, filename: f.name, view: view.value, hand: hand.value,
          height_cm: height.value || "", camera: camera.value || "cam1", clips: clips.checked ? "1" : "0" });
        const bar = el("progress", { max: "100", value: "0" });
        const line = el("div", { class: "small" }, f.name + " ", bar);
        msg.append(line);
        const r = await uploadFile("/api/uploads?" + q, f, (p) => { bar.value = p; });
        jobs.push(r.job);
        line.append(" ✓");
      }
      location.hash = "#/jobs";
    } catch (e) {
      msg.append(notice("error", e.message));
      go.disabled = false;
    }
  });
  app.replaceChildren(el("h1", {}, "Nueva sesión"),
    el("p", { class: "muted" }, "Sube los vídeos y se analizan en el servidor de uno en uno. Puedes cerrar la página: el análisis sigue y lo verás en «Análisis»."),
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
          j.params && j.params.view ? (j.params.view === "front" ? "frontal" : "lateral") : null,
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
  if (isMulti) return null;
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
    const txt = `¿Borrar esta sesión${n ? ` y sus ${n} clips` : ""}, con sus vídeos y resultados? No se puede deshacer.`;
    if (!window.confirm(txt)) return;
    del.disabled = true;
    try { await api("DELETE", `/api/sessions/${encodeURIComponent(id)}`); location.hash = "#/"; }
    catch (e) { msg.replaceChildren(notice("error", e.message)); del.disabled = false; }
  });
  return el("div", { class: "actions" }, rep, del,
    busy ? el("span", { class: "muted small" }, "Hay un análisis en curso de esta sesión.") : null, msg);
}
