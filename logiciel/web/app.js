/* Écrans du logiciel. Tous les calculs viennent du moteur, par api(). */
"use strict";
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const main = $("#main"), token = location.hash.slice(1);
history.replaceState(null, "", location.pathname);
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";");
const f = (v, d = 4) => {
  if (v == null) return "";
  if (typeof v === "string") return v;
  let t = Math.abs(v) >= 1e6 || (v && Math.abs(v) < 1e-4) ? v.toExponential(2) : String(+v.toPrecision(d));
  if (Math.abs(v) >= 1000 && Math.abs(v) < 1e6) t = String(Math.round(v * 10) / 10);
  return t.replace("-", "−").replace(".", ",");
};
/* Une mesure, avec les décimales qui ont un sens pour elle. */
const fd = (v, d) => { if (v == null || d == null || d > 6 || Math.abs(v) >= 1e6) return f(v); const t = v.toFixed(d); return (+t === 0 ? t.replace("-", "") : t).replace("-", "−").replace(".", ","); };
const exact = v => v == null ? "" : typeof v === "string" ? v : String(+v.toPrecision(10)).replace(".", ",");
const num = t => { t = String(t ?? "").replace(/[\s\u00a0\u202f]/g, "").replace(",", ".").replace("−", "-"); return t === "" || !isFinite(t) ? null : +t; };
const pv = p => p == null ? "" : p < .001 ? "< 0,001" : p.toFixed(3).replace(".", ",");
const pct = v => v == null ? "non calculable" : v <= 0 ? "aucune" : v > .999 && v < 1 ? "plus de 99,9 %" : f(100 * v, 3) + " %";
const gapUnit = u => unit(u === "%" ? "points" : u);
const unit = u => u ? " " + esc(u) : "";
const share = v => v == null ? "" : v > 0 && v < .0005 ? "< 0,1 %" : (100 * v).toFixed(1).replace(".", ",") + " %";
/* Une simulation n'a ni pièce ni essai répété : ses écrans parlent de calculs. L'apostrophe peut être déjà échappée par esc(). */
const SIM = [[/\bl(?:'|’|&#39;)essai\b/gi, "le calcul"], [/\bd(?:'|’|&#39;)essai\b/gi, "de calcul"], [/\bd(?:'|’|&#39;)essais\b/gi, "de calculs"], [/\bcet essai\b/gi, "ce calcul"], [/\bun essai\b/gi, "un calcul"], [/\bnouvel essai\b/gi, "nouveau calcul"], [/\bessai/gi, "calcul"]];
const simulated = () => !!state?.study?.needs.simulation && !FREE.has(view);
const words = t => simulated() ? SIM.reduce((s, [a, b]) => s.replace(a, m => m[0] === m[0].toUpperCase() ? b[0].toUpperCase() + b.slice(1) : b), t) : t;
const nice = html => html.replace(/>[^<]+/g, t => words(t).replace(/« /g, "«\u00a0").replace(/ ([»:;?!%])/g, "\u00a0$1"));

/* Écrans qui ne parlent pas de l'étude ouverte. */
const FREE = new Set(["accueil", "formation"]);
let state = { study: null }, view = "accueil", step = 0, tab = "resultat", resp = 0, cur = 0, home = null, advice = null, chosen = 0;
let learning = false, report = null, best = null, settings = null, axes = null, chart = "zone", checks = null, warned = null, busy = 0;
const VIEWS = [["decrire", "Décrire"], ["plan", "Plan"], ["essais", "Essais"], ["resultats", "Résultats"], ["confirmer", "Confirmer"], ["rapport", "Rapport"]];
const STEPS = [["anova", "ANOVA"], ["qualite", "Qualité"], ["effets", "Effets"], ["interactions", "Interactions"], ["surfaces", "Surfaces"], ["reglage", "Réglage conseillé"], ["prediction", "Prédiction"]];

async function api(name, data = {}) {
  let answer;
  try {
    answer = await (await fetch("api/" + name, { method: "POST", headers: { "X-Jeton": token }, body: JSON.stringify(data) })).json();
  } catch { answer = { error: "Le logiciel ne répond plus. Fermez-le puis rouvrez-le : vos mesures sont enregistrées." }; }
  if (answer.error) { const e = new Error(answer.error); e.shown = true; throw e; }
  return answer;
}
let toastTimer;
function toast(text) { const t = $("#toast"); t.textContent = text; t.classList.add("on"); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("on"), 5000); }
function ask(text, yes) {
  const d = $("#ask");
  d.innerHTML = nice(`<form method="dialog"><h2>Confirmer</h2><p>${esc(text)}</p><div class="row"><button value="oui" class="go">${esc(yes)}</button><button value="">Ne rien changer</button></div></form>`);
  d.returnValue = "";
  d.showModal();
  return new Promise(done => d.addEventListener("close", () => done(d.returnValue === "oui"), { once: true }));
}
/* Envoie une action ; demande l'accord quand elle efface des mesures. */
async function change(name, data, yes = "Continuer") {
  let answer = await api(name, data);
  if (answer.confirm) {
    if (!await ask(answer.confirm, yes)) return false;
    answer = await api(name, { ...data, confirmed: true });
  }
  if (answer.warning) return answer;
  adopt(answer);
  return true;
}
function adopt(next) { state = next; report = best = settings = checks = null; }
const guard = action => async (...args) => { try { await action(...args); } catch (e) { if (!e.shown) console.error(e); toast(e.shown ? e.message : "Cette action n'a pas abouti. Réessayez."); } };

const ICONS = { formation: "M12 6C9 4 6 4 3 5v14c3-1 6-1 9 1c3-2 6-2 9-1V5c-3-1-6-1-9 1zM12 6v14", accueil: "M3 11L12 4l9 7M6 9.5V20h12V9.5", decrire: "M4 20l1-4L16.5 4.5l3 3L8 19zM14 7l3 3", plan: "M5 5h14v14H5zM5 12h14M12 5v14", essais: "M9 3h6M10 3v6L5 19a1.5 1.5 0 0 0 1.4 2h11.2a1.5 1.5 0 0 0 1.4-2L14 9V3M7.5 15h9", resultats: "M4 20h16M7 20v-7M12 20V5M17 20v-11", confirmer: "M12 3l8 3v6c0 5-3.5 8-8 9c-4.5-1-8-4-8-9V6zM8.5 12l2.5 2.5l4.5-5", rapport: "M6 3h8l4 4v14H6zM14 3v4h4M9 12h6M9 16h6" };
const icon = id => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"><path d="${ICONS[id]}"/></svg>`;
/* Cadre ------------------------------------------------------------------ */
function frame() {
  const S = state.study, ok = { decrire: S && !state.missing.length, plan: S?.runs.length, essais: state.complete, resultats: false, confirmer: S && Object.values(S.confirmation || {}).flat().some(v => v != null), rapport: false };
  $("#nav").innerHTML = `<div class="brand"><img src="logo.svg" alt=""><span>Plan<br>d'Expérience</span></div>
<button data-go="accueil" ${view === "accueil" ? 'aria-current="page"' : ""} title="Accueil"><i aria-hidden="true">${icon("accueil")}</i><span>Accueil</span></button>
<button data-go="formation" ${view === "formation" ? 'aria-current="page"' : ""} title="Formation"><i aria-hidden="true">${icon("formation")}</i><span>Formation</span></button>` +
    VIEWS.map(([id, name]) => `<button data-go="${id}" title="${words(name)}" ${S ? "" : "disabled"} class="${ok[id] ? "done" : ""}" ${view === id ? 'aria-current="page"' : ""}><i aria-hidden="true">${icon(id)}${ok[id] ? "<u>✓</u>" : ""}</i><span>${words(name)}</span></button>`).join("") +
    `<footer>Version ${esc(state.version || home?.version)}<br>Vos données restent sur ce PC.</footer>`;
  const bar = $("#bar");
  bar.hidden = FREE.has(view);
  bar.innerHTML = S ? `<b>${esc(S.name || "Nouvelle étude")}</b><span class="s">Enregistré</span><button id="undo" ${state.undo ? "" : "disabled"}>Annuler</button>` : "";
}
const HTML = {}, AFTER = {};
async function render(top) {
  const mine = ++busy, scroll = main.scrollTop;
  frame();
  $$(".plot").forEach(e => Plotly.purge(e));
  let html;
  try {
    const waiting = setTimeout(() => { if (mine === busy) main.innerHTML = '<div class="pg"><div class="row"><span class="wait"></span>Calcul en cours…</div></div>'; }, 250);
    try { html = await HTML[view](); } finally { clearTimeout(waiting); }
  } catch (e) {
    if (mine !== busy) return; // Un autre écran a été demandé entre-temps.
    if (!e.shown) console.error(e);
    html = `<div class="pg"><div class="empty"><h1>${["resultats", "confirmer", "rapport"].includes(view) ? "Les résultats ne sont pas encore prêts" : "Cet écran n'a pas pu s'afficher"}</h1><p class="lead">${esc(e.shown ? e.message : "Réessayez, ou rouvrez l'étude depuis l'accueil.")}</p>${state.study ? `<button class="go" data-go="${state.study.runs.length ? "essais" : state.missing.length ? "decrire" : "plan"}">${state.study.runs.length ? "Aller aux essais" : state.missing.length ? "Compléter la description" : "Choisir un plan"}</button>` : ""}</div></div>`;
  }
  if (mine !== busy) return;
  main.innerHTML = nice(html);
  main.scrollTop = top ? 0 : scroll;
  if (view === "accueil") frame();
  await AFTER[view]?.();
  main.dataset.ready = mine;
}
async function go(target) { $("#toast").classList.remove("on"); if (!await leave()) return; if (!FREE.has(target) && !state.study) return; view = target; lesson = 0; if (target === "resultats") { step = 0; tab = "resultat"; } if (target === "essais") firstEmpty(); await render(true); main.focus({ preventScroll: true }); }
async function leave() { if (view !== "decrire" || !state.study) return true; return saveDescription(); }

/* Accueil ---------------------------------------------------------------- */
const CUBE = (() => {
  const P = ([x, y, z]) => [190 + (x - y) * 82, 170 + (x + y) * 38 - z * 76], S = [-1, 1], v = [];
  for (const x of S) for (const y of S) for (const z of S) v.push([x, y, z]);
  const edges = v.flatMap((a, i) => v.slice(i + 1).filter(b => a.filter((c, k) => c !== b[k]).length === 1).map(b => [a, b]));
  const mids = edges.map(([a, b]) => a.map((c, k) => (c + b[k]) / 2)), hidden = p => p[0] === -1 && p[1] === -1 && p[2] === -1;
  return `<svg viewBox="0 0 380 330" aria-hidden="true">${edges.map(([a, b]) => { const [p, q] = [P(a), P(b)]; return `<path d="M${p}L${q}" stroke="#5b8ff5" stroke-width="2" ${hidden(a) || hidden(b) ? 'stroke-dasharray="4 6" opacity=".6"' : ""}/>`; }).join("")}${mids.map(m => { const p = P(m); return `<circle cx="${p[0]}" cy="${p[1]}" r="9" fill="#ffffff"/>`; }).join("")}<circle cx="190" cy="170" r="15" fill="#ff7a1a"/></svg>`;
})();
HTML.accueil = async () => {
  home = await api("home");
  const list = home.studies;
  return `<section class="hero"><div><h1>Trouvez le bon réglage en peu d'essais</h1><p>Décrivez ce que vous réglez et ce que vous mesurez. Le logiciel choisit le plan, puis vous guide de l'ANOVA jusqu'à la prédiction.</p>
<div class="row"><button class="go" data-new="blank">Nouvelle étude</button><button data-new="example">Voir une étude terminée</button></div></div>${CUBE}</section>
<div class="pg"><div class="stack"><h2>Partir d'un cas d'usage</h2><p class="lead">Sauf mention contraire, réglages et plages viennent d'études publiées. Aucun professionnel du métier ne les a encore validés : adaptez-les à votre matière et à votre machine.</p>
<div class="cases">${home.cases.map(c => `<button data-new="cas:${c.id}"><span class="s">${esc(c.domain)}</span><b>${esc(c.title)}</b><span class="s">${c.factors} réglages proposés</span>${c.checked ? "" : `<span class="mark o"><i aria-hidden="true">!</i>${c.source ? "Réglages peu vérifiés" : "Exemple à adapter"}</span>`}</button>`).join("")}</div></div>
<div class="stack"><h2>Mes études</h2>${list.length ? `<div class="list">${list.map(s => s.damaged ? `<div class="broken"><b>${esc(s.name)}</b><span class="s">Fichier abîmé : le logiciel ne peut pas l'ouvrir. Il est toujours dans le dossier « Études ».</span></div>` : `<button data-open="${esc(s.file)}"><span><b>${esc(s.name)}</b><span class="s">${esc(s.purpose)}</span></span><span>${s.total ? `${s.done} essai${s.done > 1 ? "s" : ""} sur ${s.total}<span class="prog"><u data-w="${s.done / s.total}"></u></span>` : "Plan à choisir"}</span><span class="s">${esc(s.date)}</span></button>`).join("")}</div>` : `<p class="lead">Aucune étude pour l'instant. « Voir une étude terminée » ouvre de vraies mesures d'injection plastique, publiées par des chercheurs.</p>`}</div>
<p class="s">Vos études sont dans ${esc(home.folder)}. <button class="link" data-show="folder">Ouvrir le dossier</button></p></div>`;
};
AFTER.accueil = () => $$("[data-w]").forEach(e => e.style.width = 100 * e.dataset.w + "%");

/* Formation -------------------------------------------------------------- */
const LESSONS = [["Une poutre", "Quelle dimension la rend plus rigide ?", "Environ 10 minutes, aucune connaissance demandée"], ["Une poutre allégée", "Jusqu'où l'alléger sans qu'elle plie trop ?", "Environ 10 minutes, après le niveau 1"], ["Une équerre", "L'alléger sans la casser ni la faire plier", "Environ 15 minutes, après les niveaux 1 et 2"], ["Le plongeoir", "Ce plongeoir est-il réalisable ?", "Environ 25 minutes, après les niveaux 1 à 3"], ["Le plongeoir de piscine privée", "Quelle planche choisir quand plusieurs conviennent ?", "Environ 25 minutes, après le niveau 4"]];
let lesson = 0;
HTML.formation = () => lesson ? `<div class="lesson"><div class="row"><button data-lesson="0">Toutes les leçons</button>${lesson < LESSONS.length ? `<button data-lesson="${lesson + 1}">Niveau ${lesson + 1}</button>` : ""}</div><iframe src="formation/niveau-${lesson}.html" title="Leçon, niveau ${lesson}"></iframe></div>` : `<div class="pg"><div><h1>Apprendre par l'exemple</h1><p class="lead">Des pièces simples, calculées avec Creo Simulate. Vous cherchez d'abord à la main, puis vous suivez l'étude faite avec le logiciel.</p></div>
<div class="cases">${LESSONS.map(([name, question, time], i) => `<button data-lesson="${i + 1}"><span class="s">Niveau ${i + 1}</span><b>${name}</b><span>${question}</span><span class="s">${time}</span></button>`).join("")}</div>
<p class="s">Les leçons ne touchent pas à vos études.</p></div>`;

/* Décrire ---------------------------------------------------------------- */
let draft = null;
const field = (label, path, value, more = "") => `<label>${label}<input data-f="${path}" value="${esc(exact(value))}" autocomplete="off" ${more}></label>`;
const NUM = 'inputmode="decimal"';
HTML.decrire = async () => {
  const S = draft = draft || structuredClone(state.study);
  return `<div class="pg"><div><h1>Décrire l'étude</h1><p class="lead">Dites ce que vous voulez améliorer, ce que vous mesurez et ce que vous pouvez régler.</p></div>
${S.case ? `<div class="conf o"><i aria-hidden="true">!</i><div><b>Plages à adapter avant de commencer</b><p>${esc(S.case.caution)}</p>${S.case.source ? `<p class="s">Source : ${esc(S.case.source)}. ${esc(S.case.url)}</p>` : ""}</div></div>` : ""}
${S.source ? `<p class="s">Mesures publiées : ${esc(S.source.text)}. ${esc(S.source.url)}</p>` : ""}
<fieldset><legend>Que voulez-vous améliorer ?</legend><div class="two">${field("Nom de l'étude", "name", S.name)}${field("But, en une phrase (facultatif)", "purpose", S.purpose)}</div></fieldset>
<fieldset><legend>Que mesurez-vous ?</legend>${S.responses.map((r, i) => `<div class="item rep">${field("Mesure", `responses.${i}.name`, r.name)}${field("Unité", `responses.${i}.unit`, r.unit)}
<label>Vous voulez<select data-f="responses.${i}.goal">${[["minimize", "La plus petite valeur"], ["maximize", "La plus grande valeur"], ["target", "Une valeur précise"], ["limit", "Respecter une limite"]].map(([v, t]) => `<option value="${v}" ${r.goal === v ? "selected" : ""}>${t}</option>`).join("")}</select></label>
${r.goal === "target" ? field("Valeur visée", `responses.${i}.target`, r.target, NUM) + field("Tolérance ±", `responses.${i}.tolerance`, r.tolerance, NUM) : r.goal === "limit" ? field("Au moins", `responses.${i}.floor`, r.floor, NUM) + field("Au plus", `responses.${i}.limit`, r.limit, NUM) : `<div class="wide">${field(r.goal === "minimize" ? "Au plus (facultatif)" : "Au moins (facultatif)", `responses.${i}.limit`, r.limit, NUM)}</div>`}
<button data-del="responses.${i}" ${S.responses.length < 2 ? "disabled" : ""} aria-label="Retirer la mesure ${i + 1}">Retirer</button>
<div class="foot useful">${field(`Écart qui compte pour vous${r.unit ? `, en${gapUnit(r.unit)}` : ""} (facultatif)`, `responses.${i}.useful`, r.useful, NUM)}<p class="s">En dessous de cet écart, un effet ne changerait rien pour vous. Le logiciel dira alors si un effet prouvé vaut la peine d'agir.</p></div></div>`).join("")}${S.responses.length > 1 ? `<p class="s">Pour alléger une pièce qui doit tenir : demandez la plus petite masse, et choisissez « Respecter une limite » pour la contrainte et la déformation.</p>` : ""}<div><button data-add="responses" ${S.responses.length > 5 ? "disabled" : ""}>Ajouter une mesure</button></div></fieldset>
<fieldset><legend>Que pouvez-vous régler ?</legend>${S.factors.map((q, i) => `<div class="item">${field("Réglage", `factors.${i}.name`, q.name)}<label>Type<select data-f="factors.${i}.kind"><option value="quantitative">Un nombre</option><option value="categorical" ${q.kind === "categorical" ? "selected" : ""}>Un choix</option></select></label>
${q.kind === "categorical" ? `<div class="wide">${field("Choix possibles, séparés par des virgules", `factors.${i}.levels`, Array.isArray(q.levels) ? q.levels.join(", ") : q.levels)}</div><span></span>` : field("Minimum", `factors.${i}.low`, q.low, NUM) + field("Maximum", `factors.${i}.high`, q.high, NUM) + field("Unité", `factors.${i}.unit`, q.unit)}
<button data-del="factors.${i}" ${S.factors.length < 2 ? "disabled" : ""} aria-label="Retirer le réglage ${i + 1}">Retirer</button><label class="check foot"><input type="checkbox" data-f="factors.${i}.hard" ${q.hard ? "checked" : ""}>Long ou difficile à changer</label></div>`).join("")}<div><button data-add="factors" ${S.factors.length > 11 ? "disabled" : ""}>Ajouter un réglage</button></div></fieldset>
<p class="err" id="problem" role="alert" hidden></p><div class="row end"><span></span><button class="go" id="toplan">Choisir le plan</button></div></div>`;
};
function setPath(path, value) { const k = path.split("."), last = k.pop(); k.reduce((o, x) => o[x], draft)[last] = value; }
async function saveDescription() {
  if (!draft) return true;
  const sent = draft;
  if (JSON.stringify(sent) === JSON.stringify(state.study)) { draft = null; return true; }
  try {
    const { name, purpose, factors, responses } = sent;
    if (await change("describe", { description: { name, purpose, factors, responses } }, "Effacer les mesures")) { draft = null; advice = null; return true; }
    draft = null; await render(); return false;
  } catch (e) { problem(e.message); return false; }
}
function problem(text, path) {
  const p = $("#problem"); if (!p) return toast(text);
  p.textContent = text; p.hidden = false;
  const input = path && $(`[data-f="${path}"]`);
  if (input) { input.classList.add("bad"); input.setAttribute("aria-invalid", "true"); input.focus(); }
}

/* Plan ------------------------------------------------------------------- */
const duration = m => { if (m == null) return ""; const h = Math.floor(m / 60), r = Math.round(m % 60); return h ? `${h} h${r ? " " + r : ""}` : r + " min"; };
HTML.plan = async () => {
  const S = state.study, N = S.needs;
  advice = advice || await api("advice");
  chosen = Math.min(chosen, advice.options.length - 1);
  const o = advice.options[chosen];
  const goals = [["regler", "Trouver le meilleur réglage"], ["comprendre", "Savoir quels réglages comptent"], ["robustesse", "Rester stable malgré les perturbations"]];
  return `<div class="pg"><div><h1>Quel plan vous faut-il ?</h1><p class="lead">Répondez à ces questions : le logiciel choisit le plan et dit pourquoi.</p></div>
<div class="two"><div class="stack"><label>Que cherchez-vous ?<select data-need="goal">${goals.map(([v, t]) => `<option value="${v}" ${N.goal === v ? "selected" : ""}>${t}</option>`).join("")}</select></label>
<div class="two" style="gap:16px"><label>Combien d'essais au maximum ?<input data-need="maximum_runs" ${NUM} value="${exact(N.maximum_runs)}" placeholder="Peu importe"></label><label>Minutes par essai (facultatif)<input data-need="minutes" ${NUM} value="${exact(N.minutes)}"></label></div></div>
<div class="stack"><label class="check"><input type="checkbox" data-need="extremes_risky" ${N.extremes_risky ? "checked" : ""}>Pousser tous les réglages à fond en même temps est risqué</label>
<label class="check"><input type="checkbox" data-need="simulation" ${N.simulation ? "checked" : ""}>Les résultats viennent d'une simulation (Creo Simulate, Moldflow…)</label></div></div>
<div class="two"><div class="opts" role="radiogroup" aria-label="Plans proposés">${advice.options.map((x, i) => `<button class="opt" role="radio" aria-checked="${i === chosen}" data-opt="${i}"><strong>${x.runs}<small>essais</small></strong><span><b>${esc(x.title)}</b>${i ? "" : '<span class="tag">Conseillé</span>'}<br>${i ? `<span class="s">${esc(x.label)}.</span> ` : ""}${esc(x.reason)}${x.minutes ? ` <span class="s">Environ ${duration(x.minutes)}.</span>` : ""}</span></button>`).join("")}</div>
<div class="stack">${cube(o.points)}<h3>Ce que ce plan montrera</h3><ul class="plain">${o.learns.map(t => `<li>${esc(t[0].toUpperCase() + t.slice(1))}</li>`).join("")}</ul>${o.limits.length ? `<h3>Ses limites</h3><ul class="plain">${o.limits.map(t => `<li>${esc(t)}</li>`).join("")}</ul>` : ""}${chosen ? "" : advice.notes.map(t => `<p class="s">${esc(t)}</p>`).join("")}</div></div>
${learning ? await course("plan", { position: chosen }) : ""}<div><button id="learn" aria-expanded="${learning}">${learning ? "Fermer le cours" : "Comprendre les plans"}</button></div>
<div class="row end">${S.runs.length ? `<span class="s">Plan actuel : ${esc(S.plan.title)}, ${S.runs.length} essais.</span>` : "<span></span>"}<div class="row">${S.runs.length ? '<button data-go="essais">Garder le plan actuel</button>' : ""}<button class="go" id="choose">Créer la feuille d'essais</button></div></div></div>`;
};
/* Les essais dans l'espace des trois premiers réglages chiffrés. */
function cube(points) {
  const S = state.study, idx = S.factors.map((q, i) => q.kind === "quantitative" ? i : -1).filter(i => i >= 0);
  if (S.factors.length !== 3 || idx.length !== 3) return "";
  const P = ([x, y, z]) => [230 + (x - y) * 88, 160 + (x + y) * 34 - z * 62], count = new Map();
  for (const p of points) { const c = idx.map(i => { const q = S.factors[i]; return +((2 * p[i] - q.low - q.high) / (q.high - q.low)).toFixed(2); }); count.set(c.join(), (count.get(c.join()) || 0) + 1); }
  const v = []; for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) v.push([x, y, z]);
  const lines = v.flatMap((a, i) => v.slice(i + 1).filter(b => a.filter((c, k) => c !== b[k]).length === 1).map(b => `<path d="M${P(a)}L${P(b)}" stroke="#8490ab" stroke-width="1.5" ${[a, b].some(p => p.every(c => c === -1)) ? 'stroke-dasharray="4 5"' : ""}/>`)).join("");
  const dots = [...count].map(([k, n]) => [k.split(",").map(Number), n]).sort((a, b) => a[0][0] + a[0][1] - b[0][0] - b[0][1]).map(([c, n]) => { const [x, y] = P(c); return `<circle cx="${x}" cy="${y}" r="${n > 1 ? 12 : 8}" fill="${n > 1 ? "#ff7a1a" : "#2563d9"}" stroke="#fff" stroke-width="2"/>${n > 1 ? `<text x="${x}" y="${y + 5}" text-anchor="middle" font-weight="700">${n}</text>` : ""}`; }).join("");
  const [a, b, c] = idx.map(i => esc(S.factors[i].name));
  return `<figure><svg viewBox="0 0 460 330" role="img" aria-label="Position des essais" style="width:100%;max-width:520px" font-size="14">${lines}${dots}<text x="456" y="322" text-anchor="end">${a} ↗</text><text x="4" y="322">↖ ${b}</text><text x="4" y="16">↑ ${c}</text></svg><figcaption class="s">Chaque point est un essai.${[...count.values()].some(n => n > 1) ? " Le point orange est refait plusieurs fois, pour mesurer la dispersion." : ""}</figcaption></figure>`;
}

/* Essais ----------------------------------------------------------------- */
const full = r => r.skipped || r.values.every(v => v != null);
function firstEmpty() { const i = state.study?.runs.findIndex(r => !full(r)); cur = i > 0 ? i : 0; warned = null; }
function runsTable() {
  const S = state.study;
  return `<div class="scroll"><table><thead><tr><th>Essai</th>${S.factors.map(q => `<th>${esc(q.name)}${q.unit ? `<br>${esc(q.unit)}` : ""}</th>`).join("")}${S.responses.map(r => `<th>${esc(r.name)}${r.unit ? `<br>${esc(r.unit)}` : ""}</th>`).join("")}</tr></thead><tbody>${S.runs.map((r, i) => `<tr class="${i === cur ? "on" : ""}"><td>${i + 1}${r.note ? ` <span title="${esc(r.note)}">✎</span>` : ""}</td>${r.settings.map(v => `<td>${esc(exact(v))}</td>`).join("")}${r.values.map(v => `<td>${v == null && r.skipped ? '<span class="s">manquante</span>' : `<b>${esc(exact(v))}</b>`}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
HTML.essais = async () => {
  const S = state.study, n = S.runs.length;
  if (!n) return `<div class="pg"><div class="empty"><h1>Pas encore de feuille d'essais</h1><p class="lead">Choisissez d'abord un plan : il fixe les réglages de chaque essai.</p><button class="go" data-go="plan">Choisir un plan</button></div></div>`;
  const r = S.runs[cur], before = S.runs[cur - 1], left = n - state.done, group = r.plot != null && before && before.plot !== r.plot, hard = S.factors.filter(q => q.hard).map(q => q.name);
  return `<div class="pg"><div class="row" style="justify-content:space-between"><h1>Essai ${cur + 1} sur ${n}</h1><span class="s">${left ? `${left} à faire${S.needs.minutes ? `, environ ${duration(left * S.needs.minutes)}` : ""}` : S.runs.some(q => q.skipped) ? "Tous les essais sont traités" : "Tous les essais sont mesurés"}</span></div>
<div class="two"><form class="run" id="run"><dl>${S.factors.map((q, i) => { const moved = before && before.settings[i] !== r.settings[i]; return `<div><dt>${esc(q.name)}${moved ? `<em>${q.kind === "categorical" ? "Changer" : r.settings[i] > before.settings[i] ? "Augmenter" : "Baisser"}, était à ${esc(exact(before.settings[i]))}</em>` : ""}</dt><dd>${esc(exact(r.settings[i]))}<small>${unit(q.unit)}</small></dd></div>`; }).join("")}</dl>${group && hard.length ? `<p class="group">Nouveau groupe : refaites entièrement le réglage de ${esc(names(hard))}, même si la valeur est la même. L'analyse en dépend.</p>` : ""}
<div class="two" style="gap:14px">${S.responses.map((q, i) => `<label>${esc(q.name)}${q.unit ? ` (${esc(q.unit)})` : ""}<input class="val" data-v="${i}" ${NUM} autocomplete="off" value="${esc(exact(r.values[i]))}"></label>`).join("")}</div>
<label>Remarque (facultatif)<input id="note" autocomplete="off" value="${esc(r.note)}"></label><p class="err" id="problem" role="alert" hidden></p><div><button class="go">${left > 1 || (left === 1 && full(r)) ? "Enregistrer et continuer" : "Enregistrer"}</button> <button type="button" id="skip">Essai impossible ou raté</button></div>${r.skipped ? '<p class="s">Cet essai est noté sans mesure complète. Vous pouvez encore la saisir.</p>' : ""}</form>
<div class="stack"><div class="dots" role="group" aria-label="Aller à un essai">${S.runs.map((q, i) => `<button data-run="${i}" class="${q.skipped ? "full skip" : full(q) ? "full" : ""}" ${i === cur ? 'aria-current="true"' : ""} aria-label="Essai ${i + 1}${q.skipped ? ", sans mesure" : full(q) ? ", mesuré" : ""}">${i + 1}</button>`).join("")}</div>
<div class="row"><button data-export="excel">Feuille Excel à remplir</button><button id="import">Importer un fichier</button><input type="file" id="file" accept=".xlsx,.csv" hidden></div>
${runsTable()}</div></div>
<div class="row end"><span class="s">${S.plan.metadata.randomized && !S.needs.simulation ? "L'ordre est tiré au sort : une dérive de la machine ne fausse pas le résultat." : ""}</span><button class="${state.complete ? "go" : ""}" data-go="resultats" ${state.complete ? "" : "disabled"}>Voir les résultats</button></div></div>`;
};
AFTER.essais = () => { const v = $("[data-v]"); if (v && !v.value) v.focus({ preventScroll: true }); };

/* Résultats -------------------------------------------------------------- */
const tone = c => c === "Fiable" ? ["g", "✓"] : /^À/.test(c) ? ["o", "!"] : ["r", "✕"];
const need = async () => { const name = state.study.responses[resp = Math.min(resp, state.study.responses.length - 1)].name; if (report?.response !== name) report = await api("results", { response: name }); if (!best) best = await api("best"); if (!settings) settings = { ...best.settings }; };
/* Les deux réglages chiffrés qui comptent le plus. */
const topTwo = R => { const q = state.study.factors.filter(x => x.kind === "quantitative").map(x => x.name); return [...new Set([...R.summary.ranking.filter(n => q.includes(n)), ...q])].slice(0, 2); };
async function course(id, more = {}) {
  const a = await api("lesson", { step: id, ...more });
  return a.courses.map(c => `<article class="cours"><h1>${esc(c.title)}</h1><p class="key">${esc(c.key)}</p>${c.example ? `<div class="chez"><h3>${esc(c.example_title)}</h3><p>${esc(c.example)}</p></div>` : ""}${c.sections.map(x => `<div><h3>${esc(x.title)}</h3>${x.text ? `<p>${esc(x.text)}</p>` : ""}${x.points.length ? `<ul class="plain">${x.points.map(([w, t]) => `<li><b>${esc(w)} :</b> ${esc(t)}</li>`).join("")}</ul>` : ""}</div>`).join("")}</article>`).join("");
}
HTML.resultats = async () => {
  await need();
  const S = state.study, id = STEPS[step][0], c = report.summary, [t, mark] = tone(c.confidence);
  const body = tab === "comprendre" ? await course(id, { response: report.response }) : (tab === "detail" ? DETAIL : RESULT)[id]();
  return `<nav class="steps" aria-label="Étapes de l'analyse">${STEPS.map(([, n], i) => `<button data-step="${i}" ${i === step ? 'aria-current="step"' : ""}><i>${i + 1}</i><span>${n}</span></button>`).join("")}</nav>
<div class="pg"><div class="row" style="justify-content:space-between"><div class="seg" role="tablist" aria-label="Niveau de détail">${[["resultat", "Résultat"], ["detail", "Détail"], ["comprendre", "Comprendre"]].map(([v, n]) => `<button role="tab" data-tab="${v}" aria-selected="${tab === v}">${n}</button>`).join("")}</div>
${S.responses.length > 1 && (step < 5 || tab === "comprendre") ? `<div class="seg" role="group" aria-label="Mesure étudiée">${S.responses.map((r, i) => `<button data-resp="${i}" aria-pressed="${i === resp}">${esc(r.name)}</button>`).join("")}</div>` : ""}</div>
${id === "qualite" && tab === "resultat" ? `<div class="conf ${t}"><i aria-hidden="true">${mark}</i><div><b>${esc(c.confidence)}</b><p>${c.reasons.map(esc).join(" ")}</p></div></div>` : ""}
${body}
<div class="row end">${step ? `<button data-step="${step - 1}">${STEPS[step - 1][1]}</button>` : "<span></span>"}${step < STEPS.length - 1 ? `<button class="go" data-step="${step + 1}">Continuer : ${STEPS[step + 1][1]}</button>` : '<button class="go" data-go="confirmer">Continuer : confirmer ce réglage</button>'}</div></div>`;
};
const badge = v => { const k = { "Effet prouvé": ["g", "✓"], "Piste à confirmer": ["o", "~"], "Réponse courbe": ["o", "~"] }[v]; return !v ? "" : `<span class="mark ${k ? k[0] : ""}" style="font-weight:600">${k ? `<i aria-hidden="true">${k[1]}</i>` : ""}${esc(v)}</span>`; };
/* Pourquoi le logiciel retient parfois moins d'effets que Minitab. */
const strict = (A, hint) => `<details class="more"><summary>Pourquoi ${hint.length > 1 ? "ces pistes ne sont pas retenues" : "cette piste n'est pas retenue"}, alors que p est sous ${f(A.alpha)} ?</summary><p>Minitab juge chaque effet séparément et ${hint.length > 1 ? "les" : "le"} marquerait comme significatif${hint.length > 1 ? "s" : ""}. Ce plan teste ${A.shared} interactions ou courbures à la fois : même si aucune n'existait, le hasard en ferait passer au moins une dans environ ${f(100 * (1 - (1 - A.alpha) ** A.shared), 2)} % des études.</p><p>Le logiciel partage donc ce risque : une interaction ou une courbure est prouvée si p est sous ${f(A.alpha / A.shared, 2)}. Les réglages seuls gardent le seuil de ${f(A.alpha)}. Une piste n'est pas rejetée : quelques essais de plus la confirmeraient ou non.</p></details>`;
const names = l => l.length < 2 ? l.join("") : l.slice(0, -1).join(", ") + " et " + l.at(-1);
const MULTIPLIES = `<p class="s">Ici, chaque réglage multiplie le résultat au lieu de s'y ajouter, comme souvent en calcul de structure. Le tableau est donc calculé sur le logarithme du résultat, ce qui prévoit mieux vos calculs. Une interaction absente ici peut se voir à l'étape « Interactions », où les droites sont dans votre unité.</p>`;
const RESULT = {
  anova() {
    const A = report.anova, proved = A.rows.filter(r => r.verdict === "Effet prouvé"), hint = A.rows.filter(r => r.verdict === "Piste à confirmer");
    return `<h1>Quels effets sont prouvés ?</h1><p class="say">${proved.length ? `${proved.length} effet${proved.length > 1 ? "s sont prouvés" : " est prouvé"} : ${names(proved.map(r => esc(r.source)))}.` : "Aucun effet n'est prouvé avec ces essais."}</p>
<div class="scroll"><table><thead><tr><th>Source</th><th>Part des écarts</th>${A.deterministic ? "" : "<th>F</th><th>Valeur p</th>"}<th class="l">Lecture</th></tr></thead><tbody>${A.rows.map(r => `<tr><td>${esc(r.source)}</td><td>${share(r.share)}</td>${A.deterministic ? "" : `<td>${f(r.f)}</td><td>${pv(r.p)}</td>`}<td class="l">${badge(r.verdict)}</td></tr>`).join("")}</tbody></table></div>
${A.multiplicative ? MULTIPLIES : ""}
${hint.length && !A.lenth && !A.deterministic ? strict(A, hint) : ""}`;
  },
  effets() {
    const c = report.summary;
    return `<h1>Qu'est-ce qui compte, et de combien ?</h1><ul class="plain say">${c.findings.map(t => `<li>${esc(t)}</li>`).join("")}</ul>${c.unseen.map(t => `<p>${esc(t)}</p>`).join("")}
${report.effects.useful && report.effects.sizes.length ? `<figure><h2>Prouvé, et assez grand pour vous ?</h2><div class="plot" data-plot="sizes"></div><figcaption>Le point est le plus grand changement obtenu en déplaçant ce réglage seul. La barre montre l'incertitude. À droite du trait orange, l'effet dépasse votre seuil de ${f(report.effects.useful)}${gapUnit(state.study.responses[resp].unit)}.</figcaption></figure>` : ""}
<figure><h2>Les effets, du plus grand au plus petit</h2><div class="plot" data-plot="pareto"></div><figcaption>${report.anova.deterministic ? `Plus la barre est longue, plus le réglage change le résultat.${report.anova.multiplicative ? " Les longueurs sont calculées sur le logarithme du résultat." : ""}` : "Une barre qui dépasse le trait rouge est un effet trop grand pour venir du hasard."}</figcaption></figure>
<figure><h2>Comment chaque réglage agit</h2><div class="plot" data-plot="main"></div><figcaption>Pente forte, effet important.${report.anova.deterministic ? "" : " Les barres verticales montrent l'incertitude."}</figcaption></figure>`;
  },
  interactions() {
    const all = report.interactions, clear = all.filter(x => x.status === "Interaction nette");
    if (!all.length) return `<h1>Quels réglages agissent ensemble ?</h1><p class="lead">Il faut au moins deux réglages pour parler d'interaction.</p>`;
    return `<h1>Quels réglages agissent ensemble ?</h1><p class="say">${clear.length ? `${names(clear.map(x => `${esc(x.first)} avec ${esc(x.second)}`))}.` : all.every(x => !x.lines.length) ? "Ce plan ne permet pas de le dire." : "Aucune interaction n'est démontrée."}</p>
<div class="pairs">${all.map((x, i) => { const k = { "Interaction nette": ["g", "✓"], "Piste à confirmer": ["o", "~"] }[x.status] || ["", x.lines.length ? "=" : "?"]; return `<figure><h3>${esc(x.first)} et ${esc(x.second)}</h3><span class="mark ${k[0]}"><i aria-hidden="true" ${k[0] ? "" : 'style="background:#4a5573"'}>${k[1]}</i>${esc(x.status)}</span>${`<div ${x.lines.length ? `class="plot" data-pair="${i}"` : ""}></div>`}<figcaption>${esc(x.message)}</figcaption></figure>`; }).join("")}</div>`;
  },
  qualite() {
    const A = report.anova, P = A.r2_predicted;
    return `<h1>Peut-on croire le modèle ?</h1><p class="say">Il explique ${pct(A.r2)} des écarts entre les essais${P == null ? "." : P <= 0 ? ", mais il ne sait pas prévoir un essai nouveau." : ` et en prévoirait ${pct(P)} sur un essai nouveau.`}${A.usual_error ? ` ${esc(A.usual_error)}` : ""}</p>
<ul class="plain">${report.check.messages.map(t => `<li>${esc(t)}</li>`).join("")}</ul>
${report.can_simplify ? `<div class="conf n"><i aria-hidden="true">i</i><div><b>${report.simplified ? "Modèle limité aux effets démontrés" : "Un modèle plus simple prévoit mieux"}</b><p>${report.simplified ? "Les effets non démontrés ont été retirés du calcul." : "En gardant seulement les effets démontrés, la prévision d'un essai nouveau s'améliore."}</p><button id="simplify">${report.simplified ? "Revenir au modèle complet" : "Utiliser le modèle plus simple"}</button></div></div>` : ""}
<div class="two"><figure><h2>Mesuré et prévu</h2><div class="plot" data-plot="observed"></div><figcaption>Plus les points sont près de la ligne, mieux le modèle décrit les essais.</figcaption></figure>
<figure><h2>Droite de Henry</h2><div class="plot" data-plot="henry"></div><figcaption>${A.deterministic ? "Une simulation n'a pas de hasard : cette droite compte peu ici. Un point très à l'écart signale un calcul mal décrit par le modèle." : "Si les points suivent la droite, les erreurs restantes ressemblent à un hasard ordinaire."}</figcaption></figure></div>`;
  },
  surfaces() {
    const S = state.study, q = S.factors.filter(x => x.kind === "quantitative");
    if (q.length < 2) return `<h1>Où est la bonne zone ?</h1><p class="lead">Une carte demande au moins deux réglages chiffrés. Passez au réglage conseillé.</p>`;
    if (!axes || axes.some(a => !q.some(x => x.name === a)) || axes[0] === axes[1]) axes = topTwo(report);
    const limited = S.responses.some(bounded), rest = S.factors.filter(x => !axes.includes(x.name));
    if (chart === "zone" && !limited) chart = "contour";
    return `<h1>Où est la bonne zone ?</h1>${best.trusted ? "" : `<div class="conf r"><i aria-hidden="true">!</i><div><b>Prévision peu fiable</b><p>Au moins une mesure est mal prévue par le modèle. Servez-vous de cet écran pour vous orienter, pas pour décider.</p></div></div>`}
<div class="row"><div class="seg" role="group" aria-label="Type de graphique">${[...(limited ? [["zone", "Zone conforme"]] : []), ["contour", "Carte"], ["surface", "Surface 3D"]].map(([v, t]) => `<button data-chart="${v}" aria-pressed="${chart === v}">${t}</button>`).join("")}</div></div>
<div class="map"><figure><div class="plot" id="map" style="min-height:480px"></div>${chart === "zone" ? `<div class="legend"><span><i style="background:#2563d9"></i>Conforme</span><span><i style="background:#a9c5f7"></i>De justesse</span><span><i style="background:#e9edf5"></i>Hors limite</span></div>` : ""}<figcaption id="mapcap"></figcaption></figure>
<div class="stack">${q.length > 2 ? ["En largeur", "En hauteur"].map((t, i) => `<label>${t}<select data-axis="${i}">${q.map(x => `<option ${axes[i] === x.name ? "selected" : ""}>${esc(x.name)}</option>`).join("")}</select></label>`).join("") : ""}
${rest.length ? `<h3>Les autres réglages</h3>${rest.map(slider).join("")}` : ""}<div><button id="reset">Revenir au réglage conseillé</button></div></div></div>`;
  },
  reglage() {
    const S = state.study, b = best;
    return `<h1>${b.reachable ? "Le réglage conseillé" : "Aucun réglage essayé ne tient toutes les limites"}</h1>${b.reachable ? "" : '<p class="lead">Voici celui qui s\'en approche le plus. Élargissez une plage ou revoyez une limite.</p>' + (b.blocking.length ? `<div class="conf r"><i aria-hidden="true">!</i><div><b>Ce qui bloque</b>${b.blocking.map(t => `<p>${esc(t)}</p>`).join("")}</div></div>` : "")}
<div class="best">${S.factors.map(q => `<div><span>${esc(q.name)}</span><strong>${esc(f(b.settings[q.name]))}<small>${unit(q.unit)}</small></strong></div>`).join("")}</div>
<div class="pred">${b.predictions.map(predCard).join("")}</div>
${b.reachable ? margin() : ""}
${b.edges.length && b.reachable ? `<p>Ce réglage touche le bord de la plage pour ${names(b.edges.map(x => `« ${esc(x)} »`))} : un réglage encore meilleur existe peut-être au-delà.</p>` : ""}
${toConfirm()}`;
  },
  prediction() {
    const S = state.study;
    return `<h1>Que donnera un autre réglage ?</h1>${best.trusted ? "" : `<div class="conf r"><i aria-hidden="true">!</i><div><b>Prévision peu fiable</b><p>Au moins une mesure est mal prévue par le modèle. Servez-vous de cet écran pour vous orienter, pas pour décider.</p></div></div>`}
<div class="two"><div class="stack">${S.factors.map(slider).join("")}<div><button id="reset">Revenir au réglage conseillé</button></div></div><div class="pred" id="pred" aria-live="polite"></div></div>`;
  },
};
const bounded = r => r.goal === "target" || r.goal === "limit" || r.limit != null;
const slider = x => { const i = state.study.factors.indexOf(x); return x.kind === "categorical" ? `<label>${esc(x.name)}<select data-set="${i}">${x.levels.map(l => `<option ${settings[x.name] === l ? "selected" : ""}>${esc(l)}</option>`).join("")}</select></label>` : `<div class="slide"><div class="top"><label for="sl${i}">${esc(x.name)}</label><output id="out${i}">${f(settings[x.name])}${unit(x.unit)}</output></div><input type="range" id="sl${i}" data-set="${i}" min="${x.low}" max="${x.high}" step="${(x.high - x.low) / 100}" value="${settings[x.name]}"><div class="ends"><span>${f(x.low)}</span><span>conseillé : ${f(best.settings[x.name])}</span><span>${f(x.high)}</span></div></div>`; };
/* Dit si la marge d'erreur de la prévision tient aussi dans les limites demandées. */
function margin() {
  const limited = new Set(state.study.responses.filter(r => r.goal === "limit").map(r => r.name));
  const seen = best.predictions.filter(x => limited.has(x.response)), tight = seen.filter(x => x.status === "De justesse");
  const next = simulated() ? "Le vrai calcul" : "Une pièce";
  if (tight.length) return `<p>${names(tight.map(x => `« ${esc(x.response)} »`))} : la limite est tenue, mais sans marge. ${next} peut la dépasser.</p>`;
  return seen.length && seen.every(x => x.status === "Conforme" && !x.doubt) ? "<p>Vos limites sont tenues, marge d'erreur de la prévision comprise. Cette marge ne remplace pas votre coefficient de sécurité.</p>" : "";
}
/* Le réglage conseillé reste un calcul tant que rien ne l'a vérifié. */
const confirmed = () => Object.values(state.study.confirmation || {}).flat().some(v => v != null);
function toConfirm() {
  const doubts = best.predictions.filter(x => x.doubt), sim = state.study.needs.simulation;
  if (confirmed()) return `<div class="conf n"><i aria-hidden="true">i</i><div><b>${sim ? "Vous avez déjà vérifié ce réglage" : "Vous avez déjà fait des essais de confirmation"}</b><p>Leur comparaison avec la prévision est dans l'étape « Confirmer ».</p><button data-go="confirmer">Voir la confirmation</button></div></div>`;
  return `<div class="conf ${best.trusted ? "o" : "r"}"><i aria-hidden="true">!</i><div><b>${doubts.length ? "À ne pas appliquer sans vérifier" : sim ? "C'est encore une estimation" : "C'est encore un calcul, pas une mesure"}</b><p>${doubts.length ? [...new Set(doubts.map(x => x.doubt))].map(d => `${names(doubts.filter(x => x.doubt === d).map(x => esc(x.response)))} : ${esc(d[0].toLowerCase() + d.slice(1))}`).join(" ") : sim ? "Le modèle remplace vos simulations par une formule plus simple." : "L'intervalle suppose que le modèle est juste et que rien n'a changé depuis les essais."} ${sim ? "Lancez le calcul à ce réglage pour le vérifier." : "Trois pièces à ce réglage suffisent à le vérifier."}</p><button class="go" data-go="confirmer">Confirmer ce réglage</button></div></div>`;
}
const predCard = x => { const [t, m, label] = x.doubt && x.status !== "Hors limite" ? ["o", "!", "À confirmer"] : { "Conforme": ["g", "✓"], "De justesse": ["o", "~"], "Hors limite": ["r", "✕"] }[x.status]?.concat(x.status) || ["n", ""]; return `<div class="${t}"><span style="color:var(--ink)">${esc(x.response)}</span><strong>${fd(x.mean, x.digits)}${unit(x.unit)}</strong>${m ? `<b>${m} ${label}</b>` : ""}<p>${x.low == null ? simulated() ? "Erreur du modèle inconnue" : "Incertitude non calculable" : `${simulated() ? "Le vrai calcul devrait tomber" : "Une pièce :"} entre ${fd(x.low, x.digits)} et ${fd(x.high, x.digits)}${x.doubt ? ", si le modèle est juste" : ""}`}</p></div>`; };
const MARGINS = () => simulated() ? "<th>Vrai calcul, entre</th>" : "<th>Moyenne, entre</th><th>Une pièce, entre</th>";
const inner = x => simulated() ? "" : `<td>${x.mean_low == null ? "" : `${fd(x.mean_low, x.digits)} et ${fd(x.mean_high, x.digits)}`}</td>`;
const DETAIL = {
  anova() {
    const A = report.anova;
    return `<h1>ANOVA détaillée</h1><p class="lead">${A.deterministic ? "Une simulation relancée donne la même valeur : il n'y a pas de hasard, donc ni F ni p. Un effet est prouvé quand il dépasse deux fois l'erreur du modèle." : "F compare chaque effet au hasard. Plus F est grand, plus p est petit, plus l'effet est sûr."}${A.lenth ? " Sans essai répété, l'erreur est estimée par la méthode de Lenth, à partir des petits effets." : ""}${A.split_plot ? " Un réglage est difficile à changer : l'analyse utilise deux erreurs, une pour lui et une pour les autres." : ""}</p>
<div class="scroll"><table><thead><tr><th>Source</th><th>DDL</th><th>Somme des carrés</th><th>Carré moyen</th>${A.deterministic ? "" : "<th>F</th><th>Valeur p</th>"}</tr></thead><tbody>${A.rows.map(r => `<tr><td>${esc(r.source)}</td><td>${f(r.df)}</td><td>${f(r.ss, 5)}</td><td>${f(r.ms, 5)}</td>${A.deterministic ? "" : `<td>${f(r.f, 5)}</td><td>${pv(r.p)}</td>`}</tr>`).join("")}</tbody></table></div>
<p class="s">Les réglages sont centrés avant le calcul. Un logiciel ou un article qui calcule sans centrer peut donner d'autres valeurs F pour les réglages seuls, quand le modèle contient des interactions ou des courbures.</p>
${A.multiplicative ? MULTIPLIES : ""}${[...A.warnings, ...(A.dropped.length ? ["Termes impossibles à séparer, retirés du modèle : " + A.dropped.join(", ") + "."] : [])].map(t => `<p>${esc(t)}</p>`).join("")}`;
  },
  effets() {
    const E = report.effects, u = gapUnit(state.study.responses[resp].unit);
    return `${E.sizes.length ? `<h1>La taille des effets</h1><p class="lead">Plus grand changement de la mesure quand ce réglage parcourt sa plage, seul. S'il interagit avec un autre, on retient le cas où il agit le plus.</p>
<div class="scroll"><table><thead><tr><th>Réglage</th><th>Changement</th><th>Incertitude, entre</th><th class="l">Prouvé</th>${E.useful ? '<th class="l">Pour vous</th>' : ""}</tr></thead><tbody>${E.sizes.map(x => `<tr><td>${esc(x.factor)}</td><td>${x.size == null ? "" : f(x.size, 3) + u}</td><td>${x.high == null ? "non calculable" : `${f(x.low, 3)} et ${f(x.high, 3)}`}</td><td class="l">${x.demonstrated ? "Oui" : "Non"}</td>${E.useful ? `<td class="l">${esc(x.verdict)}</td>` : ""}</tr>`).join("")}</tbody></table></div>${E.useful ? "" : `<p class="s">Donnez l'écart qui compte pour vous dans « Décrire » : le logiciel dira quels effets valent la peine d'agir.</p>`}` : ""}
<h1>Coefficients du modèle</h1><p class="lead">Les réglages sont ramenés entre −1 (minimum) et +1 (maximum), pour les comparer entre eux. L'effet complet d'un réglage vaut deux fois son coefficient.${report.anova.multiplicative ? " Ces coefficients portent sur le logarithme népérien du résultat." : ""}</p>
<div class="scroll"><table><thead><tr><th>Terme</th><th>Coefficient codé</th>${simulated() ? "" : "<th>Erreur type</th><th>T</th><th>Valeur p</th>"}</tr></thead><tbody>${report.effects.coefficients.map(r => `<tr><td>${esc(r.term)}</td><td>${f(r.value, 5)}</td>${simulated() ? "" : `<td>${f(r.error)}</td><td>${f(r.t)}</td><td>${pv(r.p)}</td>`}</tr>`).join("")}</tbody></table></div>`;
  },
  interactions() {
    return `<h1>Chaque paire en détail</h1><p class="lead">Prévision aux quatre coins de chaque paire. Sans interaction, le changement serait le même sur les deux lignes.</p>${report.interactions.map(x => { const u = state.study.responses[resp].unit; return `<section class="stack"><h3>${esc(x.first)} et ${esc(x.second)} : ${esc(x.status.toLowerCase())}${x.p == null ? "" : `, p = ${pv(x.p)}`}</h3>${x.lines.length ? `<div class="scroll"><table><thead><tr><th>${esc(x.second)}</th><th>${esc(x.first)} : ${f(x.lines[0].x[0])}${unit(x.first_unit)}</th><th>${esc(x.first)} : ${f(x.lines[0].x.at(-1))}${unit(x.first_unit)}</th><th>Changement</th></tr></thead><tbody>${x.lines.map(l => `<tr><td>${f(l.level)}${unit(x.second_unit)}</td><td>${fd(l.y[0], report.digits)}${unit(u)}</td><td>${fd(l.y.at(-1), report.digits)}${unit(u)}</td><td>${l.y.at(-1) > l.y[0] ? "+" : ""}${fd(l.y.at(-1) - l.y[0], report.digits)}</td></tr>`).join("")}</tbody></table></div>` : `<p>${esc(x.message)}</p>`}</section>`; }).join("")}`;
  },
  qualite() {
    const C = report.check, A = report.anova;
    return `<h1>La qualité en chiffres</h1>
<div class="big4"><div>R²<strong>${pct(A.r2)}</strong><span class="s">part expliquée</span></div><div>R² ajusté<strong>${pct(A.r2_adjusted)}</strong><span class="s">corrigé du nombre de termes</span></div><div>R² prédit<strong>${pct(A.r2_predicted)}</strong><span class="s">part prévue sur un essai nouveau</span></div><div>${A.deterministic ? "Erreur" : "S"}<strong>${f(A.s)}</strong><span class="s">${A.deterministic ? "erreur habituelle sur un calcul nouveau" : "erreur type du modèle"}${unit(state.study.responses[resp].unit) ? ", en" + gapUnit(state.study.responses[resp].unit) : ""}</span></div></div>
${A.deterministic ? "" : `<h2>Manque d'ajustement</h2><p class="lead">Il compare l'erreur du modèle à la dispersion des essais répétés. Une valeur p sous 0,05 dit que le modèle oublie quelque chose.</p><div class="scroll"><table><thead><tr><th>Source</th><th>DDL</th><th>Somme des carrés</th><th>F</th><th>Valeur p</th></tr></thead><tbody>${A.lack_of_fit.map(r => `<tr><td>${esc(r.Source)}</td><td>${f(r.DDL)}</td><td>${f(r.Somme_carres)}</td><td>${f(r.F)}</td><td>${pv(r.p)}</td></tr>`).join("")}</tbody></table></div>`}
<h2>Résidus</h2>${C.residuals ? '<figure><div class="plot" data-plot="residuals"></div><figcaption>Quatre vues des écarts entre mesures et modèle : droite de Henry, résidus selon la prévision, répartition, et ordre des essais.</figcaption></figure>' : ""}
${A.deterministic ? "" : `<div class="scroll"><table><thead><tr><th>Test</th><th>Statistique</th><th>Valeur p</th><th class="l">Lecture</th></tr></thead><tbody>${C.tests.map(r => `<tr><td>${esc(r.Test)}</td><td>${f(r.Statistique)}</td><td>${pv(r.p)}</td><td class="l">${esc(r.Conclusion)}</td></tr>`).join("")}</tbody></table></div>`}
<h2>Essai par essai</h2><div class="scroll"><table><thead><tr><th>Essai</th><th>Mesuré</th><th>Prévu</th><th>Écart</th></tr></thead><tbody>${C.runs.map(r => `<tr><td>${r.run}</td><td>${f(r.observed, 6)}</td><td>${f(r.predicted, 6)}</td><td>${f(r.gap, 3)}</td></tr>`).join("")}</tbody></table></div>`;
  },
  surfaces() {
    const S = state.study, C = report.effects.coefficients;
    return `<h1>L'équation de la surface</h1><p class="lead">La carte est tracée avec cette équation. Chaque réglage y est ramené entre −1 (minimum) et +1 (maximum).</p><p class="eq">${report.anova.multiplicative ? `ln(${esc(report.response)})` : esc(report.response)} = ${C.map((r, i) => `${i ? (r.value < 0 ? " − " : " + ") : r.value < 0 ? "−" : ""}${f(Math.abs(r.value), 5)}${i ? " × " + esc(r.term.replace(/ \(courbure\)$/, "²")) : ""}`).join("")}</p>
<h2>Réglages fixés sur la carte</h2><div class="scroll"><table><thead><tr><th>Réglage</th><th>Valeur choisie</th><th>Réglage conseillé</th><th>Plage essayée</th></tr></thead><tbody>${S.factors.map(q => `<tr><td>${esc(q.name)}</td><td>${esc(f(settings[q.name]))}${unit(q.unit)}</td><td>${esc(f(best.settings[q.name]))}${unit(q.unit)}</td><td>${q.kind === "categorical" ? esc(q.levels.join(", ")) : `${f(q.low)} à ${f(q.high)}`}</td></tr>`).join("")}</tbody></table></div>`;
  },
  prediction() {
    const S = state.study;
    return `<h1>Les intervalles au réglage choisi</h1><p class="lead">Réglage : ${S.factors.map(q => `${esc(q.name)} ${esc(f(settings[q.name]))}${unit(q.unit)}`).join(", ")}. ${simulated() ? "Les limites viennent de l'erreur du modèle sur les calculs qu'on lui cache." : "Les intervalles sont calculés à 95 %."}</p><div class="scroll"><table><thead><tr><th>Mesure</th><th>Prévision</th>${MARGINS()}</tr></thead><tbody id="intervals"></tbody></table></div>`;
  },
  reglage() {
    const S = state.study, has = bounded, wish = r => r.goal === "limit" ? [r.floor == null ? "" : `au moins ${f(r.floor)}`, r.limit == null ? "" : `au plus ${f(r.limit)}`].filter(Boolean).join(", ") : r.goal === "target" ? `${f(r.target)} ± ${f(r.tolerance)}` : r.limit == null ? (r.goal === "minimize" ? "la plus petite" : "la plus grande") : `${r.goal === "minimize" ? "au plus" : "au moins"} ${f(r.limit)}`;
    return `<h1>Le réglage conseillé en chiffres</h1><div class="scroll"><table><thead><tr><th>Mesure</th><th>Souhait</th><th>Prévision</th>${MARGINS()}<th class="l">État</th></tr></thead><tbody>${best.predictions.map((x, i) => `<tr><td>${esc(x.response)}</td><td>${wish(S.responses[i])}${has(S.responses[i]) ? unit(x.unit) : ""}</td><td>${fd(x.mean, x.digits)}</td>${inner(x)}<td>${x.low == null ? "" : `${fd(x.low, x.digits)} et ${fd(x.high, x.digits)}`}</td><td class="l">${esc(x.status)}${x.doubt ? ", à confirmer" : ""}</td></tr>`).join("")}</tbody></table></div>
${S.responses.some(r => r.goal === "limit") ? `<p class="lead">Une limite à respecter passe avant tout le reste. Le logiciel garde si possible la marge d'erreur entre la prévision et la limite, puis il cherche le mieux pour les autres mesures.</p>` : ""}<p class="lead">Sans limite donnée, le logiciel cherche la plus petite ou la plus grande valeur possible dans les plages essayées, en donnant la même importance à chaque mesure.</p>`;
  },
};

/* Graphiques ------------------------------------------------------------- */
const CONFIG = { displaylogo: false, responsive: true, displayModeBar: "hover", modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"], toImageButtonOptions: { format: "png", scale: 2 } };
const AX = { showline: true, linecolor: "#131a33", gridcolor: "#dfe5f0", griddash: "dot", zeroline: false, ticks: "outside" };
const LAY = { font: { family: "Barlow, Segoe UI, sans-serif", size: 14, color: "#131a33" }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "white", separators: ", " };
const draw = (e, fig) => Plotly.react(e, fig.data, { ...fig.layout, autosize: true }, CONFIG);
function henry() {
  /* La première vue des « quatre résidus » du moteur, seule. */
  const R = report.check.residuals; if (!R) return null;
  const data = R.data.filter(t => (t.xaxis || "x") === "x" && (t.yaxis || "y") === "y").map(t => ({ ...t, showlegend: false }));
  const pick = k => { const { domain, anchor, ...rest } = R.layout[k]; return rest; };
  return { data, layout: { ...LAY, height: 460, margin: { l: 70, r: 20, t: 20, b: 60 }, xaxis: pick("xaxis"), yaxis: pick("yaxis") } };
}
/* Taille de chaque effet et son incertitude, face à l'écart qui compte. */
function sizesFigure() {
  const { sizes, useful } = report.effects, u = gapUnit(state.study.responses[resp].unit).trim(); if (!useful) return null;
  const rows = [...sizes].reverse(), color = x => !x.demonstrated ? "#94a3b8" : x.verdict === "Utile" ? "#2563d9" : x.verdict === "Sans doute utile" ? "#6f9bef" : "#4a5573";
  const label = x => x.verdict || "", top = 1.08 * Math.max(useful, ...rows.map(x => x.high ?? x.size));
  return { data: [{ type: "scatter", mode: "markers", x: rows.map(x => x.size), y: rows.map(x => x.factor), marker: { size: 13, color: rows.map(color), symbol: rows.map(x => x.demonstrated ? "circle" : "circle-open"), line: { width: 2, color: rows.map(color) } }, error_x: { type: "data", symmetric: false, array: rows.map(x => x.high == null ? 0 : x.high - x.size), arrayminus: rows.map(x => x.low == null ? 0 : x.size - x.low), color: "#4a5573", thickness: 2, width: 6 }, hoverinfo: "skip" }],
    layout: { ...LAY, height: 110 + 58 * rows.length, showlegend: false, margin: { l: 10, r: 190, t: 34, b: 56 }, xaxis: { ...AX, range: [0, top], title: { text: `Changement${u ? ` (${u})` : ""}` } }, yaxis: { ...AX, automargin: true, type: "category", ticks: "", range: [-.6, rows.length - .4] },
      shapes: [{ type: "line", x0: useful, x1: useful, yref: "paper", y0: 0, y1: 1, line: { color: "#ff7a1a", width: 3, dash: "dash" } }],
      annotations: [{ x: useful, yref: "paper", y: 1, yanchor: "bottom", showarrow: false, text: "Votre seuil", font: { color: "#9a3d00" } }, ...rows.map(x => ({ xref: "paper", x: 1, xanchor: "left", xshift: 10, y: x.factor, showarrow: false, text: label(x), font: { color: "#131a33" } }))] } };
}
function pairFigure(x) {
  const on = x.status === "Interaction nette" || x.status === "Piste à confirmer", colors = on ? ["#2563d9", "#ff7a1a", "#0f9d8f", "#13204a"] : ["#4a5573", "#94a3b8", "#475569", "#a8b2c1"];
  const all = report.interactions.flatMap(p => p.lines.flatMap(l => l.y)), lo = Math.min(...all), hi = Math.max(...all), m = (hi - lo) * .1 || 1;
  return { data: x.lines.map((l, i) => ({ x: l.x, y: l.y, type: "scatter", mode: "lines", name: `${x.second} : ${f(l.level)}${x.second_unit ? " " + x.second_unit : ""}`, line: { color: colors[i % 4], width: 3, dash: i % 2 ? "dash" : "solid" } })), layout: { ...LAY, height: 330, plot_bgcolor: on ? "white" : "#f1f3f8", margin: { l: 56, r: 10, t: 56, b: 56 }, xaxis: { ...AX, title: { text: x.first + (x.first_unit ? ` (${x.first_unit})` : "") } }, yaxis: { ...AX, range: [lo - m, hi + m] }, legend: { x: 0, y: 1.04, yanchor: "bottom" }, showlegend: true } };
}
async function drawMap() {
  const e = $("#map"); if (!e) return;
  const [a, b] = axes, S = state.study, key = JSON.stringify([axes, settings, chart, resp]);
  e.dataset.key = key;
  let fig, caption = "";
  if (chart === "zone") {
    const z = await api("zone", { first: a, second: b, settings }), q = n => S.factors.find(x => x.name === n), t = n => n + (q(n).unit ? ` (${q(n).unit})` : "");
    fig = { data: [{ type: "heatmap", x: z.x, y: z.y, z: z.state, zmin: 0, zmax: 2, showscale: false, hoverinfo: "x+y", colorscale: [[0, "#e9edf5"], [.33, "#e9edf5"], [.34, "#a9c5f7"], [.66, "#a9c5f7"], [.67, "#2563d9"], [1, "#2563d9"]] }, { x: [settings[a]], y: [settings[b]], mode: "markers", marker: { color: "#ff7a1a", size: 18, line: { color: "white", width: 3 } }, hoverinfo: "skip" }], layout: { ...LAY, height: 480, showlegend: false, margin: { l: 70, r: 16, t: 10, b: 60 }, xaxis: { ...AX, title: { text: t(a) } }, yaxis: { ...AX, title: { text: t(b) } } } };
    caption = z.share ? `Environ ${f(100 * z.share, 2)} % de cette carte tient toutes les limites.` : "Aucun point de cette carte ne tient toutes les limites.";
  } else { fig = await api("surface", { response: report.response, first: a, second: b, settings, kind: chart }); fig.layout.height = 480; caption = `${report.response} selon ${a} et ${b}. Point orange : le réglage des curseurs.`; }
  if (!e.isConnected || e.dataset.key !== key) return;
  $("#mapcap").textContent = caption;
  await draw(e, fig);
  if (chart !== "surface") { e.removeAllListeners?.("plotly_click"); e.on("plotly_click", ev => { const p = ev.points[0]; setAll({ [a]: p.x, [b]: p.y }); }); }
}
function setAll(values) { Object.assign(settings, values); state.study.factors.forEach((q, i) => { const s = $("#sl" + i); if (s) { s.value = settings[q.name]; $("#out" + i).textContent = f(settings[q.name]) + (q.unit ? " " + q.unit : ""); } }); refresh(); }
let ticket = 0, timer;
function refresh() {
  clearTimeout(timer);
  timer = setTimeout(guard(async () => {
    const mine = ++ticket, a = await api("predict", { settings });
    if (mine !== ticket) return;
    if ($("#pred")) $("#pred").innerHTML = nice(a.predictions.map(predCard).join(""));
    if ($("#intervals")) $("#intervals").innerHTML = a.predictions.map(x => `<tr><td>${esc(x.response)}</td><td>${fd(x.mean, x.digits)}${unit(x.unit)}</td>${inner(x)}<td>${x.low == null ? "" : `${fd(x.low, x.digits)} et ${fd(x.high, x.digits)}`}</td></tr>`).join("");
    await drawMap();
  }), 60);
}
AFTER.resultats = async () => {
  const figs = { pareto: report.effects.pareto, main: report.effects.main, observed: report.check.observed, residuals: report.check.residuals, sizes: sizesFigure(), henry: null };
  for (const e of $$("[data-plot]")) { const fig = e.dataset.plot === "henry" ? henry() : figs[e.dataset.plot]; if (fig) await draw(e, fig); else e.textContent = "Ce graphique demande plus d'essais que de termes dans le modèle."; }
  for (const e of $$("[data-pair]")) await draw(e, pairFigure(report.interactions[e.dataset.pair]));
  if ($("#pred") || $("#intervals") || $("#map")) refresh();
};
HTML.confirmer = async () => {
  await need();
  const S = state.study, kept = S.confirmation || {}, sim = S.needs.simulation, count = sim ? 1 : 3;
  return `<div class="pg"><div><h1>Confirmez avant de décider</h1><p class="lead">${sim ? "Le réglage conseillé vient d'un modèle simplifié de vos calculs. Lancez le vrai calcul à ce réglage, puis comparez." : "Le réglage conseillé vient d'un calcul. Réglez la machine ainsi, faites trois pièces, puis comparez-les à la prévision."}</p></div>
<div class="best">${S.factors.map(q => `<div><span>${esc(q.name)}</span><strong>${esc(f(best.settings[q.name]))}<small>${unit(q.unit)}</small></strong></div>`).join("")}</div>
<div id="verdict" role="status"></div>
${S.responses.map((r, i) => `<div class="item" style="grid-template-columns:minmax(0,1.4fr) repeat(${count},minmax(0,1fr))"><b>${esc(r.name)}${r.unit ? ` (${esc(r.unit)})` : ""}</b>${Array.from({ length: count }, (_, k) => `<label>${sim ? "Résultat du calcul" : `Pièce ${k + 1}`}<input ${NUM} data-c="${i}.${k}" autocomplete="off" value="${esc(exact(kept[r.name]?.[k]))}"></label>`).join("")}<p class="foot" id="check${i}"></p></div>`).join("")}
<div class="row end"><button data-go="rapport">${confirmed() ? "Créer le rapport" : "Passer au rapport sans confirmer"}</button><button class="go" id="confirm">Comparer à la prévision</button></div></div>`;
};
AFTER.confirmer = () => showChecks(state.study.confirmation || {});
/* Ce que disent les essais de confirmation, toutes mesures ensemble. */
function verdict(checks) {
  const seen = checks.filter(x => x.observed != null), wrong = seen.filter(x => x.confirmed === false), over = seen.filter(x => !x.within_limit), said = l => names(l.map(x => `« ${esc(x.response)} »`));
  if (!seen.length) return "";
  const sim = simulated();
  const [t, m, title, text] = wrong.length ? ["r", "✕", "Le réglage n'est pas confirmé", sim ? `L'écart est trop grand pour ${said(wrong)}. Le modèle est trop simple à cet endroit : ajoutez des calculs autour de ce réglage, ou vérifiez le maillage et les réglages transmis.` : `L'écart est trop grand pour ${said(wrong)}. N'appliquez pas ce réglage tel quel : vérifiez la mesure et ce qui a changé depuis les essais, comme la matière, l'outillage ou la température. Si l'écart revient, le modèle est trop simple et il faut des essais plus proches de ce réglage.`]
    : over.length ? ["o", "!", "La prévision est juste, mais une limite est dépassée", `Vérifiez ${said(over)} avant d'appliquer ce réglage.`]
    : seen.length < checks.length ? ["o", "~", "Confirmation incomplète", `Il reste à mesurer ${said(checks.filter(x => x.observed == null))}.`]
    : seen.some(x => x.confirmed == null) ? ["o", "~", "Comparaison à lire vous-même", sim ? "L'erreur du modèle n'est pas connue avec ce plan : jugez si l'écart ci-dessous est acceptable pour vous." : "Ce plan ne permet pas de calculer l'incertitude de la prévision."]
    : ["g", "✓", "Le réglage est confirmé", sim ? "Le calcul tombe là où le modèle l'attendait. Une pièce réelle reste à essayer avant la production." : "Les mesures tombent dans l'intervalle prévu."];
  return `<div class="conf ${t}"><i aria-hidden="true">${m}</i><div><b>${title}</b><p>${text}</p></div></div>`;
}
async function showChecks(values) {
  const a = await api("confirm", { values });
  state.undo = a.undo; state.study.confirmation = values; frame();
  if ($("#verdict")) $("#verdict").innerHTML = nice(verdict(a.checks));
  a.checks.forEach((x, i) => { const e = $("#check" + i); if (!e) return; const [t, m, h] = x.observed == null ? ["n", "", `Attendu autour de ${fd(x.mean, x.digits)}${unit(x.unit)}.${x.doubt ? " " + esc(x.doubt) : ""}`] : x.confirmed === false ? ["r", "✕", "Non confirmé."] : !x.within_limit ? ["o", "!", "La prévision est juste, mais la limite est dépassée."] : x.confirmed ? ["g", "✓", "Confirmé."] : ["n", "", "Comparaison sans intervalle."]; e.className = "foot"; e.innerHTML = nice(`${m ? `<b class="${t}" style="background:none">${m} ${h}</b>` : h} ${x.observed == null ? "" : `${simulated() ? "Résultat" : "Moyenne"} ${fd(x.observed, x.digits)}${unit(x.unit)}${x.low == null ? "" : `, ${simulated() ? "attendu" : "attendue"} entre ${fd(x.low, x.digits)} et ${fd(x.high, x.digits)}`}${x.mean ? `. Écart avec la prévision : ${share(Math.abs(x.observed / x.mean - 1))}` : ""}. ${esc(x.message)}`}`); });
}

/* Rapport ---------------------------------------------------------------- */
HTML.rapport = async () => {
  await need();
  const { questions } = await api("questions");
  return `<div class="pg"><div><h1>Partager les résultats</h1><p class="lead">Le rapport raconte toute l'étude : pourquoi, quels réglages, quel plan, les mesures, l'analyse et la conclusion.</p></div>
<fieldset><legend>Ce que le logiciel ne peut pas deviner</legend><p>Vos réponses sont ajoutées au rapport. Une question sans réponse n'y apparaît pas.</p><div class="two">${questions.map(q => `<label>${esc(q.text)}<textarea data-ctx="${q.id}" rows="2" maxlength="1000" placeholder="Exemple : ${esc(q.example)}">${esc(q.answer)}</textarea></label>`).join("")}</div></fieldset>
<div class="two"><div class="stack"><h2>Rapport PDF</h2><p>L'étude complète, à transmettre ou à archiver.${confirmed() ? "" : " Il précisera que le réglage conseillé n'est pas encore confirmé."}</p><div><button class="go" data-export="pdf">Créer le rapport PDF</button></div></div>
<div class="stack"><h2>Fichier Excel</h2><p>Les essais et leurs mesures, dans l'ordre de réalisation.</p><div><button data-export="excel">Créer le fichier Excel</button></div></div></div><p id="done" role="status"></p></div>`;
};

let saving = Promise.resolve();
const saveContext = () => saving = saving.catch(() => {}).then(async () => {
  const boxes = $$("[data-ctx]"); if (!boxes.length) return;
  const answers = Object.fromEntries(boxes.map(b => [b.dataset.ctx, b.value]));
  if (boxes.every(b => b.value.trim() === (state.study.context[b.dataset.ctx] ?? ""))) return;
  state = await api("context", { answers }); frame();
});

/* Actions ---------------------------------------------------------------- */
const CLICK = {
  go: b => go(b.dataset.go),
  lesson: async b => { lesson = +b.dataset.lesson; await render(true); main.focus({ preventScroll: true }); },
  new: async b => { adopt(await api("new", { kind: b.dataset.new })); resp = cur = chosen = 0; axes = advice = draft = null; view = b.dataset.new === "example" ? "resultats" : "decrire"; step = 0; tab = "resultat"; await render(true); },
  open: async b => { adopt(await api("open", { file: b.dataset.open })); resp = chosen = step = 0; tab = "resultat"; axes = advice = draft = null; view = state.complete ? "resultats" : state.study.runs.length ? "essais" : "decrire"; firstEmpty(); await render(true); },
  show: b => api("show", { target: b.dataset.show }),
  add: async b => { const k = b.dataset.add; draft[k].push(k === "factors" ? { name: "", unit: "", kind: "quantitative", low: null, high: null, levels: [], hard: false } : { name: "", unit: "", goal: "minimize", limit: null, target: null, tolerance: null, useful: null }); await render(); $(`[data-f="${k}.${draft[k].length - 1}.name"]`).focus(); },
  del: async b => { const [k, i] = b.dataset.del.split("."); draft[k].splice(+i, 1); await render(); },
  opt: async b => { chosen = +b.dataset.opt; await render(); $(`[data-opt="${chosen}"]`).focus(); },
  run: async b => { cur = +b.dataset.run; warned = null; await render(); },
  step: async b => { step = +b.dataset.step; tab = "resultat"; await render(true); },
  tab: async b => { tab = b.dataset.tab; await render(true); $(`[data-tab="${tab}"]`).focus(); },
  resp: async b => { resp = +b.dataset.resp; await render(); },
  chart: async b => { chart = b.dataset.chart; await render(); },
  export: async b => {
    b.disabled = true;
    try {
      await saveContext();
      const a = await api("export", { kind: b.dataset.export }), d = $("#done");
      if (d) d.innerHTML = nice(`« ${esc(a.name)} » est enregistré. <button class="link" data-show="export">Ouvrir le fichier</button> <button class="link" data-show="folder">Ouvrir le dossier</button>`); else { toast(`« ${a.name} » est enregistré dans vos documents.`); await api("show", { target: "export" }); }
    } finally { b.disabled = false; }
  },
};
const IDS = {
  undo: async () => { draft = null; adopt(await api("undo")); advice = null; cur = Math.min(cur, Math.max(0, state.study.runs.length - 1)); await render(); toast("Dernière action annulée."); },
  toplan: async () => { if (!await saveDescription()) return; if (state.missing.length) { await render(); const m = state.missing[0]; problem(m.text, m.field); return; } view = "plan"; await render(true); },
  choose: async () => { if (await change("choose", { position: chosen }, "Changer de plan")) { cur = 0; view = "essais"; await render(true); } },
  learn: async () => { learning = !learning; await render(); },
  import: () => $("#file").click(),
  skip: async () => {
    const values = $$("[data-v]").map(i => i.value), filled = values.filter(v => v.trim()).length;
    if (filled === values.length) return problem("Toutes les mesures sont remplies : utilisez « Enregistrer », ou videz celle qui manque.");
    if (!await ask(`L'analyse se fera sans ${filled ? "les mesures manquantes de cet essai" : "cet essai"}. Si vous pouvez le refaire, c'est toujours mieux.`, "Continuer sans")) return;
    await saveRun(values, true);
  },
  simplify: async () => { await change("simplify", { response: report.response, value: !report.simplified }); await render(); },
  reset: () => setAll(best.settings),
  confirm: async () => { const values = {}; for (const [i, r] of state.study.responses.entries()) values[r.name] = $$(`[data-c^="${i}."]`).map((e, k) => { const t = e.value; if (t.trim() && num(t) == null) { const e = new Error(`${r.name}, mesure ${k + 1} : « ${t} » n'est pas un nombre.`); e.shown = true; throw e; } return num(t); }); if (!Object.values(values).flat().some(v => v != null)) return toast("Saisissez au moins une mesure."); await showChecks(values); },
};
/* Un double-clic ne lance pas deux fois la même action. */
const acting = new WeakSet();
document.addEventListener("click", guard(async e => {
  const b = e.target.closest("button"); if (!b || b.disabled || b.closest("dialog")) return;
  const action = IDS[b.id] || CLICK[Object.keys(CLICK).find(k => b.dataset[k] != null)];
  if (!action || acting.has(b)) return;
  acting.add(b);
  try { await action(b); } finally { acting.delete(b); }
}));
document.addEventListener("input", e => {
  const d = e.target.dataset;
  if (d.f && e.target.type !== "checkbox") { setPath(d.f, e.target.value); e.target.classList.remove("bad"); }
  if (d.set != null && e.target.type === "range") { const q = state.study.factors[d.set], v = +(+e.target.value).toPrecision(8); settings[q.name] = v; $("#out" + d.set).textContent = f(v) + (q.unit ? " " + q.unit : ""); refresh(); }
});
document.addEventListener("change", guard(async e => {
  const t = e.target, d = t.dataset;
  if (d.ctx) await saveContext();
  else if (d.f) { if (t.type === "checkbox") setPath(d.f, t.checked); else if (t.tagName === "SELECT") await render(); }
  else if (d.need) { const needs = { ...state.study.needs, [d.need]: t.type === "checkbox" ? t.checked : t.value }; await change("describe", { description: { needs } }); advice = null; chosen = 0; await render(); }
  else if (d.set != null && t.tagName === "SELECT") { settings[state.study.factors[d.set].name] = t.value; refresh(); }
  else if (d.axis) { const i = +d.axis; if (axes[1 - i] === t.value) axes[1 - i] = axes[i]; axes[i] = t.value; await render(); }
  else if (t.id === "file" && t.files[0]) {
    const file = t.files[0], content = await new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result.split(",", 2)[1] || ""); r.onerror = no; r.readAsDataURL(file); }); t.value = "";
    const a = await api("import_preview", { name: file.name, content });
    if (!a.changes.length) return toast("Ce fichier n'apporte aucune mesure nouvelle.");
    const dlg = $("#ask");
    dlg.innerHTML = nice(`<form method="dialog"><h2>Importer ${a.changes.length} mesure${a.changes.length > 1 ? "s" : ""} ?</h2>${a.replaced ? `<p class="err">${a.replaced} mesure${a.replaced > 1 ? "s déjà saisies seront remplacées" : " déjà saisie sera remplacée"}.</p>` : ""}<div class="scroll" style="max-height:320px"><table><thead><tr><th>Essai</th><th>Mesure</th><th>Avant</th><th>Après</th></tr></thead><tbody>${a.changes.map(c => `<tr><td>${c.run}</td><td>${esc(c.name)}</td><td>${exact(c.before)}</td><td><b>${exact(c.after)}</b></td></tr>`).join("")}</tbody></table></div><div class="row"><button value="oui" class="go">Importer</button><button value="">Ne rien changer</button></div></form>`);
    dlg.returnValue = ""; dlg.showModal();
    await new Promise(ok => dlg.addEventListener("close", ok, { once: true }));
    if (dlg.returnValue === "oui") { adopt(await api("import_apply")); firstEmpty(); await render(); toast("Mesures importées."); }
  }
}));
document.addEventListener("submit", guard(async e => {
  if (e.target.id !== "run") return;
  e.preventDefault();
  const values = $$("[data-v]").map(i => i.value);
  const empty = values.findIndex(v => !v.trim());
  if (empty >= 0) { problem(`Essai ${cur + 1} : il manque la mesure « ${state.study.responses[empty].name} ».`); $(`[data-v="${empty}"]`).focus(); return; }
  await saveRun(values, false);
}));
/* Une mesure inhabituelle se confirme par un second clic, pas par un double-clic. */
let savingRun = false, warnedAt = 0;
async function saveRun(values, skipped) {
  if (savingRun) return;
  savingRun = true;
  try { await storeRun(cur, values, skipped); } finally { savingRun = false; }
}
async function storeRun(run, values, skipped) {
  const key = run + "|" + values.join("|");
  try {
    const a = await change("measure", { run, values, note: $("#note").value, confirmed: warned === key && Date.now() - warnedAt > 700, skipped });
    if (a.warning) { if (warned !== key) warnedAt = Date.now(); warned = key; problem(a.warning); return; }
  } catch (x) { problem(x.message); return; }
  warned = null;
  const next = state.study.runs.findIndex((r, i) => i > run && !full(r)), any = state.study.runs.findIndex(r => !full(r));
  if (next >= 0 || any >= 0) cur = next >= 0 ? next : any;
  await render(true);
  if (state.complete) toast("Tous les essais sont traités. Les résultats sont prêts.");
}
render(true);
