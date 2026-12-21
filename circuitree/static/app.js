// circuitree frontend: plain JS, no build step.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const S = { info: null, preset: null, selected: null, ablate: new Set(), atlas: null, atlasKind: "induction", inspect: null };
const vis = (t) => t.replace(/ /g, "␣").replace(/\n/g, "↵");
const esc = (t) => t.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

// ---------- API ----------
// Every request carries this visitor's model, so visitors don't switch each other's.
async function api(path, body) {
  const model = S.info && S.info.id;
  if (model && path !== "/api/model") {
    if (body) body = { ...body, model };
    else path += (path.includes("?") ? "&" : "?") + "model=" + encodeURIComponent(model);
  }
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const data = await res.json().catch(() => ({}));
  // Long analyses stream a few keep-alive spaces before the JSON, so errors can
  // arrive with a 200 status as {error, detail}.
  if (!res.ok || data.error) throw new Error(data.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : res.statusText);
  return data;
}
function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.style.display = "block";
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.style.display = "none"), 6000);
}
async function busy(form, fn) {
  const btn = $("button.send", form); btn.disabled = true; btn.classList.add("running");
  try { await fn(); } catch (e) { toast(e.message); } finally { btn.disabled = false; btn.classList.remove("running"); }
}
const formData = (f) => Object.fromEntries(new FormData(f).entries());

// ---------- tooltip ----------
const tip = document.createElement("div"); tip.id = "tip"; document.body.appendChild(tip);
function showTip(e, text) { tip.textContent = text; tip.style.display = "block"; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY + 12 + "px"; }
function hideTip() { tip.style.display = "none"; }

// ---------- color ----------
function color(v, max, diverging) {
  if (v == null || isNaN(v)) return "transparent";
  const a = Math.min(1, Math.abs(v) / (max || 1));
  // var() references keep colours live, so switching light/dark needs no re-render
  if (!diverging) return `rgba(var(--seq), ${Math.max(0.03, a).toFixed(3)})`;
  return `rgba(var(${v >= 0 ? "--pos" : "--neg"}), ${a.toFixed(3)})`;
}
const absMax = (M) => Math.max(1e-6, ...M.flat().map(Math.abs));
function legend(max, diverging, lo = "hurts answer", hi = "helps answer") {
  const bar = diverging
    ? `linear-gradient(90deg, rgb(var(--neg)), var(--panel-2), rgb(var(--pos)))`
    : `linear-gradient(90deg, var(--panel-2), rgb(var(--seq)))`;
  return diverging
    ? `<div class="legend">${(-max).toFixed(2)} <span class="muted">${lo}</span><div class="bar" style="background:${bar}"></div><span class="muted">${hi}</span> +${max.toFixed(2)}</div>`
    : `<div class="legend">0<div class="bar" style="background:${bar}"></div>${max.toFixed(2)}</div>`;
}

// ---------- heatmap ----------
// M: rows x cols. opts: rows, cols (labels), diverging, max, size, labelW, hcols, onClick(i,j), sel(i,j), tip(i,j,v), showVals
function heatmap(M, o = {}) {
  const nr = M.length, nc = M[0].length, size = o.size || 26, max = o.max ?? absMax(M);
  const el = document.createElement("div");
  el.className = "hm" + (o.showVals ? " show-vals" : "");
  el.style.gridTemplateColumns = `${o.labelW || 34}px repeat(${nc}, ${size}px)`;
  let html = `<div></div>`;
  for (let j = 0; j < nc; j++) html += `<div class="lab clab ${o.hcols ? "h" : ""}">${esc(o.cols ? o.cols[j] : String(j))}</div>`;
  for (let i = 0; i < nr; i++) {
    html += `<div class="lab">${esc(o.rows ? o.rows[i] : String(i))}</div>`;
    for (let j = 0; j < nc; j++) {
      const v = M[i][j];
      const cls = o.sel && o.sel(i, j) ? " sel" : "";
      const ins = o.inset && o.inset(i, j) ? " inset" : "";
      const hi = Math.abs(v) / max > 0.6 ? " hi" : "";
      html += `<div class="cell${cls}${ins}${hi}" data-i="${i}" data-j="${j}" style="background:${color(v, max, o.diverging)}">${Math.abs(v) >= 0.995 ? Math.round(v) : v.toFixed(1).replace(/^(-?)0\./, "$1.")}</div>`;
    }
  }
  el.innerHTML = html;
  el.addEventListener("mousemove", (e) => {
    const c = e.target.closest(".cell"); if (!c) return hideTip();
    const i = +c.dataset.i, j = +c.dataset.j, v = M[i][j];
    showTip(e, o.tip ? o.tip(i, j, v) : `${i}.${j}  ${v.toFixed(3)}`);
  });
  el.addEventListener("mouseleave", hideTip);
  if (o.onClick) el.addEventListener("click", (e) => { const c = e.target.closest(".cell"); if (c) o.onClick(+c.dataset.i, +c.dataset.j); });
  const wrap = document.createElement("div");
  wrap.appendChild(el);
  wrap.insertAdjacentHTML("beforeend", o.noLegend ? "" : legend(max, o.diverging, o.lo, o.hi));
  return wrap;
}
const headLabels = () => ({ rows: [...Array(S.info.n_layers)].map((_, i) => "L" + i), cols: [...Array(S.info.n_heads)].map((_, j) => String(j)), hcols: true });
const isSel = (i, j) => S.selected && S.selected[0] === i && S.selected[1] === j;
const headTip = (fmt) => (i, j, v) => `head ${i}.${j}\n${fmt}: ${v.toFixed(3)}\nclick to select`;

// ---------- selection ----------
function selectHead(l, h) {
  S.selected = [l, h];
  renderHeadCard();
  $$(".hm .cell.sel").forEach((c) => c.classList.remove("sel"));
  $$(`.hm.heads .cell[data-i="${l}"][data-j="${h}"]`).forEach((c) => c.classList.add("sel"));
  if (S.inspect) renderAttention();
}
function renderHeadCard() {
  const el = $("#head-card");
  if (!S.selected) { el.innerHTML = `<div class="muted">Click any head in a heatmap to select it.</div>`; return; }
  const [l, h] = S.selected;
  const rows = S.atlas ? [["Induction", "induction"], ["Prev token", "previous_token"], ["Duplicate", "duplicate_token"], ["BOS sink", "bos"]]
    .map(([n, k]) => `<tr><td>${n}</td><td>${S.atlas[k][l][h].toFixed(2)}</td></tr>`).join("") : "";
  const inSet = S.ablate.has(`${l}.${h}`);
  el.innerHTML = `<div class="muted">Selected head</div><div class="big">${l}.${h}</div>
    <table>${rows}</table>
    <button id="hc-view">View attention</button><button id="hc-abl" class="ghost">${inSet ? "Remove from" : "Add to"} ablation</button>`;
  $("#hc-view").onclick = () => { goTab("inspect"); if (!S.inspect) $("#inspect-form").requestSubmit(); };
  $("#hc-abl").onclick = () => { toggleAblate(l, h); renderHeadCard(); };
}

// ---------- tabs ----------
function goTab(name) {
  $$("#tabs > button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + name));
  if (name === "atlas") renderAtlas();
  fitAll();
  window.scrollTo({ top: 0 });
  if (name === "ablate") renderAblateGrid();
  // run the example automatically the first time a tab is opened
  const f = { inspect: "#inspect-form", attrib: "#attrib-form", patch: "#patch-form" }[name];
  const broken = S.preset && S.preset.issues.length && name !== "inspect";
  if (f && !$(f).dataset.ran && !broken) $(f).requestSubmit();
}
$$("#tabs > button").forEach((b) => (b.onclick = () => goTab(b.dataset.tab)));
$$("[data-go]").forEach((c) => (c.onclick = () => goTab(c.dataset.go)));
// Enter runs a composer; Shift+Enter adds a newline. Textareas grow with their content.
$$(".composer textarea").forEach((t) => {
  const fit = () => { t.style.height = "auto"; t.style.height = t.scrollHeight + "px"; };
  t.addEventListener("input", fit);
  t.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); t.form.requestSubmit(); } });
  t._fit = fit;
});
const fitAll = () => requestAnimationFrame(() => $$(".composer textarea").forEach((t) => t._fit && t._fit()));

// ---------- presets ----------
function applyPreset(p) {
  S.preset = p;
  $("#preset-blurb").innerHTML = `<b>Example: ${esc(p.name)}.</b> ${esc(p.blurb)}`;
  renderHero();
  const w = $("#patch-warn");
  w.classList.toggle("on", p.issues.length > 0);
  w.innerHTML = p.issues.length ? `<b>This example doesn't fit ${esc(S.info.label)}'s tokenizer:</b> ${p.issues.map(esc).join(" ")} Edit the prompts or answers below so they work.` : "";
  const set = (form, vals) => { for (const [k, v] of Object.entries(vals)) form.elements[k].value = v; delete form.dataset.ran; };
  set($("#inspect-form"), { prompt: p.clean });
  set($("#attrib-form"), { prompt: p.clean, answer: p.answer, wrong: p.wrong });
  set($("#patch-form"), { clean: p.clean, corrupted: p.corrupted, answer: p.answer, wrong: p.wrong });
  set($("#ablate-form"), { prompt: p.clean, answer: p.answer, wrong: p.wrong });
  ["#inspect-out", "#attrib-out", "#patch-out", "#ablate-out"].forEach((s) => ($(s).innerHTML = ""));
  S.inspect = null;
  fitAll();
  const active = $("#tabs > button.active").dataset.tab;
  goTab(active);
}

// ---------- atlas ----------
const ATLAS_DESC = {
  induction: "Average attention from a token in the second copy to the token that followed its earlier occurrence. High = induction head: “last time X was followed by Y, so attend to Y.” Usually needs a previous-token head in an earlier layer to work.",
  previous_token: "Average attention to the immediately preceding token. These heads let a position know what came just before it, a building block for induction.",
  duplicate_token: "Average attention from a token to its earlier identical copy. Useful for noticing repetition, e.g. a name mentioned twice (S-inhibition in IOI builds on this).",
  bos: "Average attention to the first token. Heads park attention here when they have nothing useful to do, so a high score often means ‘inactive on this input’.",
};
async function renderAtlas() {
  if (!S.atlas) { try { S.atlas = await api("/api/atlas"); renderHeadCard(); } catch (e) { return toast(e.message); } }
  const k = S.atlasKind, M = S.atlas[k];
  $("#atlas-desc").textContent = ATLAS_DESC[k];
  const hm = heatmap(M, { ...headLabels(), max: 1, size: 34, sel: isSel, onClick: selectHead, tip: headTip(k.replace("_", " ")), showVals: true });
  hm.firstChild.classList.add("heads");
  const top = M.flatMap((r, i) => r.map((v, j) => [v, i, j])).sort((a, b) => b[0] - a[0]).slice(0, 8);
  const el = $("#atlas-map"); el.className = ""; el.innerHTML = "";
  const split = document.createElement("div"); split.className = "split";
  const left = document.createElement("div"); left.appendChild(hm);
  const right = document.createElement("div");
  right.innerHTML = `<h3>Top heads</h3><div class="chips">${top.map(([v, i, j]) => `<span class="chip" data-l="${i}" data-h="${j}" style="text-decoration:none">${i}.${j} · ${v.toFixed(2)}</span>`).join("")}</div>`;
  $$(".chip", right).forEach((c) => (c.onclick = () => selectHead(+c.dataset.l, +c.dataset.h)));
  split.append(left, right); el.appendChild(split);
}
$$("#atlas-kind button").forEach((b) => (b.onclick = () => {
  $$("#atlas-kind button").forEach((x) => x.classList.toggle("active", x === b));
  S.atlasKind = b.dataset.k; renderAtlas();
}));

// ---------- inspect ----------
function predsHTML(top) {
  return `<div class="preds">${top.map((t) => `<span class="tok">${esc(vis(t.token))}</span><div class="barwrap"><div style="width:${(t.prob * 100).toFixed(1)}%"></div></div><span class="muted">${(t.prob * 100).toFixed(1)}%</span>`).join("")}</div>`;
}
$("#inspect-form").onsubmit = (e) => {
  e.preventDefault(); const f = e.target; f.dataset.ran = 1;
  busy(f, async () => {
    S.inspect = await api("/api/inspect", formData(f));
    const d = S.inspect;
    if (!S.selected) S.selected = [Math.floor(S.info.n_layers / 2), 0];
    $("#inspect-out").innerHTML = `
      <div class="split">
        <div class="panel"><h2>Next-token prediction</h2>${predsHTML(d.top)}</div>
        <div class="panel"><h2>Tokens</h2><p class="explain">GPT-2 sees ${d.tokens.length} tokens (the first is a start-of-text marker). ␣ marks a space.</p>
          <div class="tokens">${d.tokens.map((t) => `<span class="tok">${esc(vis(t))}</span>`).join("")}</div></div>
      </div>
      <div class="panel" id="attn-panel"></div>
      <div class="panel"><h2>Logit lens</h2><p class="explain">Each row decodes the residual stream after that layer as if it were the model's output. Watch where the final answer (last column) first appears. Cell shade = probability.</p><div class="scroll" id="lens"></div></div>`;
    renderAttention(); renderLens(); renderHeadCard();
  });
};
function renderAttention() {
  const d = S.inspect, p = $("#attn-panel"); if (!d || !p) return;
  const [l, h] = S.selected || [0, 0];
  const opts = (n, cur) => [...Array(n)].map((_, i) => `<option ${i === cur ? "selected" : ""}>${i}</option>`).join("");
  const q = Math.min(S.attnQuery ?? d.tokens.length - 1, d.tokens.length - 1);
  p.innerHTML = `<h2>Attention pattern · head ${l}.${h}</h2>
    <p class="explain">Rows are the token doing the looking (query), columns are where it looks (key). Hover a token below to see where it attends from there.</p>
    <div class="row">Layer <select id="al">${opts(S.info.n_layers, l)}</select> Head <select id="ah">${opts(S.info.n_heads, h)}</select></div>
    <div class="tokens" id="attn-strip"></div>
    <div class="scroll" id="attn-hm"></div>`;
  $("#al").onchange = $("#ah").onchange = () => selectHead(+$("#al").value, +$("#ah").value);
  const A = d.attention[l][h];
  const labels = d.tokens.map(vis);
  $("#attn-hm").appendChild(heatmap(A, { rows: labels, cols: labels, max: 1, size: Math.max(14, Math.min(26, 560 / labels.length)), labelW: 110, noLegend: false,
    tip: (i, j, v) => `${labels[i]} → ${labels[j]}\n${(v * 100).toFixed(1)}%`, onClick: (i) => { S.attnQuery = i; strip(i); } }));
  const strip = (qi) => {
    $("#attn-strip").innerHTML = d.tokens.map((t, j) => `<span class="tok ${j === qi ? "q" : ""}" data-j="${j}" style="background:${j <= qi ? color(A[qi][j], 1, false) : "transparent"}">${esc(vis(t))}</span>`).join("");
    $$("#attn-strip .tok").forEach((s) => (s.onmouseenter = () => { S.attnQuery = +s.dataset.j; strip(+s.dataset.j); }));
  };
  strip(q);
}
function renderLens() {
  const d = S.inspect;
  let html = `<table class="lens"><tr><th></th>${d.tokens.map((t) => `<th>${esc(vis(t))}</th>`).join("")}</tr>`;
  d.logit_lens.forEach((row, i) => {
    html += `<tr><th>${d.lens_labels[i]}</th>${row.map((c) => `<td title="${esc(vis(c.token))} ${(c.prob * 100).toFixed(1)}%" style="background:${color(c.prob, 1, false)}">${esc(vis(c.token))}</td>`).join("")}</tr>`;
  });
  $("#lens").innerHTML = html + "</table>";
}

// ---------- attribution ----------
$("#attrib-form").onsubmit = (e) => {
  e.preventDefault(); const f = e.target; f.dataset.ran = 1;
  busy(f, async () => {
    const fd = formData(f), d = await api("/api/attribution", fd);
    const out = $("#attrib-out");
    out.innerHTML = `
      <div class="panel"><span class="stat"><b>${d.logit_diff}</b><span>logit diff (${esc(vis(fd.answer))} − ${esc(vis(fd.wrong))})</span></span></div>
      <div class="split">
        <div class="panel"><h2>Direct logit attribution</h2><p class="explain">How much each head's output, read straight through the unembedding, pushes ${esc(vis(fd.answer))} over ${esc(vis(fd.wrong))} at the last position. Misses effects that go through later layers.</p><div id="dla"></div></div>
        <div class="panel"><h2>Knockout effect</h2><p class="explain">Change in logit diff when the head is zeroed. Red = removing it hurts, so the head mattered (directly or indirectly). Blue = the model does better without it.</p><div id="ko"></div></div>
      </div>
      <div class="panel"><h2>MLP layers (direct effect)</h2><p class="explain">The same attribution for each layer's MLP. Large values often point to stored facts.</p><div id="mlp"></div></div>`;
    const dla = heatmap(d.dla_heads, { ...headLabels(), diverging: true, sel: isSel, onClick: selectHead, tip: headTip("direct effect") });
    const ko = heatmap(d.knockout, { ...headLabels(), diverging: true, sel: isSel, onClick: selectHead, tip: headTip("Δ logit diff"), lo: "knockout hurts", hi: "knockout helps" });
    dla.firstChild.classList.add("heads"); ko.firstChild.classList.add("heads");
    $("#dla").appendChild(dla); $("#ko").appendChild(ko);
    $("#mlp").appendChild(heatmap([d.dla_mlp], { rows: ["MLP"], cols: d.dla_mlp.map((_, i) => "L" + i), hcols: true, diverging: true, size: 40, tip: (i, j, v) => `MLP ${j}: ${v.toFixed(3)}` }));
  });
};

// ---------- patching ----------
$("#patch-form").onsubmit = (e) => {
  e.preventDefault(); const f = e.target; f.dataset.ran = 1;
  busy(f, async () => {
    const d = await api("/api/patch", formData(f));
    const out = $("#patch-out");
    const differ = d.clean_tokens.map((t, i) => t !== d.corrupted_tokens[i]);
    const cols = d.clean_tokens.map((t, i) => (differ[i] ? `${vis(t)} / ${vis(d.corrupted_tokens[i])}` : vis(t)));
    out.innerHTML = `
      <div class="panel"><span class="stat"><b>${d.clean_diff}</b><span>clean logit diff</span></span><span class="stat"><b>${d.corrupted_diff}</b><span>corrupted logit diff</span></span>
        <p class="explain" style="margin-top:10px">Score 1 = patching this component alone fully restores the clean behaviour. 0 = no effect. Negative = it pushes the other way.</p></div>
      <div class="panel"><h2>Residual stream: where does the information live?</h2><p class="explain">Patch the whole residual stream at one layer and position. Outlined columns are where the prompts differ. Follow the bright band: it shows the information moving from that token to the last position as layers go by.</p><div class="scroll" id="presid"></div></div>
      <div class="panel"><h2>Attention heads: who moves it?</h2><p class="explain">Patch one head's output at every position.</p><div id="pheads"></div></div>`;
    $("#presid").appendChild(heatmap(d.resid, { rows: d.resid.map((_, i) => "L" + i), cols, diverging: true, max: 1, size: Math.max(20, Math.min(34, 700 / cols.length)), inset: (i, j) => differ[j], lo: "", hi: "restores clean", tip: (i, j, v) => `layer ${i}, ${cols[j]}\nrestored: ${v.toFixed(3)}` }));
    const hh = heatmap(d.heads, { ...headLabels(), diverging: true, sel: isSel, onClick: selectHead, max: Math.max(0.2, absMax(d.heads)), tip: headTip("restored"), lo: "", hi: "restores clean" });
    hh.firstChild.classList.add("heads"); $("#pheads").appendChild(hh);
  });
};

// ---------- ablation ----------
function toggleAblate(l, h) {
  const k = `${l}.${h}`; S.ablate.has(k) ? S.ablate.delete(k) : S.ablate.add(k);
  renderAblateGrid();
}
function renderAblateGrid() {
  if (!S.info) return;
  const L = S.info.n_layers, H = S.info.n_heads;
  const base = S.atlas ? S.atlas.induction : [...Array(L)].map(() => Array(H).fill(0));
  const M = base.map((r, i) => r.map((v, j) => (S.ablate.has(`${i}.${j}`) ? 1 : 0)));
  const g = $("#ablate-grid"); g.innerHTML = "";
  const hm = heatmap(M, { ...headLabels(), max: 1, size: 26, noLegend: true, sel: isSel, onClick: (i, j) => { toggleAblate(i, j); selectHead(i, j); }, tip: (i, j) => `head ${i}.${j}\nclick to ${S.ablate.has(`${i}.${j}`) ? "remove" : "add"}` });
  hm.firstChild.classList.add("heads"); g.appendChild(hm);
  $("#ablate-set").innerHTML = S.ablate.size ? [...S.ablate].map((k) => `<span class="chip" data-k="${k}">${k}</span>`).join("") : `<span class="muted">No heads selected</span>`;
  $$("#ablate-set .chip").forEach((c) => (c.onclick = () => { const [l, h] = c.dataset.k.split(".").map(Number); toggleAblate(l, h); }));
}
$("#ablate-clear").onclick = () => { S.ablate.clear(); renderAblateGrid(); };
$("#ablate-form").onsubmit = (e) => {
  e.preventDefault(); const f = e.target;
  busy(f, async () => {
    const fd = formData(f);
    const body = { prompt: fd.prompt, mode: fd.mode, heads: [...S.ablate].map((k) => k.split(".").map(Number)), answer: fd.answer || null, wrong: fd.wrong || null };
    const d = await api("/api/ablate", body);
    const diff = d.diff_before != null
      ? `<div class="panel"><span class="stat"><b>${d.diff_before}</b><span>logit diff before</span></span><span class="stat"><b>${d.diff_after}</b><span>after ablating ${S.ablate.size} head${S.ablate.size === 1 ? "" : "s"}</span></span></div>` : "";
    $("#ablate-out").innerHTML = `${diff}<div class="split"><div class="panel"><h2>Before</h2>${predsHTML(d.before)}</div><div class="panel"><h2>After</h2>${predsHTML(d.after)}</div></div>`;
  });
};

// ---------- model ----------
function setInfo(d) {
  S.info = { ...d.model, models: d.models, presets: d.presets };
  const m = S.info;
  $("#modelinfo").textContent = `${m.n_layers} layers × ${m.n_heads} heads`;
  $("#model-note").innerHTML = `<b>${esc(m.label)}.</b> ${esc(m.note)}`;
  $("#guide-model").innerHTML = `${esc(m.label)} has <b>${m.n_layers} layers</b>, each with <b>${m.n_heads} attention heads</b> and one MLP.`;
  $("#model").innerHTML = m.models.map((x) => `<option value="${x.id}" ${x.id === m.id ? "selected" : ""}>${esc(x.label)} (${x.params})</option>`).join("");
  const psel = $("#preset"), cur = psel.value || "0";
  psel.innerHTML = m.presets.map((p, i) => `<option value="${i}">${p.issues.length ? "⚠ " : ""}${esc(p.name)}</option>`).join("");
  psel.value = cur;
}
function overlay(msg) { $("#overlay").classList.toggle("on", !!msg); $("#overlay-msg").textContent = msg || ""; }
async function switchModel(id) {
  const label = S.info.models.find((m) => m.id === id).label;
  overlay(`Loading ${label}… (the first time, this downloads the weights)`);
  try {
    setInfo(await api("/api/model", { id }));
    localStorage.setItem("circuitree-model", id);
    S.atlas = null; S.selected = null; S.inspect = null; S.ablate.clear();
    applyPreset(S.info.presets[+$("#preset").value]);
    renderHeadCard();
    api("/api/atlas").then((a) => { S.atlas = a; renderHeadCard(); renderHero(); if ($("#tab-atlas").classList.contains("active")) renderAtlas(); }).catch(() => {});
  } catch (e) { toast(e.message); $("#model").value = S.info.id; }
  finally { overlay(null); }
}

// ---------- boot ----------
(async function boot() {
  const saved = localStorage.getItem("circuitree-model");
  try { setInfo(await api("/api/info" + (saved ? "?model=" + encodeURIComponent(saved) : ""))); }
  catch (e) {
    localStorage.removeItem("circuitree-model");
    try { setInfo(await api("/api/info")); } catch (e2) { return toast("Could not reach the server: " + e2.message); }
  }
  $("#model").onchange = () => switchModel($("#model").value);
  $("#preset").onchange = () => applyPreset(S.info.presets[+$("#preset").value]);
  applyPreset(S.info.presets[0]);
  renderHeadCard();
  api("/api/atlas").then((a) => { S.atlas = a; renderHeadCard(); renderHero(); }).catch(() => {});
})();

// ---------- start page ----------
const topHeads = (M, k = 3) => M.flatMap((r, i) => r.map((v, j) => [v, i, j])).sort((a, b) => b[0] - a[0]).slice(0, k);
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

function renderHero() {
  if (!S.info) return;
  heroAtlas();
}

function heroAtlas() {
  const el = $("#hero-atlas"); if (!el) return;
  $("#plot-model").textContent = S.info.label;
  if (!S.atlas) { el.innerHTML = `<div class="loading">Scoring heads…</div>`; return; }
  const M = S.atlas.induction, H = S.info.n_heads;
  const size = Math.max(10, Math.min(30, Math.floor((el.clientWidth - 40) / H) - 2));
  el.innerHTML = "";
  const hm = heatmap(M, { ...headLabels(), max: 1, size, sel: isSel, tip: headTip("induction"),
    onClick: (i, j) => { selectHead(i, j); S.atlasKind = "induction"; } });
  hm.firstChild.classList.add("heads");
  el.appendChild(hm);
  const top = topHeads(M);
  $("#hero-atlas-cap").innerHTML = `Each square is one head. Bright squares are <b>induction heads</b>, which copy what followed an earlier occurrence of the current token. In ${esc(S.info.label)} the strongest are ${top.map(([, i, j]) => `<b>${i}.${j}</b>`).join(", ")}.`;
}


// light / dark
function syncModeButton() {
  const dark = document.documentElement.dataset.mode === "dark";
  $("#mode").setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
}
$("#mode").onclick = () => {
  const next = document.documentElement.dataset.mode === "dark" ? "light" : "dark";
  document.documentElement.dataset.mode = next;
  localStorage.setItem("circuitree-mode", next);
  syncModeButton();
};
syncModeButton();

// context bar: one line each, click to expand
$$(".context p").forEach((p) => (p.onclick = () => p.classList.toggle("open")));
