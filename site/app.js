"use strict";
const NS = "http://www.w3.org/2000/svg";
const KIND = { width: "--width", head: "--head", heads: "--head", depth: "--depth", n: "--width", h: "--head", l: "--depth" };
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const C = {};
const $ = id => document.getElementById(id);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const log10 = Math.log10;
const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const sup = n => String(n).split("").map(d => SUP[+d] ?? d).join("");
const fmtTok = t => t >= 1e9 ? (t / 1e9).toFixed(t >= 1e10 ? 0 : 2) + "B" : t >= 1e6 ? (t / 1e6).toFixed(0) + "M" : t >= 1e3 ? (t / 1e3).toFixed(0) + "k" : String(t);
const fmtF = c => { const e = Math.floor(log10(c)); return (c / 10 ** e).toFixed(1) + "×10" + sup(e); };
const fmtP = p => (p / 1e6).toFixed(1) + "M";
const kindName = k => ({ width: "width", depth: "depth", head: "head", heads: "head" })[k] || k;

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function h(tag, attrs = {}, html = "") {
  const e = document.createElement(tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  e.innerHTML = html;
  return e;
}
const esc = s => String(s).replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);

// ---------- tooltip ----------
const tip = $("tip");
function showTip(html, x, y) {
  tip.innerHTML = html; tip.style.opacity = 1;
  const r = tip.getBoundingClientRect();
  tip.style.left = clamp(x + 14, 8, innerWidth - r.width - 8) + "px";
  tip.style.top = clamp(y + 14, 8, innerHeight - r.height - 8) + "px";
}
const hideTip = () => { tip.style.opacity = 0; };

// ---------- scales & axes ----------
function scale(d0, d1, r0, r1, log) {
  const f = log ? log10 : x => x;
  const a = f(d0), b = f(d1);
  const s = x => r0 + (f(x) - a) / (b - a) * (r1 - r0);
  s.inv = p => { const v = a + (p - r0) / (r1 - r0) * (b - a); return log ? 10 ** v : v; };
  s.d = [d0, d1]; s.r = [r0, r1]; s.log = log;
  return s;
}
function frame(container, m = { l: 48, r: 24, t: 12, b: 30 }) {
  container.innerHTML = "";
  const W = container.clientWidth, H = container.clientHeight;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, container);
  return { svg, W, H, m, x0: m.l, x1: W - m.r, y0: H - m.b, y1: m.t };
}
function logTicks(d0, d1) { const out = []; for (let e = Math.ceil(log10(d0)); e <= log10(d1); e++) out.push(10 ** e); return out; }
function axes(f, x, y, { xt, yt, xf, yf, ylab }) {
  const g = el("g", { class: "axis" }, f.svg);
  for (const v of yt) {
    const py = y(v);
    el("line", { x1: f.x0, x2: f.x1, y1: py, y2: py, class: "gridl" }, g);
    el("text", { x: f.x0 - 8, y: py + 4, "text-anchor": "end" }, g).textContent = yf(v);
  }
  for (const v of xt) {
    const px = x(v);
    el("line", { x1: px, x2: px, y1: f.y0, y2: f.y0 + 4 }, g);
    el("text", { x: px, y: f.y0 + 18, "text-anchor": "middle" }, g).textContent = xf(v);
  }
  el("line", { x1: f.x0, x2: f.x1, y1: f.y0, y2: f.y0 }, g);
  if (ylab) el("text", { x: f.x0 - 8, y: f.y1 - 2, "text-anchor": "end" }, g).textContent = "";
  return g;
}
const pathD = pts => pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join("");
function interp(curve, key, xv, xkey) {  // curve sorted by xkey
  if (!curve.length || xv < curve[0][xkey] || xv > curve[curve.length - 1][xkey]) return null;
  let i = curve.findIndex(r => r[xkey] >= xv);
  if (i <= 0) return curve[0][key];
  const a = curve[i - 1], b = curve[i], w = (log10(xv) - log10(a[xkey])) / (log10(b[xkey]) - log10(a[xkey]) || 1);
  return a[key] + w * (b[key] - a[key]);
}
function firstReach(curve, L) {  // compute at which val first <= L (interpolated)
  for (let i = 1; i < curve.length; i++) if (curve[i].val <= L) {
    const a = curve[i - 1], b = curve[i], w = (a.val - L) / (a.val - b.val || 1);
    return 10 ** (log10(a.c) + w * (log10(b.c) - log10(a.c)));
  }
  return null;
}

// =================================================================
let D;
fetch("data.json").then(r => r.json()).then(d => { D = d; init(); });

function init() {
  const shot = new URLSearchParams(location.search).get("shot");  // ?shot=<section id>: render one section alone (post stills)
  if (shot) { document.body.classList.add("shot"); document.querySelectorAll("header, footer, main > section").forEach(e => { if (e.id !== shot) e.style.display = "none"; }); }
  for (const k of ["width", "head", "depth", "grown", "static", "tiny", "text", "text-2", "text-3", "line", "line-2", "bg", "panel"]) C[k] = css("--" + k);
  const g = D.grown;
  g.curve = g.curve.filter(r => r.c > 0);
  g.births.sort((a, b) => a.t - b.t);
  stats();
  growth();
  gridView();
  topoView();
  belief();
  choices();
  lossChart();
  benchChart();
  shapeChart();
  kinds();
  samples();
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { belief(); choices(); lossChart(); benchChart(); shapeChart(); kinds(); }, 150); });
}

function stats() {
  const g = D.grown, last = g.curve[g.curve.length - 1];
  const items = [
    ["1 → " + g.final.length, "layers, added one at a time"],
    [Math.round(g.curve[0].p / 1e6) + " → " + Math.round(last.p / 1e6) + "<small>M</small>", "parameters"],
    [g.births.length.toLocaleString("en"), "birth certificates"],
    [g.events.length, "growth decisions, none hand-scheduled"],
  ];
  $("stats").innerHTML = items.map(([v, k]) => `<div class="stat"><div class="v">${v}</div><div class="k">${k}</div></div>`).join("");
  $("n-births").textContent = g.births.length.toLocaleString("en");
}

// =================================================================
// growth timeline, shared by both animations
const CAP_H = 8, CAP_CELLS = 256;  // pre-allocated caps: 8 heads, 2048 neurons = 256 cells of 8
let GW;
function growth() {
  const g = D.grown, T_END = g.curve[g.curve.length - 1].t, T_LO = 5e6;
  const layerBirth = {}; g.births.filter(b => b.k === "l").forEach(b => layerBirth[b.l] = b.t);
  const byLayer = {};
  for (const b of g.births) { const L = (byLayer[b.l] ||= { n: [], h: [] }); if (b.k === "n") L.n.push(b); else if (b.k === "h") L.h.push(b); }
  for (const L of Object.values(byLayer)) { L.n.sort((a, b) => a.s - b.s); L.h.sort((a, b) => a.s - b.s); }
  GW = {
    T_END, layerBirth,
    tOf: f => f <= 0 ? 0 : 10 ** (log10(T_LO) + f * (log10(T_END) - log10(T_LO))),
    fOf: t => t <= T_LO ? 0 : (log10(t) - log10(T_LO)) / (log10(T_END) - log10(T_LO)),
    layersAt: T => g.order.filter(l => (layerBirth[l] ?? 0) <= T),
    unit: l => byLayer[l] || { n: [], h: [] },
    row: T => { let r = g.curve[0]; for (const x of g.curve) { if (x.t <= T) r = x; else break; } return r; },
  };
}
function hudText(T) {
  const r = GW.row(Math.max(T, 1)), n = GW.layersAt(T).length, p = T <= 0 ? D.grown.curve[0].p : r.p;
  return `<b>${fmtTok(T)}</b> tokens seen<br>${n} layer${n > 1 ? "s" : ""} · ${fmtP(p)} params<br>` +
    (T > 0 ? `val loss <b>${r.val.toFixed(3)}</b> · ctx ${r.ctx} · batch ${r.bs / 1024}k` : "the seed");
}

// a timeline with its own play button; it plays while its section is on screen, unless the reader paused it
function player(id, view) {
  const g = D.grown, root = $(id);
  root.innerHTML = `<button class="btn mono" aria-label="Play">▶</button>
    <div class="track"><svg aria-hidden="true"></svg><input type="range" min="0" max="1000" value="0" aria-label="Training progress"></div>
    <div class="tlabel mono"></div>`;
  const btn = root.querySelector("button"), scrub = root.querySelector("input"), tsvg = root.querySelector("svg"), lab = root.querySelector(".tlabel");
  const urlT = new URLSearchParams(location.search).get("t");  // ?t=<tokens> freezes a frame (post stills)
  let f = urlT != null ? GW.fOf(+urlT) : 0, playing = false, held = urlT != null, hold = 0, lastTs = 0, visible = true;
  const recency = tb => { const T = GW.tOf(f); return T <= 0 ? 1 : clamp(1 - (log10(T + 1) - log10(tb + 1)) / 0.22, 0, 1); };
  const setPlaying = p => { playing = p; btn.textContent = p ? "❚❚" : "▶"; btn.setAttribute("aria-label", p ? "Pause" : "Play"); };
  scrub.value = Math.round(f * 1000);
  scrub.addEventListener("input", () => { f = scrub.value / 1000; held = true; setPlaying(false); });
  scrub.addEventListener("keydown", e => { if (e.key === " ") { e.preventDefault(); btn.click(); } });
  btn.addEventListener("click", () => { if (f >= 1) f = 0; held = playing; setPlaying(!playing); });
  new IntersectionObserver(es => { visible = es[0].isIntersecting; setPlaying(visible && !held); }, { threshold: 0.35 }).observe(root.parentElement);
  function track() {
    const w = tsvg.clientWidth, hh = tsvg.clientHeight, y = hh / 2, T = GW.tOf(f);
    tsvg.innerHTML = ""; tsvg.setAttribute("viewBox", `0 0 ${w} ${hh}`);
    el("line", { x1: 0, x2: w, y1: y, y2: y, stroke: C.line, "stroke-width": 2, "stroke-linecap": "round" }, tsvg);
    el("line", { x1: 0, x2: Math.max(0.01, f * w), y1: y, y2: y, stroke: C.grown, "stroke-width": 2, "stroke-linecap": "round" }, tsvg);
    for (const e of g.events) {
      const x = GW.fOf(e.t) * w;
      el("line", { x1: x, x2: x, y1: y - 7, y2: y + 7, stroke: C[kindName(e.kind)], "stroke-width": 2, "stroke-linecap": "round", opacity: e.t <= T ? 1 : 0.3 }, tsvg);
    }
    for (const t of [1e7, 1e8, 1e9]) el("text", { x: GW.fOf(t) * w, y: hh, "text-anchor": "middle", class: "lab", "font-size": 9 }, tsvg).textContent = fmtTok(t);
    el("circle", { cx: f * w, cy: y, r: 6, fill: C.text, stroke: C.grown, "stroke-width": 3 }, tsvg);
  }
  let first = true;
  function tick(ts) {
    const dt = Math.min(64, ts - lastTs || 16); lastTs = ts;
    if (playing) {
      if (f >= 1) { hold += dt; if (hold > 2600) { f = 0; hold = 0; } } else f = Math.min(1, f + dt / 26000);
      scrub.value = Math.round(f * 1000);
    }
    if (visible || first) {
      const T = GW.tOf(f);
      lab.textContent = `${fmtTok(T)} / ${fmtTok(GW.T_END)} tokens`;
      track(); view.frame(T, dt, recency); first = false;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

function fitCanvas(cv) {
  const s = { dpr: 1, W: 0, H: 0 };
  const fit = () => { s.dpr = devicePixelRatio || 1; s.W = cv.clientWidth; s.H = cv.clientHeight; cv.width = s.W * s.dpr; cv.height = s.H * s.dpr; };
  fit(); new ResizeObserver(fit).observe(cv);
  return s;
}

// =================================================================
// 01 grid view: one column per layer, heads on top, one cell per 8 neurons
function gridView() {
  const g = D.grown, cv = $("arch"), ctx = cv.getContext("2d"), S = fitCanvas(cv), xPos = {};
  let hover = null, lastT = 0, lastEvent;
  function layout(T) {
    const { W, H } = S, layers = GW.layersAt(T);
    const n = layers.length, pad = 64, gapF = 0.38;
    const colW = Math.min(52, (W - pad * 2) / (n + (n - 1) * gapF));
    const gap = colW * gapF, total = n * colW + (n - 1) * gap, x0 = (W - total) / 2;
    const headS = colW / 4, headH = headS * 2;  // 8 head slots as 2 rows of 4
    const maxH = H - 110 - headH;
    // the grid width (cells per row) that gives the biggest square cells in the space there is
    const cols = [2, 4, 8].reduce((a, b) => Math.min(colW / b, maxH / (CAP_CELLS / b)) > Math.min(colW / a, maxH / (CAP_CELLS / a)) ? b : a);
    const cell = Math.min(colW / cols, maxH / (CAP_CELLS / cols)), gridH = cell * (CAP_CELLS / cols);
    const gx = (colW - cell * cols) / 2, top = (H - (gridH + headH + 14)) / 2 + 30;
    return { T, layers, colW, gap, x0, cell, cols, gridH, gx, headS, headH, top };
  }
  function frame(T, dt, recency) {
    lastT = T;
    $("hud").innerHTML = hudText(T);
    const ev = [...g.events].reverse().find(e => e.t <= T) || null;
    if (ev !== lastEvent) { lastEvent = ev; cert(ev); }
    const Lo = layout(T), { dpr, W, H } = S;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
    Lo.layers.forEach((l, i) => { const t = Lo.x0 + i * (Lo.colW + Lo.gap); xPos[l] = xPos[l] == null ? t : xPos[l] + (t - xPos[l]) * Math.min(1, dt / 120); });
    for (const l of Lo.layers) {
      const x = xPos[l], L = GW.unit(l), lb = GW.layerBirth[l] ?? 0, rl = recency(lb);
      const yH = Lo.top, yG = Lo.top + Lo.headH + 10;
      ctx.strokeStyle = C.line; ctx.lineWidth = 1;
      roundRect(ctx, x - 4, yH - 4, Lo.colW + 8, Lo.gridH + Lo.headH + 18, 6); ctx.stroke();
      const heads = L.h.filter(b => b.t <= T);
      for (let k = 0; k < CAP_H; k++) {
        const hx = x + (k % 4) * Lo.headS + 1, hy = yH + Math.floor(k / 4) * Lo.headS + 1, s = Math.max(1, Lo.headS - 2), b = heads[k];
        if (b) { const r = recency(b.t); ctx.fillStyle = mix(C.head, "#ffffff", r * 0.55); ctx.globalAlpha = 0.55 + 0.45 * r; ctx.fillRect(hx, hy, s, s); ctx.globalAlpha = 1; }
        else { ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(hx + 0.5, hy + 0.5, Math.max(1, s - 1), Math.max(1, s - 1)); }
      }
      const ns = L.n.filter(b => b.t <= T), c = Lo.cell, s = Math.max(1, c - 1);
      const at = k => [x + Lo.gx + (k % Lo.cols) * c, yG + Lo.gridH - (Math.floor(k / Lo.cols) + 1) * c];
      ctx.fillStyle = C.line;
      for (let k = ns.length; k < CAP_CELLS; k++) { const [cx, cy] = at(k); ctx.fillRect(cx + s / 2 - 0.5, cy + s / 2 - 0.5, 1, 1); }
      for (let k = 0; k < ns.length; k++) {
        const r = recency(ns[k].t), [cx, cy] = at(k);
        ctx.globalAlpha = 0.38 + 0.62 * r; ctx.fillStyle = r > 0.5 ? mix(C.width, "#ffffff", (r - 0.5) * 0.9) : C.width;
        ctx.fillRect(cx, cy, s, s);
      }
      ctx.globalAlpha = 1;
    }
    // outlines last, so the next column's frame can't paint over their right edge
    for (const l of Lo.layers) {
      const lb = GW.layerBirth[l] ?? 0, rl = recency(lb), box = () => roundRect(ctx, xPos[l] - 4, Lo.top - 4, Lo.colW + 8, Lo.gridH + Lo.headH + 18, 6);
      if (rl > 0.02 && lb > 0) {
        ctx.strokeStyle = mix(C["line-2"], C.depth, rl); ctx.lineWidth = 1 + rl * 1.5; box(); ctx.stroke();
        if (rl > 0.05) { ctx.shadowColor = C.depth; ctx.shadowBlur = 18 * rl; ctx.stroke(); ctx.shadowBlur = 0; }
      }
      if (hover === l) { ctx.strokeStyle = C.text; ctx.lineWidth = 1; box(); ctx.stroke(); }
    }
    ctx.fillStyle = C["text-3"]; ctx.font = "11px JetBrains Mono, monospace";
    if (Lo.layers.length && W >= 600) {  // no room for the io labels on phones
      const yb = Lo.top + Lo.gridH + Lo.headH + 10;
      ctx.textAlign = "right"; ctx.fillText("input →", xPos[Lo.layers[0]] - 12, yb);
      ctx.textAlign = "left"; ctx.fillText("→ output", xPos[Lo.layers[Lo.layers.length - 1]] + Lo.colW + 12, yb);
    }
  }
  function cert(e) {
    const box = $("cert");
    if (!e) { box.innerHTML = `<span class="tag" style="color:${C["text-2"]}">seed</span><h4>1 layer · 1 head · 16 neurons</h4><div class="meta">25.3M params, almost all of them the embedding</div><p class="note">Everything after this point was decided by the model.</p>`; return; }
    const kc = C[kindName(e.kind)];
    const verdict = e.paid == null ? `<span class="verdict" style="color:${C["text-3"]}">not judged yet</span>` :
      e.paid ? `<span class="verdict" style="color:${C.tiny}">✓ paid off · log speed-up ${e.y >= 0 ? "+" : ""}${e.y.toFixed(2)}</span>` :
        `<span class="verdict" style="color:${C.static}">✗ did not pay off · ${e.y.toFixed(2)}</span>`;
    const what = e.kind === "depth" ? "a new layer" : e.kind === "width" ? `${e.units} × 8 neurons` : `${e.units} attention head${e.units > 1 ? "s" : ""}`;
    const kinds = Object.entries(e.kinds).sort((a, b) => b[1] - a[1]), mx = Math.max(...kinds.map(k => k[1]));
    const sig = k => { const t = e.tiny[k], v = e.value[k === "heads" ? "head" : k]; if (!t) return "–"; return `${t.score.toExponential(1)} ${t.sig ? (v > 0 ? "✓" : "✓ (no room)") : "·"}`; };
    // the val windows are fixed, so the same hard tokens come back event after event: show only the new ones
    const prev = g.events[g.events.indexOf(e) - 1], key = x => x.target + "|" + x.context;
    const seen = new Set(prev ? prev.hardest.map(key) : []), fresh = e.hardest.filter(x => !seen.has(key(x))).slice(0, 3);
    box.innerHTML = `<span class="tag" style="color:${kc}">${kindName(e.kind)}</span>
      <h4>Event #${e.n}: grew ${what}</h4>
      <div class="meta">at ${fmtTok(e.t)} tokens · val ${e.val.toFixed(3)} · → ${fmtP(e.p)}</div>
      ${verdict}
      <div class="lbl">bottleneck scores (TINY, ✓ = above noise)</div>
      <div class="row"><span>width</span><span>${sig("width")}</span></div>
      <div class="row"><span>depth</span><span>${sig("depth")}</span></div>
      <div class="row"><span>head</span><span>${sig("heads")}</span></div>
      <div class="row"><span>bandit's predicted gain</span><span>${e.pred >= 0 ? "+" : ""}${e.pred.toFixed(2)}</span></div>
      <div class="lbl">loss by token kind at birth</div>
      <div class="bars">${kinds.map(([k, v]) => `<div><span>${k}</span><i style="width:${(v / mx * 100).toFixed(0)}%"></i><span>${v.toFixed(2)}</span></div>`).join("")}</div>
      <div class="lbl">new among its hardest tokens</div>
      <p class="note">Mostly typos, other languages and rare names: tokens the code before them barely gives away.</p>
      ${fresh.length ? fresh.map(x => `<div class="loss">next token <b>${esc(JSON.stringify(x.target))}</b> · loss ${x.loss.toFixed(1)} · ${x.kind}${x.bof ? " · start of file" : ""}</div><pre>${esc(ctxTail(x))}<mark>${esc(x.target)}</mark></pre>`).join("")
        : `<p class="note">Same hardest tokens as at the previous event.</p>`}`;
  }
  cv.addEventListener("mousemove", ev => {
    const rect = cv.getBoundingClientRect(), mx = ev.clientX - rect.left, my = ev.clientY - rect.top, Lo = layout(lastT);
    hover = null;
    for (const l of Lo.layers) {
      const x = xPos[l];
      if (mx < x - 4 || mx > x + Lo.colW + 4) continue;
      const L = GW.unit(l), pos = Lo.layers.indexOf(l), yH = Lo.top, yG = Lo.top + Lo.headH + 10;
      hover = l;
      let html = `<b>layer ${pos + 1} of ${Lo.layers.length}</b><br>born at ${fmtTok(GW.layerBirth[l] ?? 0)} tokens`;
      const heads = L.h.filter(b => b.t <= lastT), ns = L.n.filter(b => b.t <= lastT);
      if (my >= yH && my <= yH + Lo.headH) {
        const k = Math.floor((my - yH) / Lo.headS) * 4 + clamp(Math.floor((mx - x) / Lo.headS), 0, 3), b = heads[k];
        html = b ? `<span class="k" style="background:${C.head}"></span><b>attention head ${k + 1}</b><br>layer ${pos + 1}<br>born at ${fmtTok(b.t)} tokens${b.e >= 0 ? ` · event #${b.e}` : " · seed"}` :
          `<b>empty head slot</b><br>layer ${pos + 1} · cap is 8 heads`;
      } else if (my >= yG && my <= yG + Lo.gridH) {
        const col = clamp(Math.floor((mx - x - Lo.gx) / Lo.cell), 0, Lo.cols - 1), row = Math.floor((yG + Lo.gridH - my) / Lo.cell), b = ns[row * Lo.cols + col];
        html = b ? `<span class="k" style="background:${C.width}"></span><b>neurons ${b.s}–${b.s + 7}</b><br>layer ${pos + 1}<br>born at ${fmtTok(b.t)} tokens${b.e >= 0 ? ` · event #${b.e} (${kindName((g.events.find(e => e.n === b.e) || {}).kind || "seed")})` : " · seed"}` :
          `<b>unborn</b><br>${ns.length * 8} of 2048 neurons in use`;
      }
      html += `<br><span style="color:${C["text-3"]}">${heads.length} heads · ${ns.length * 8} neurons</span>`;
      return showTip(html, ev.clientX, ev.clientY);
    }
    hideTip();
  });
  cv.addEventListener("mouseleave", () => { hover = null; hideTip(); });
  player("p-grid", { frame });
}

// =================================================================
// 02 topology: the residual stream, an attention fan above and an MLP fan below every layer
function topoView() {
  const cv = $("topo"), c = cv.getContext("2d"), S = fitCanvas(cv), tX = {};
  let hover = null, lastT = 0;
  function layout(n) {
    const { W, H } = S, narrow = W < 600, padL = narrow ? 52 : 112, padR = padL, slot = Math.min(96, (W - padL - padR) / Math.max(n, 1));
    const x0 = padL + ((W - padL - padR) - slot * n) / 2;
    const sy = H * 0.46, hsp = Math.min(11, (sy - 34) / CAP_H), mlpMax = H - sy - 44;
    return { slot, x0, sy, hsp, mlpMax, narrow };
  }
  function frame(T, dt, recency) {
    lastT = T;
    $("hud2").innerHTML = hudText(T);
    const layers = GW.layersAt(T), n = layers.length, P = layout(n), { dpr, W: TW, H: TH } = S;
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, TW, TH);
    layers.forEach((l, i) => { const t = P.x0 + i * P.slot; tX[l] = tX[l] == null ? t : tX[l] + (t - tX[l]) * Math.min(1, dt / 120); });
    const off = P.narrow ? 28 : 64, bw = P.narrow ? 22 : 38, xe = P.x0 - off, xl = P.x0 + n * P.slot + off;
    c.font = "11px JetBrains Mono, monospace"; c.textAlign = "center";
    c.strokeStyle = C.grown; c.lineWidth = 3; c.shadowColor = C.grown; c.shadowBlur = 10;
    c.beginPath(); c.moveTo(xe, P.sy); c.lineTo(xl, P.sy); c.stroke(); c.shadowBlur = 0;
    for (const [x, label, sub] of P.narrow ? [[xe, "in", ""], [xl, "out", ""]] : [[xe, "embed", "49k × 512"], [xl, "logits", "tied"]]) {
      c.fillStyle = C.bg; c.strokeStyle = C["line-2"]; c.lineWidth = 1;
      roundRect(c, x - bw, P.sy - 22, bw * 2, 44, 8); c.fill(); c.stroke();
      c.fillStyle = C.text; c.fillText(label, x, P.sy + (sub ? -3 : 4)); c.fillStyle = C["text-3"]; c.fillText(sub, x, P.sy + 12);
    }
    for (let i = 0; i < n; i++) {
      const l = layers[i], x = tX[l], s = P.slot, L = GW.unit(l), lb = GW.layerBirth[l] ?? 0, rl = lb > 0 ? recency(lb) : 0;
      if (rl > 0.02) {
        c.fillStyle = C.depth; c.globalAlpha = 0.10 * rl; roundRect(c, x + 2, 8, s - 4, TH - 24, 8); c.fill();
        c.strokeStyle = C.depth; c.globalAlpha = rl; c.lineWidth = 1.5; roundRect(c, x + 2, 8, s - 4, TH - 24, 8); c.stroke(); c.globalAlpha = 1;
      }
      const a0 = x + s * 0.10, a1 = x + s * 0.46, hx = (a0 + a1) / 2, heads = L.h.filter(b => b.t <= T);
      for (let k = 0; k < CAP_H; k++) {
        const hy = P.sy - 26 - k * P.hsp, b = heads[k];
        if (b) {
          const r = recency(b.t), col = mix(C.head, "#ffffff", r * 0.5);
          c.strokeStyle = col; c.globalAlpha = 0.25 + 0.5 * r; c.lineWidth = 1;
          c.beginPath(); c.moveTo(a0, P.sy); c.bezierCurveTo(a0, hy, a0, hy, hx, hy); c.bezierCurveTo(a1, hy, a1, hy, a1, P.sy); c.stroke();
          c.globalAlpha = 1; c.fillStyle = col; c.beginPath(); c.arc(hx, hy, Math.min(4, P.hsp * 0.38), 0, 7); c.fill();
          if (r > 0.3) { c.shadowColor = C.head; c.shadowBlur = 10 * r; c.fill(); c.shadowBlur = 0; }
        } else { c.strokeStyle = C["line-2"]; c.lineWidth = 1; c.beginPath(); c.arc(hx, hy, Math.min(3.4, P.hsp * 0.32), 0, 7); c.stroke(); }
      }
      const m0 = x + s * 0.54, m1 = x + s * 0.90, mx = (m0 + m1) / 2;
      const ns = L.n.filter(b => b.t <= T), seg = P.mlpMax / CAP_CELLS, top = P.sy + 24, len = ns.length * seg;
      if (ns.length) {
        const fans = clamp(Math.round(ns.length / 16), 1, 16);
        c.strokeStyle = C.width; c.lineWidth = 0.8; c.globalAlpha = 0.28;
        for (let k = 0; k < fans; k++) {
          const py = top + (k + 0.5) / fans * len;
          c.beginPath(); c.moveTo(m0, P.sy); c.bezierCurveTo(m0, py, m0, py, mx, py); c.bezierCurveTo(m1, py, m1, py, m1, P.sy); c.stroke();
        }
        const bw = Math.max(3, s * 0.12);
        for (let k = 0; k < ns.length; k++) {
          const r = recency(ns[k].t);
          c.fillStyle = r > 0.4 ? mix(C.width, "#ffffff", (r - 0.4) * 0.8) : C.width; c.globalAlpha = 0.45 + 0.55 * r;
          c.fillRect(mx - bw / 2, top + k * seg, bw, Math.max(seg, 0.6));
        }
        c.globalAlpha = 1;
      }
      c.strokeStyle = C.line; c.setLineDash([2, 3]); c.beginPath(); c.moveTo(mx, top + len + 2); c.lineTo(mx, top + P.mlpMax); c.stroke(); c.setLineDash([]);
      if (s >= 18 || i === 0 || (i + 1) % 5 === 0) { c.fillStyle = C["text-3"]; c.textAlign = "center"; c.fillText(String(i + 1), x + s / 2, TH - 4); }
      if (hover === l) { c.strokeStyle = C.text; c.lineWidth = 1; roundRect(c, x + 2, 8, s - 4, TH - 24, 8); c.stroke(); }
    }
  }
  cv.addEventListener("mousemove", ev => {
    const r = cv.getBoundingClientRect(), layers = GW.layersAt(lastT), P = layout(layers.length);
    const i = Math.floor((ev.clientX - r.left - P.x0) / P.slot), l = i >= 0 ? layers[i] : null;
    if (l == null) { hover = null; return hideTip(); }
    hover = l;
    const L = GW.unit(l), hs = L.h.filter(b => b.t <= lastT).length, nn = L.n.filter(b => b.t <= lastT).length * 8;
    showTip(`<b>layer ${i + 1} of ${layers.length}</b><br>born at ${fmtTok(GW.layerBirth[l] ?? 0)} tokens<br><span class="k" style="background:${C.head}"></span>${hs} of 8 heads<br><span class="k" style="background:${C.width}"></span>${nn} of 2048 neurons`, ev.clientX, ev.clientY);
  });
  cv.addEventListener("mouseleave", () => { hover = null; hideTip(); });
  player("p-topo", { frame });
}

// the code before a hardest token: whole lines only (a cut mid-line reads like a bug), at most ~5 lines
function ctxTail(x) {
  let s = x.context.replace(/\r\n?/g, "\n");
  if (!x.bof) { const i = s.indexOf("\n"); if (i >= 0 && i < s.length - 1) s = s.slice(i + 1); }
  const lines = s.split("\n").slice(-4);
  const ind = Math.min(...lines.filter(l => l.trim()).map(l => l.match(/^[ \t]*/)[0].length));  // dedent what we show
  return lines.map(l => l.slice(Number.isFinite(ind) ? ind : 0)).join("\n");
}
function roundRect(ctx, x, y, w, h, r) { ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y, w, h, r) : ctx.rect(x, y, w, h); }
function mix(a, b, t) {
  const p = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16));
  const A = p(a), B = p(b);
  return "#" + A.map((v, i) => Math.round(v + (B[i] - v) * clamp(t, 0, 1)).toString(16).padStart(2, "0")).join("");
}

// =================================================================
// 02 belief & choices
function belief() {
  const box = $("belief"), g = D.grown;
  const pts = g.events.filter(e => e.belief).map(e => ({ t: e.t, b: e.belief, n: e.n, kind: e.kind }));
  const f = frame(box, { l: 44, r: 64, t: 10, b: 30 });
  const x = scale(1e7, g.curve[g.curve.length - 1].t, f.x0, f.x1, true);
  const y = scale(-1.6, 1.6, f.y0, f.y1);
  axes(f, x, y, { xt: logTicks(1e7, 5e9), yt: [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], xf: fmtTok, yf: v => (v > 0 ? "+" : "") + v });
  el("line", { x1: f.x0, x2: f.x1, y1: y(0), y2: y(0), stroke: C["text-3"], "stroke-dasharray": "2 4" }, f.svg);
  const ks = ["width", "depth", "head"], ends = [];
  const step = a => a.flatMap((p, i) => i ? [[p[0], a[i - 1][1]], p] : [p]).concat([[f.x1, a[a.length - 1][1]]]);
  for (const k of ks) {
    const col = C[k], mu = pts.map(p => [x(p.t), y(clamp(p.b[k][0], -1.6, 1.6))]);
    const up = step(pts.map(p => [x(p.t), y(clamp(p.b[k][0] + p.b[k][1], -1.6, 1.6))])), dn = step(pts.map(p => [x(p.t), y(clamp(p.b[k][0] - p.b[k][1], -1.6, 1.6))]));
    el("path", { d: pathD(up) + pathD(dn.reverse()).replace("M", "L") + "Z", fill: col, opacity: 0.07 }, f.svg);
    el("path", { d: pathD(step(mu)), fill: "none", stroke: col, "stroke-width": 2 }, f.svg);
    ends.push([k, mu[mu.length - 1][1]]);
  }
  ends.sort((a, b) => a[1] - b[1]).forEach((e, i, arr) => { if (i && e[1] - arr[i - 1][1] < 14) e[1] = arr[i - 1][1] + 14; });
  for (const [k, yy] of ends) el("text", { x: f.x1 + 8, y: yy + 4, class: "dlab" }, f.svg).textContent = k;
  hoverX(f, box, x, px => {
    const tv = x.inv(px); const p = pts.reduce((a, b) => Math.abs(log10(b.t) - log10(tv)) < Math.abs(log10(a.t) - log10(tv)) ? b : a);
    return { x: x(p.t), html: `<b>after event #${p.n}</b> (${kindName(p.kind)}) · ${fmtTok(p.t)}<br>` + ks.map(k => `<span class="k" style="background:${C[k]}"></span>${k}: ${p.b[k][0] >= 0 ? "+" : ""}${p.b[k][0].toFixed(2)} ± ${p.b[k][1].toFixed(2)}`).join("<br>") };
  });
}

function choices() {
  const box = $("choices"), g = D.grown;
  const f = frame(box, { l: 56, r: 16, t: 16, b: 30 });
  const x = scale(1e7, g.curve[g.curve.length - 1].t, f.x0, f.x1, true);
  const rows = ["width", "head", "depth"], ry = k => f.y1 + (rows.indexOf(k) + 0.5) * (f.y0 - f.y1) / 3;
  axes(f, x, scale(0, 1, f.y0, f.y1), { xt: logTicks(1e7, 5e9), yt: [], xf: fmtTok, yf: String });
  for (const k of rows) {
    el("line", { x1: f.x0, x2: f.x1, y1: ry(k), y2: ry(k), class: "gridl" }, f.svg);
    el("text", { x: f.x0 - 10, y: ry(k) + 4, "text-anchor": "end", class: "dlab" }, f.svg).textContent = k;
  }
  const dots = [];
  for (const e of g.events) {
    const k = kindName(e.kind), col = C[k];
    const c = el("circle", { cx: x(e.t), cy: ry(k), r: 6, fill: e.paid ? col : C.bg, stroke: e.paid == null ? C["text-3"] : col, "stroke-width": 2 }, f.svg);
    dots.push([c, e]);
  }
  f.svg.addEventListener("mousemove", ev => {
    const r = f.svg.getBoundingClientRect(), mx = (ev.clientX - r.left) * f.W / r.width, my = (ev.clientY - r.top) * f.H / r.height;
    let best = null, bd = 400;
    for (const [c, e] of dots) { const d = (c.cx.baseVal.value - mx) ** 2 + (c.cy.baseVal.value - my) ** 2; if (d < bd) { bd = d; best = e; } }
    if (!best) return hideTip();
    showTip(`<b>#${best.n} ${kindName(best.kind)}</b> at ${fmtTok(best.t)}<br>predicted gain ${best.pred >= 0 ? "+" : ""}${best.pred.toFixed(2)}<br>` +
      (best.paid == null ? "not judged" : best.paid ? `paid off (${best.y.toFixed(2)})` : `did not pay off (${best.y.toFixed(2)})`), ev.clientX, ev.clientY);
  });
  f.svg.addEventListener("mouseleave", hideTip);
}

// crosshair helper for line charts
function hoverX(f, box, x, fn) {
  const line = el("line", { class: "xhair", y1: f.y1, y2: f.y0, opacity: 0 }, f.svg);
  const hit = el("rect", { x: f.x0, y: f.y1, width: f.x1 - f.x0, height: f.y0 - f.y1, fill: "transparent" }, f.svg);
  hit.addEventListener("mousemove", ev => {
    const r = f.svg.getBoundingClientRect(), px = (ev.clientX - r.left) * f.W / r.width;
    const o = fn(px); if (!o) return;
    line.setAttribute("x1", o.x); line.setAttribute("x2", o.x); line.setAttribute("opacity", 1);
    showTip(o.html, ev.clientX, ev.clientY);
  });
  hit.addEventListener("mouseleave", () => { line.setAttribute("opacity", 0); hideTip(); });
}

// =================================================================
// 03 comparison
function lossChart() {
  const box = $("loss"), g = D.grown, st = D.static;
  const f = frame(box, { l: 48, r: 90, t: 12, b: 30 });
  const all = g.curve.concat(st ? st.curve : []);
  const c0 = Math.max(1e15, Math.min(...all.map(r => r.c))), c1 = Math.max(...all.map(r => r.c));
  const x = scale(c0, c1 * 1.1, f.x0, f.x1, true), y = scale(1.2, 3.2, f.y0, f.y1);
  axes(f, x, y, { xt: logTicks(c0, c1 * 1.1), yt: [1.2, 1.4, 1.6, 1.8, 2.0, 2.4, 2.8, 3.2], xf: v => "10" + sup(Math.round(log10(v))), yf: v => v.toFixed(1) });
  el("clipPath", { id: "clip" }, f.svg).appendChild(el("rect", { x: f.x0, y: f.y1, width: f.x1 - f.x0, height: f.y0 - f.y1 }));
  const gl = el("g", { "clip-path": "url(#clip)" }, f.svg);
  const line = (curve, col, dash) => el("path", { d: pathD(curve.filter(r => r.c >= c0).map(r => [x(r.c), y(r.val)])), fill: "none", stroke: col, "stroke-width": 2, "stroke-dasharray": dash || "" }, gl);
  if (st) line(st.curve, C.static);
  line(g.curve, C.grown);
  for (const e of g.events) {
    const c = interp(g.curve, "c", e.t, "t"); if (!c || c < c0) continue;
    el("circle", { cx: x(c), cy: y(e.val), r: 3.5, fill: C[kindName(e.kind)], stroke: C.bg, "stroke-width": 2 }, gl);
  }
  const lg = g.curve[g.curve.length - 1];
  el("text", { x: x(lg.c) + 8, y: y(lg.val) + 4, class: "dlab" }, f.svg).textContent = "grown";
  if (st) {
    const ls = st.curve[st.curve.length - 1];
    el("text", { x: x(ls.c) + 8, y: y(ls.val) + 16, class: "dlab" }, f.svg).textContent = "fixed shape";
    $("loss-sub").textContent = "FLOPs on a log scale. Dots mark growth events. Both runs: same data, code and adaptive batch / context rules.";
  } else {
    el("text", { x: (f.x0 + f.x1) / 2, y: f.y1 + 24, "text-anchor": "middle", class: "pending" }, f.svg).textContent = "fixed-shape baseline is training; its curve lands here when it finishes";
  }
  hoverX(f, box, x, px => {
    const cv = x.inv(px), vg = interp(g.curve, "val", cv, "c"), vs = st ? interp(st.curve, "val", cv, "c") : null;
    if (vg == null && vs == null) return null;
    let html = `<b>${fmtF(cv)} FLOPs</b><br>`;
    if (vg != null) html += `<span class="k" style="background:${C.grown}"></span>grown: ${vg.toFixed(3)}<br>`;
    if (vs != null) html += `<span class="k" style="background:${C.static}"></span>fixed: ${vs.toFixed(3)}<br>`;
    if (st && vg != null) {
      const cs = firstReach(st.curve, vg);
      html += cs ? `fixed shape reaches ${vg.toFixed(3)} with <b>${(cs / cv).toFixed(2)}×</b> this compute` : `fixed shape has not reached ${vg.toFixed(3)} yet`;
    }
    return { x: px, html };
  });
  // table
  const rows = [1e16, 3e16, 1e17, 3e17, 1e18, 2e18].filter(c => c >= c0 && c <= c1);
  $("loss-table").innerHTML = `<table><tr><th>FLOPs</th><th>grown</th>${st ? "<th>fixed shape</th><th>compute ratio</th>" : ""}</tr>` +
    rows.map(c => { const vg = interp(g.curve, "val", c, "c"), vs = st ? interp(st.curve, "val", c, "c") : null, cs = st && vg != null ? firstReach(st.curve, vg) : null;
      return `<tr><td>${fmtF(c)}</td><td>${vg != null ? vg.toFixed(3) : "–"}</td>${st ? `<td>${vs != null ? vs.toFixed(3) : "–"}</td><td>${cs ? (cs / c).toFixed(2) + "×" : "–"}</td>` : ""}</tr>`; }).join("") + "</table>";
}

function benchChart() {
  const box = $("bench"), g = D.grown, st = D.static, ts = D.tiny_starcoder;
  const f = frame(box, { l: 40, r: 24, t: 14, b: 30 });
  const x = scale(1e17, 3e20, f.x0, f.x1, true), y = scale(0, 30, f.y0, f.y1);
  axes(f, x, y, { xt: logTicks(1e17, 3e20), yt: [0, 10, 20, 30], xf: v => "10" + sup(Math.round(log10(v))), yf: v => v + "%" });
  const series = [["grown", g.bench, C.grown]].concat(st && st.bench.length ? [["fixed shape", st.bench, C.static]] : []);
  const marks = [];
  for (const [name, pts, col] of series) {
    el("path", { d: pathD(pts.map(p => [x(p.c), y(p.em * 100)])), fill: "none", stroke: col, "stroke-width": 2 }, f.svg);
    for (const p of pts) marks.push([el("circle", { cx: x(p.c), cy: y(p.em * 100), r: 5, fill: col, stroke: C.bg, "stroke-width": 2 }, f.svg), name, p]);
    const lp = pts[pts.length - 1];
    el("text", { x: x(lp.c) + 9, y: y(lp.em * 100) + (name === "grown" ? 18 : -10), class: "dlab" }, f.svg).textContent = `${name} ${(lp.em * 100).toFixed(1)}%`;
  }
  if (ts.em != null) {
    marks.push([el("circle", { cx: x(ts.c), cy: y(ts.em * 100), r: 6, fill: C.tiny, stroke: C.bg, "stroke-width": 2 }, f.svg), "tiny_starcoder_py", { ...ts, t: ts.tokens }]);
    el("text", { x: x(ts.c) - 10, y: y(ts.em * 100) - 12, "text-anchor": "end", class: "dlab" }, f.svg).textContent = `tiny_starcoder_py ${(ts.em * 100).toFixed(1)}%`;
    const lg = g.bench[g.bench.length - 1];
    el("line", { x1: x(lg.c), x2: x(ts.c), y1: f.y0 - 6, y2: f.y0 - 6, stroke: C["text-3"], "stroke-dasharray": "2 3" }, f.svg);
    el("text", { x: (x(lg.c) + x(ts.c)) / 2, y: f.y0 - 12, "text-anchor": "middle", class: "lab" }, f.svg).textContent = `${Math.round(ts.c / lg.c)}× the compute`;
  }
  f.svg.addEventListener("mousemove", ev => {
    const r = f.svg.getBoundingClientRect(), mx = (ev.clientX - r.left) * f.W / r.width, my = (ev.clientY - r.top) * f.H / r.height;
    let best = null, bd = 500;
    for (const m of marks) { const d = (m[0].cx.baseVal.value - mx) ** 2 + (m[0].cy.baseVal.value - my) ** 2; if (d < bd) { bd = d; best = m; } }
    if (!best) return hideTip();
    const [, name, p] = best;
    showTip(`<b>${name}</b><br>${fmtTok(p.t)} tokens · ${fmtF(p.c)} FLOPs<br>exact match ${(p.em * 100).toFixed(1)}% · edit sim ${(p.es * 100).toFixed(1)}`, ev.clientX, ev.clientY);
  });
  f.svg.addEventListener("mouseleave", hideTip);
  const rows = series.flatMap(([n, pts]) => pts.map(p => [n, p])).concat(ts.em != null ? [["tiny_starcoder_py", { ...ts, t: ts.tokens }]] : []);
  $("bench-table").innerHTML = "<table><tr><th>model</th><th>tokens</th><th>FLOPs</th><th>exact match</th><th>edit sim</th></tr>" +
    rows.map(([n, p]) => `<tr><td>${n}</td><td>${fmtTok(p.t)}</td><td>${fmtF(p.c)}</td><td>${(p.em * 100).toFixed(1)}%</td><td>${(p.es * 100).toFixed(1)}</td></tr>`).join("") + "</table>";
}

function shapeChart() {
  const box = $("shape"), g = D.grown;
  const f = frame(box, { l: 44, r: 12, t: 12, b: 24 });
  const pos = Object.fromEntries(g.order.map((l, i) => [l, i]));
  const arch = [...g.final].sort((a, b) => pos[a[0]] - pos[b[0]]);
  const n = arch.length, mid = f.y1 + (f.y0 - f.y1) * 0.62;
  const yn = scale(0, 2048, mid - 4, f.y1), yh = scale(0, 8, mid + 4, f.y0);
  const bw = (f.x1 - f.x0) / n;
  const g0 = el("g", { class: "axis" }, f.svg);
  for (const v of [512, 1024, 1536, 2048]) { el("line", { x1: f.x0, x2: f.x1, y1: yn(v), y2: yn(v), class: "gridl" }, g0); el("text", { x: f.x0 - 8, y: yn(v) + 4, "text-anchor": "end" }, g0).textContent = v; }
  for (const v of [4, 8]) { el("line", { x1: f.x0, x2: f.x1, y1: yh(v), y2: yh(v), class: "gridl" }, g0); el("text", { x: f.x0 - 8, y: yh(v) + 4, "text-anchor": "end" }, g0).textContent = v + "h"; }
  arch.forEach(([l, hh, nn], i) => {
    const x = f.x0 + i * bw + 1, w = bw - 2;
    el("rect", { x, y: yn(nn), width: w, height: yn(0) - yn(nn), rx: 2, fill: C.width }, f.svg);
    el("rect", { x, y: yh(0), width: w, height: yh(hh) - yh(0), rx: 2, fill: C.head }, f.svg);
    const hit = el("rect", { x: x - 1, y: f.y1, width: bw, height: f.y0 - f.y1, fill: "transparent" }, f.svg);
    hit.addEventListener("mousemove", ev => showTip(`<b>layer ${i + 1} of ${n}</b><br>${nn} neurons · ${hh} heads`, ev.clientX, ev.clientY));
    hit.addEventListener("mouseleave", hideTip);
  });
  el("line", { x1: f.x0, x2: f.x1, y1: yn(1536), y2: yn(1536), stroke: C.static, "stroke-dasharray": "5 4", "stroke-width": 1.5 }, f.svg);
  el("line", { x1: f.x0, x2: f.x1, y1: yh(8), y2: yh(8), stroke: C.static, "stroke-dasharray": "5 4", "stroke-width": 1.5 }, f.svg);
  el("text", { x: f.x0 + 4, y: yn(1536) - 6, class: "lab" }, f.svg).textContent = "baseline: 18 × (8 heads, 1536 neurons)";
  el("text", { x: f.x0, y: f.y0 + 16, class: "lab" }, f.svg).textContent = "input";
  el("text", { x: f.x1, y: f.y0 + 16, "text-anchor": "end", class: "lab" }, f.svg).textContent = "output";
}

// =================================================================
// 04 token kinds
function kinds() {
  const box = $("kinds"), g = D.grown, st = D.static;
  box.innerHTML = "";
  const names = Object.keys(g.curve[0].kinds);
  const T1 = g.curve[g.curve.length - 1].t;
  const order = names.sort((a, b) => g.curve[g.curve.length - 1].kinds[b] - g.curve[g.curve.length - 1].kinds[a]);
  for (const k of order) {
    const first = g.curve[0].kinds[k], last = g.curve[g.curve.length - 1].kinds[k];
    const cell = h("div", { class: "mult" }, `<div class="t"><b>${k}</b><span>${first.toFixed(2)} → ${last.toFixed(2)}</span></div>`);
    box.appendChild(cell);
    const w = cell.clientWidth - 32, hh = 70;
    const svg = el("svg", { viewBox: `0 0 ${w} ${hh}` }, cell);
    const x = scale(1.5e7, T1, 0, w, true), ys = scale(0.6, 6, hh - 2, 2, true);
    const draw = (curve, col, dash) => el("path", { d: pathD(curve.filter(r => r.t >= 1.5e7).map(r => [x(r.t), ys(clamp(r.kinds[k], 0.6, 6))])), fill: "none", stroke: col, "stroke-width": 2, "stroke-dasharray": dash || "" }, svg);
    if (st) draw(st.curve, C.static, "3 3");
    draw(g.curve, C.grown);
    svg.addEventListener("mousemove", ev => {
      const r = svg.getBoundingClientRect(), tv = x.inv((ev.clientX - r.left) * w / r.width);
      const row = g.curve.reduce((a, b) => Math.abs(log10(b.t) - log10(tv)) < Math.abs(log10(a.t) - log10(tv)) ? b : a);
      showTip(`<b>${k}</b> at ${fmtTok(row.t)} tokens<br>loss ${row.kinds[k].toFixed(3)}`, ev.clientX, ev.clientY);
    });
    svg.addEventListener("mouseleave", hideTip);
  }
}

// =================================================================
// 05 samples
function samples() {
  const S = D.samples; if (!S) return;
  const tabs = [["ours", "only ours right"], ["both", "both right"], ["theirs", "only tiny_starcoder right"]];
  const bar = $("tabs");
  const show = k => {
    [...bar.children].forEach(b => b.setAttribute("aria-selected", b.dataset.k === k));
    $("cards").innerHTML = S[k].map(s => `<div class="sample">
      <div><span>expected</span><span>${esc(s.gold)}</span></div>
      <div><span>grown</span><span class="${s.ours === s.gold ? "ok" : "no"}">${esc(s.ours || "∅")}</span></div>
      <div><span>tiny_starcoder</span><span class="${s.theirs === s.gold ? "ok" : "no"}">${esc(s.theirs || "∅")}</span></div></div>`).join("");
  };
  for (const [k, label] of tabs) {
    const b = h("button", { role: "tab", "data-k": k }, label);
    b.addEventListener("click", () => show(k)); bar.appendChild(b);
  }
  show("ours");
}
