// Homepage behaviour: the hero's TB run (θ slider, shuffled orders, legend), the
// cluster.py console and the theme toggle.

import { blobs, run } from "./algos.js";
import { createTerrain } from "./terrain.js";
import { assignColors } from "./draw.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);

const SHEET = blobs(136, 8), TRUE_K = 8;
const THETA = { min: 1.5, max: 6, value: 3.6 };

const site = $(".site");
const slider = $("#theta");
const state = { theta: THETA.value, seed: 7, result: null };
let terrain = null, lastBloom = null;

// ---------- theme ----------
const root = document.documentElement;
const themeBtn = $(".theme");
const syncTheme = () => {
  themeBtn.setAttribute("aria-label", `Switch to ${root.dataset.theme === "light" ? "dark" : "light"} mode`);
  if (!terrain) return;
  const css = getComputedStyle(site), v = (k) => css.getPropertyValue(k).trim();
  terrain.setPalette({ ground: v("--bg"), contour: v("--contour"), ink: v("--ink"), acc: v("--fill"), pin: v("--blue"), spur: v("--spur"), tint: parseFloat(v("--tint")) || 0.9, grid: parseFloat(v("--grid")) || 0.14 });
};
themeBtn.addEventListener("click", () => {
  const next = root.dataset.theme === "light" ? "dark" : "light";
  root.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch {}
  syncTheme();
});

// ---------- legend ----------
$(".legend ul").innerHTML = [
  `<svg viewBox="0 0 16 16" aria-hidden="true"><path class="fill" d="M8 14 2 3h12Z"/></svg>Centroid`,
  `<svg viewBox="0 0 16 16" aria-hidden="true"><circle class="terr" cx="8" cy="8" r="6"/></svg>Territory within θ, to scale`,
  `<svg viewBox="0 0 16 16" aria-hidden="true"><circle class="hatch" cx="8" cy="8" r="6"/></svg>Double-counted in pass 1, deleted by TB`,
  `<svg viewBox="0 0 16 16" aria-hidden="true"><path class="contour" d="M1 11c3-5 6 1 7-3s4-3 7-4"/></svg>Density contour`,
  `<svg viewBox="0 0 16 16" aria-hidden="true"><path class="grid" d="M1 5.5h14M1 10.5h14M5.5 1v14M10.5 1v14"/></svg>Grid square: 2 × 2 data units`,
].map((h) => `<li>${h}</li>`).join("");
$(".frame .tr").textContent = "Thetan Berserker";
$(".frame .tl").textContent = `n = ${SHEET.length} · d = 2`;

// ---------- a run: θ or seed changed ----------
function update() {
  const { theta, seed } = state;
  const r = (state.result = run(SHEET, theta, seed));
  $(".knob output").textContent = theta.toFixed(1);
  slider.style.setProperty("--p", `${((theta - THETA.min) / (THETA.max - THETA.min)) * 100}%`);
  $("#readout").innerHTML = `<b>${r.k} clusters found</b> · ${TRUE_K} true` + (r.spurious.length ? ` · <em>${r.spurious.length} double-counted, deleted</em>` : "");
  // order-robustness, made visible: the same data in six shuffled orders
  $(".orders ol").innerHTML = [0, 1, 2, 3, 4, 5]
    .map((i) => (i === 0 ? r.k : run(SHEET, theta, seed + i).k))
    .map((k, i) => `<li class="${k === TRUE_K ? "hit" : "miss"}${i === 0 ? " now" : ""}">${k}</li>`)
    .join("");
  hideTip();
  if (!terrain) return;
  // a θ-only change (dragging the slider) updates in place; a new shuffle blooms
  terrain.setRun(r, theta, seed !== lastBloom);
  lastBloom = seed;
}

slider.addEventListener("input", () => { state.theta = +slider.value; update(); });
$(".orders .shuffle").addEventListener("click", () => { state.seed += 6; update(); });

// ---------- centroid tooltip ----------
const tip = $(".tip");
function hideTip() { tip.hidden = true; }
function onHover(h) {
  const c = h && state.result.centroids[h.i];
  if (!c) return hideTip();
  tip.innerHTML = `Centroid ${h.i + 1}<span>(${c[0].toFixed(2)}, ${c[1].toFixed(2)})</span>`;
  tip.style.left = `${h.x}px`;
  tip.style.top = `${h.y}px`;
  tip.hidden = false;
}

// ---------- copy buttons ----------
const consoleSrc = $(".console-code code").textContent;
for (const btn of $$("[data-copy]")) {
  btn.addEventListener("click", async () => {
    const text = btn.closest(".console") ? consoleSrc : btn.closest("figure").querySelector("code").textContent;
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = "Copied";
      setTimeout(() => (btn.textContent = "Copy"), 1600);
    } catch {}
  });
}

// ---------- cluster.py console: highlighted code, then a run when it scrolls into view ----------
const PY = /(#.*$)|(f?"(?:[^"\\]|\\.)*")|\b(import|from|as)\b|\b(print|len)\b|\b(\d+(?:\.\d+)?)\b|\b(TS|TB)\b/gm;
const highlight = (src) => {
  let out = "", last = 0;
  for (const m of src.matchAll(PY)) {
    const cls = m[1] ? "c" : m[2] ? "s" : m[3] ? "k" : m[4] ? "b" : m[5] ? "n" : "f";
    out += esc(src.slice(last, m.index)) + `<span class="${cls}">${esc(m[0])}</span>`;
    last = m.index + m[0].length;
  }
  return out + esc(src.slice(last));
};
$(".console-code code").innerHTML = consoleSrc
  .split("\n")
  .map((l, i) => `<span class="ln"><span class="no" aria-hidden="true">${i + 1}</span>${highlight(l)}\n</span>`)
  .join("");

{
  const X = SHEET, plot = $(".plot");
  const r = run(X, 3.6), C = r.centroids;
  const labels = X.map(([x, y]) => {
    let bi = 0, bd = Infinity;
    C.forEach(([cx, cy], i) => { const d = (x - cx) ** 2 + (y - cy) ** 2; if (d < bd) { bd = d; bi = i; } });
    return bi;
  });
  // a square viewBox centred on the sheet, 1 unit of margin
  const xs = X.map((p) => p[0]), ys = X.map((p) => -p[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const h = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) / 2 + 1;
  plot.setAttribute("viewBox", [cx - h, cy - h, 2 * h, 2 * h].map((v) => v.toFixed(2)).join(" "));
  plot.setAttribute("aria-label", `${X.length} synthetic points coloured by their ${r.k} clusters`);
  plot.innerHTML = X.map(([x, y], i) => `<circle cx="${x}" cy="${-y}" r="0.23" style="transition-delay:${(i % 60) * 6}ms"/>`).join("");
  const hue = assignColors(C); // neighbouring clusters never share a colour
  const io = new IntersectionObserver(([e]) => {
    if (!e.isIntersecting) return;
    io.disconnect();
    $$("circle", plot).forEach((c, i) => (c.style.fill = `var(--k${hue[labels[i]]})`));
    plot.insertAdjacentHTML("beforeend", C.map(([x, y]) => `<path class="tri" d="M${x - 0.66} ${-y - 0.6}h1.32l-0.66 1.14Z"/>`).join(""));
    plot.classList.add("done");
    $(".term .caret").outerHTML = `<p class="result"><b>${r.k}</b> clusters</p>`;
  }, { threshold: 0.5 });
  io.observe($(".console"));
}

// ---------- start ----------
syncTheme();
update();
createTerrain($(".terrain"), onHover).then((t) => {
  if (!t) return;
  terrain = t;
  terrain.setData(SHEET);
  syncTheme();
  update();
});
