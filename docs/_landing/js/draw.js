// How the walkthrough and the θ playground draw, in the hero's language: each cluster
// wears one of five colours (--k0..--k4) on its points, territory and ▼ mark; TB's
// gold accent marks what the algorithm is doing; duplicates are hatched grey like
// the hero's "double-counted" areas.

// canvas inks; halo is the inset the drawings sit in (--code), as "r, g, b"
export const INKS = {
  light: { ink: '12, 34, 48', dust: '65, 87, 95', halo: '245, 244, 241', grid: 'rgba(12, 34, 48, 0.16)' },
  dark: { ink: '232, 240, 238', dust: '163, 184, 185', halo: '7, 20, 30', grid: 'rgba(190, 225, 225, 0.12)' },
};

const rgbOf = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)).join(', ');
export const currentTheme = () => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');

// the page accent, in its small-text shade (--acc-text), and the cluster colours (--k0..--k4), as "r, g, b"; both follow the theme
const site = document.querySelector('.site') || document.documentElement;
const cssRgb = (name, fallback) => {
  const v = getComputedStyle(site).getPropertyValue(name).trim();
  return /^#[0-9a-f]{6}$/i.test(v) ? rgbOf(v) : fallback;
};
export const accent = () => cssRgb('--acc-text', '255, 191, 31');
export const clusterColors = () => [0, 1, 2, 3, 4].map((i) => cssRgb(`--k${i}`, '128, 128, 128'));

// Greedy colouring: each centroid, in the order given, takes the colour whose nearest
// same-coloured centroid is farthest away, so neighbouring clusters never match.
// P is a list of [x, y]; returns a colour index (0..4) per centroid.
export function assignColors(P, order = P.map((_, i) => i)) {
  const out = new Array(P.length).fill(0), placed = [];
  for (const i of order) {
    let best = 0, bestD = -1;
    for (let c = 0; c < 5; c++) {
      let d = Infinity;
      for (const [j, cj] of placed) if (cj === c) d = Math.min(d, Math.hypot(P[i][0] - P[j][0], P[i][1] - P[j][1]));
      if (d > bestD) { bestD = d; best = c; }
    }
    out[i] = best;
    placed.push([i, best]);
  }
  return out;
}

// the theme button lives in site.js; follow the attribute it sets
export function onThemeChange(fn) {
  new MutationObserver(() => fn(currentTheme()))
    .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
}

const TAU = Math.PI * 2;

// diagonal hatching, one cached pattern per colour
const hatches = new Map();
function hatch(ctx, color) {
  if (!hatches.has(color)) {
    const c = document.createElement('canvas');
    c.width = c.height = 7;
    const g = c.getContext('2d');
    g.strokeStyle = color; g.lineWidth = 1.1;
    g.beginPath();
    g.moveTo(-1, 8); g.lineTo(8, -1);
    g.moveTo(-1, 1); g.lineTo(1, -1);
    g.moveTo(6, 8); g.lineTo(8, 6);
    g.stroke();
    hatches.set(color, ctx.createPattern(c, 'repeat'));
  }
  return hatches.get(color);
}

// A centroid's θ territory, in canvas pixels. A spurious one is hatched with a dashed edge.
export function territory(ctx, x, y, r, acc, ink, { alpha = 1, spurious = false } = {}) {
  if (r <= 0 || alpha <= 0) return;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, TAU);
  if (spurious) {
    ctx.globalAlpha = alpha;
    ctx.fillStyle = hatch(ctx, `rgba(${ink}, 0.4)`);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = `rgba(${ink}, ${0.75 * alpha})`;
    ctx.setLineDash([4, 4]);
  } else {
    // a stronger wash on the night sheet, where a faint one turns muddy
    ctx.fillStyle = `rgba(${acc}, ${(currentTheme() === 'dark' ? 0.24 : 0.14) * alpha})`;
    ctx.fill();
    ctx.strokeStyle = `rgba(${acc}, ${0.9 * alpha})`;
  }
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.setLineDash([]);
}

// The hero's ▼ centroid mark, centred on (x, y). Hollow marks a spurious or outlier centroid.
export function pin(ctx, x, y, s, color, halo, { hollow = false, alpha = 1 } = {}) {
  if (s <= 0.2) return;
  ctx.beginPath();
  ctx.moveTo(x - s, y - s * 0.75);
  ctx.lineTo(x + s, y - s * 0.75);
  ctx.lineTo(x, y + s);
  ctx.closePath();
  ctx.lineJoin = 'round';
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = `rgb(${halo})`;
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.fillStyle = hollow ? `rgb(${halo})` : `rgb(${color})`;
  ctx.fill();
  if (hollow) {
    ctx.strokeStyle = `rgb(${color})`;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}
