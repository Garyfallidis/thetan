// How the walkthrough and the θ playground draw, in the hero's language: points in
// neutral ink, each centroid's θ territory a soft disc in the page accent with a solid
// edge, centroids as ▼ marks, and duplicates hatched grey like the hero's
// "double-counted" areas. One colour throughout, and it follows the algorithm pills.

// canvas inks; halo is the inset the drawings sit in (--code), as "r, g, b"
export const INKS = {
  light: { ink: '12, 34, 48', dust: '65, 87, 95', halo: '227, 235, 231', grid: 'rgba(12, 34, 48, 0.16)' },
  dark: { ink: '232, 240, 238', dust: '163, 184, 185', halo: '7, 20, 30', grid: 'rgba(190, 225, 225, 0.12)' },
};

const rgbOf = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)).join(', ');
export const currentTheme = () => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');

// the page accent (--acc), as "r, g, b"; it changes with the algorithm pills
const site = document.querySelector('.site') || document.documentElement;
export function accent() {
  const v = getComputedStyle(site).getPropertyValue('--acc').trim();
  return /^#[0-9a-f]{6}$/i.test(v) ? rgbOf(v) : '255, 106, 43';
}

// the theme button and the pills live in site.js; follow the attributes they set
export function onThemeChange(fn) {
  new MutationObserver(() => fn(currentTheme()))
    .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
}
export function onAccentChange(fn) {
  new MutationObserver(() => fn()).observe(site, { attributes: true, attributeFilter: ['data-alg'] });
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
