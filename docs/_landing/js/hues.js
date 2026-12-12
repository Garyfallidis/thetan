// The colours clusters wear in the walkthrough and the θ playground.
// Blue, aqua, yellow, green and violet; red is kept for spurious centroids and
// orange for the accent, so neither is ever a cluster.

export const CLUSTER = {
  light: ['#2a78d6', '#1baf7a', '#eda100', '#008300', '#6250d6'],
  dark: ['#3987e5', '#12a88a', '#c98500', '#008300', '#9085e9'],
};

// canvas inks that match the page's night and day sheets, as "r, g, b"
export const INKS = {
  light: { ink: '12, 34, 48', dust: '65, 87, 95', halo: '227, 235, 231', grid: 'rgba(12, 34, 48, 0.11)' },
  dark: { ink: '232, 240, 238', dust: '163, 184, 185', halo: '7, 20, 30', grid: 'rgba(190, 225, 225, 0.07)' },
};

export const rgbOf = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)).join(', ');
export const currentTheme = () => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');

// the theme button lives in site.js; follow the attribute it sets
export function onThemeChange(fn) {
  new MutationObserver(() => fn(currentTheme()))
    .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
}

// How alike two hues look (1 = same hue): blue and violet are close, yellow and green less so.
const SIM = Array.from({ length: 5 }, (_, a) => Array.from({ length: 5 }, (_, b) => (a === b ? 1 : 0)));
SIM[0][4] = SIM[4][0] = 0.8;
SIM[2][3] = SIM[3][2] = 0.5;

// Pick the hue whose closest look-alike sits farthest away, so neighbouring
// clusters never share a colour. `others` lists [position, colour] pairs.
function pickColor(pos, others, d) {
  let best = 0, bestScore = -1;
  for (let c = 0; c < 5; c++) {
    let score = Infinity;
    for (const [p, col] of others) {
      const s = SIM[c][col];
      if (!s) continue;
      let dd = 0;
      for (let k = 0; k < d; k++) dd += (pos[k] - p[k]) ** 2;
      score = Math.min(score, Math.sqrt(dd) / s);
    }
    if (score > bestScore) { bestScore = score; best = c; }
  }
  return best;
}

// Colours for K centroids (flat array, d per row), in the order given.
export function assignColors(C, K, d, order) {
  const out = new Uint8Array(K), placed = [];
  for (const i of order) {
    const pos = Array.from({ length: d }, (_, k) => C[i * d + k]);
    out[i] = pickColor(pos, placed, d);
    placed.push([pos, out[i]]);
  }
  return out;
}
