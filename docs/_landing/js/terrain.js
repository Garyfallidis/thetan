// The hero figure: a WebGL survey sheet. Height is the kernel density of the data,
// contours are drawn in the shader, and every centroid's territory within θ is painted
// to scale. createTerrain() returns { setData, setRun, setPalette }, or null when three.js
// or WebGL is unavailable (the page still reads fine without the figure).

// ponytail: three.js from a CDN, pinned, with a second CDN for networks that block
// jsdelivr. Vendor the files if the site must work offline.
const THREE_URLS = [
  "https://cdn.jsdelivr.net/npm/three@0.187.0/+esm",
  "https://unpkg.com/three@0.187.0/build/three.module.js",
];

// Data space [-16, 16]² maps to world x/z.
const N = 196, SIZE = 32, HALF = SIZE / 2, LIFT = 3.4;

function densityField(X) {
  const f = new Float32Array((N + 1) * (N + 1)), h = 0.85, reach = Math.ceil((3 * h) / (SIZE / N));
  for (const [x, y] of X) {
    const ci = Math.round(((x + HALF) / SIZE) * N), cj = Math.round(((y + HALF) / SIZE) * N);
    for (let j = Math.max(0, cj - reach); j <= Math.min(N, cj + reach); j++)
      for (let i = Math.max(0, ci - reach); i <= Math.min(N, ci + reach); i++) {
        const dx = (i / N) * SIZE - HALF - x, dy = (j / N) * SIZE - HALF - y;
        f[j * (N + 1) + i] += Math.exp(-(dx * dx + dy * dy) / (2 * h * h));
      }
  }
  let max = 0;
  for (const v of f) max = Math.max(max, v);
  for (let k = 0; k < f.length; k++) f[k] /= max;
  return f;
}

function sample(f, x, y) {
  const u = Math.min(N - 1e-3, Math.max(0, ((x + HALF) / SIZE) * N));
  const v = Math.min(N - 1e-3, Math.max(0, ((y + HALF) / SIZE) * N));
  const i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j, w = N + 1;
  return (
    f[j * w + i] * (1 - a) * (1 - b) + f[j * w + i + 1] * a * (1 - b) +
    f[(j + 1) * w + i] * (1 - a) * b + f[(j + 1) * w + i + 1] * a * b
  ) * LIFT;
}

const vert = /* glsl */ `
attribute float h;
uniform float uLift;
varying float vH;
varying vec2 vXZ;
void main() {
  vH = h; vXZ = position.xz;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position.x, h * uLift, position.z, 1.0);
}`;

const MAXC = 128;
// Territories: every fragment within θ of a centroid is painted as that centroid's
// territory. A mountain split by a border is a TS ordering mistake you can see.
const frag = /* glsl */ `
#define MAXC ${MAXC}
uniform vec3 uGround, uContour, uAcc, uSpur, uInk;
uniform float uBands, uHalf, uTint, uTheta, uOn, uAlt, uHover, uGrid;
uniform vec4 uC[MAXC]; // x, y, id (id >= 0 real/group, id < 0 spurious), growth 0..1 (set per frame in JS)
uniform int uN;
varying float vH;
varying vec2 vXZ;
void main() {
  float b = vH * uBands, f = fract(b), w = fwidth(b), e = min(f, 1.0 - f);
  float above = smoothstep(0.35, 0.9, b);
  float line = (1.0 - smoothstep(0.0, w * 1.1, e)) * above;
  float index = step(mod(floor(b + 0.5), 5.0), 0.5) * (1.0 - smoothstep(0.0, w * 2.2, e)) * above;
  float elev = smoothstep(0.0, 0.85, vH);
  vec3 col = mix(uGround, uContour, elev * 0.1);

  // Bloom. Territories open as one ripple from the middle of the sheet outward (spurious
  // ones last). A territory is its centroid's disc, growing to θ; points go to the disc
  // whose edge is nearest (signed distance), so growing territories push their borders
  // into place instead of being cut. At rest every disc is θ: plain nearest-centroid.
  float d1 = 1e4, d2 = 1e4, k1 = 0.0, k2 = 0.0, g1 = 1.0;
  for (int i = 0; i < MAXC; i++) {
    if (i >= uN) break;
    vec4 c = uC[i];
    float sd = distance(vXZ, c.xy) - uTheta * c.w;
    if (sd < d1) { d2 = d1; k2 = k1; d1 = sd; k1 = c.z; g1 = c.w; }
    else if (sd < d2) { d2 = sd; k2 = c.z; }
  }
  bool spur = k1 < -0.5;
  float fw = fwidth(d1);
  float fade = mix(0.25, 1.0, g1 * g1); // light while small, full as it lands: same clock as the size
  float inside = (1.0 - smoothstep(-fw, 0.0, d1)) * uOn * step(0.001, g1);
  vec3 tint = spur ? uSpur : mix(uAcc, uGround, mod(abs(k1), 2.0) < 0.5 ? 0.0 : uAlt);
  float strength = (0.2 + 0.7 * elev) * uTint;
  if (spur) strength *= step(0.5, fract((vXZ.x + vXZ.y) * 2.4)) * 0.9; // hatched: contested ground
  if (uHover > -0.5) strength *= abs(k1 - uHover) < 0.5 ? 1.25 : 0.35;
  col = mix(col, tint, inside * clamp(strength, 0.0, 1.0) * fade);

  vec2 gp = vXZ / 2.0;
  vec2 g = abs(fract(gp - 0.5) - 0.5) / fwidth(gp);
  col = mix(col, uContour, (1.0 - min(min(g.x, g.y), 1.0)) * uGrid);
  col = mix(col, uContour, max(line * 0.55, index * 0.9));

  // θ boundary, exactly to scale, and borders between different territories,
  // deepening on the same light-to-full clock as the fill
  float edge = (1.0 - smoothstep(0.0, fw * 1.6, abs(d1))) * uOn * step(0.001, g1);
  float bd = d2 - d1;
  float border = (1.0 - smoothstep(0.0, fwidth(bd) * 1.8, bd)) * inside * step(0.5, abs(k1 - k2));
  col = mix(col, spur ? uSpur : uAcc, edge * fade);
  col = mix(col, uInk, border * 0.9 * fade);

  float r = length(vXZ) / uHalf;
  gl_FragColor = vec4(col, 1.0 - smoothstep(0.6, 0.98, r));
  #include <colorspace_fragment>
}`;

/**
 * @param {HTMLElement} el host element; the canvas fills it
 * @param {(h: {i: number, x: number, y: number} | null) => void} onHover
 */
export async function createTerrain(el, onHover) {
  let THREE, renderer;
  try {
    for (const url of THREE_URLS) {
      try { THREE = await import(url); break; } catch { /* try the next CDN */ }
    }
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  } catch {
    return null;
  }
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  el.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 200);
  const world = new THREE.Group();
  scene.add(world);

  const geo = new THREE.PlaneGeometry(SIZE, SIZE, N, N).rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;
  const hAttr = new THREE.BufferAttribute(new Float32Array(pos.count), 1);
  geo.setAttribute("h", hAttr);
  const uniforms = {
    uGround: { value: new THREE.Color() }, uContour: { value: new THREE.Color() },
    uAcc: { value: new THREE.Color() }, uSpur: { value: new THREE.Color() }, uInk: { value: new THREE.Color() },
    uBands: { value: 22 }, uTint: { value: 0.9 }, uHalf: { value: HALF }, uLift: { value: LIFT },
    uTheta: { value: 3 }, uOn: { value: 0 }, uGrid: { value: 0.14 }, uAlt: { value: 0.15 }, uHover: { value: -1 },
    uC: { value: Array.from({ length: MAXC }, () => new THREE.Vector4()) }, uN: { value: 0 },
  };
  const mat = new THREE.ShaderMaterial({ vertexShader: vert, fragmentShader: frag, uniforms, transparent: true });
  world.add(new THREE.Mesh(geo, mat));

  // round dots: a small disc sprite instead of the default square
  const disc = document.createElement("canvas");
  disc.width = disc.height = 64;
  const dc = disc.getContext("2d");
  dc.beginPath(); dc.arc(32, 32, 28, 0, Math.PI * 2); dc.fillStyle = "#fff"; dc.fill();
  const dotMat = new THREE.PointsMaterial({ size: 0.2, map: new THREE.CanvasTexture(disc), alphaTest: 0.5, transparent: true, depthWrite: false });
  const dots = new THREE.Points(new THREE.BufferGeometry(), dotMat);
  world.add(dots);

  const marks = new THREE.Group();
  world.add(marks);
  const accMat = new THREE.MeshBasicMaterial();
  const spurMat = new THREE.MeshBasicMaterial({ wireframe: true });
  const poleMat = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.55 });
  const ghostMat = new THREE.PointsMaterial({ size: 0.24, transparent: true, opacity: 0.85, depthWrite: false });
  const linkMat = new THREE.LineBasicMaterial({ transparent: true });
  const pyramid = new THREE.ConeGeometry(0.24, 0.46, 3);
  // compile every mark's shader up front: the first TS spur, TSR ghost or TBSCAN link
  // would otherwise compile mid-bloom and stall a frame for ~100ms
  const warm = [
    new THREE.Mesh(pyramid, accMat), new THREE.Mesh(pyramid, spurMat), new THREE.Line(new THREE.BufferGeometry(), poleMat),
    new THREE.Points(new THREE.BufferGeometry(), ghostMat), new THREE.LineSegments(new THREE.BufferGeometry(), linkMat),
  ];
  marks.add(...warm);
  renderer.compile(scene, camera);
  marks.remove(...warm);

  // field morphing
  let field = new Float32Array((N + 1) * (N + 1));
  let from = field, to = field, morphStart = -2; // -2: the first setData applies instantly
  let points = [];
  let pending = null, shown = true;
  let growStart = -1, fit = 1, fitTo = 1;
  // each benchmark drops in with its own territory, on the same clock as the shader's bloom
  const risers = [];
  // bloom order: a ripple from the middle of the sheet outward, spurious centroids last
  const order = (c, spur) => Math.min(1, (Math.hypot(c[0], c[1]) / 11) * 0.75 + (spur ? 0.25 : 0));
  // one eased clock per territory drives its size, fill and benchmark together
  const grow = (g, ord) => 1 - Math.pow(1 - Math.min(1, Math.max(0, g * 1.6 - 0.6 * ord)), 3);
  const ords = [];
  const place = (g) => {
    const C = uniforms.uC.value;
    ords.forEach((o, i) => { C[i].w = grow(g, o); });
    for (const { m, pole, top, ord, s } of risers) {
      const e = grow(g, ord);
      m.position.y = top + (1 - e) * 1.4; pole.position.y = (1 - e) * 1.4;
      m.scale.setScalar(s * Math.max(e, 1e-3));
      m.visible = pole.visible = e > 1e-3;
    }
    const late = Math.min(1, Math.max(0, (g - 0.45) / 0.55)); // shuffle marks and links settle in after
    ghostMat.opacity = 0.85 * late; linkMat.opacity = late;
  };
  let groups = [];
  const pyramids = [];

  const applyField = (f) => {
    for (let k = 0; k < pos.count; k++) {
      const u = Math.round(((pos.getX(k) + HALF) / SIZE) * N), v = Math.round(((pos.getZ(k) + HALF) / SIZE) * N);
      hAttr.setX(k, f[v * (N + 1) + u]);
    }
    hAttr.needsUpdate = true;
    field = f;
    const d = new Float32Array(points.length * 3);
    points.forEach(([x, y], k) => d.set([x, sample(f, x, y) + 0.06, y], k * 3));
    dots.geometry.setAttribute("position", new THREE.BufferAttribute(d, 3));
  };

  const buildMarks = (r, th, bloom) => {
    marks.traverse((o) => { if (o !== marks && o.geometry && o.geometry !== pyramid) o.geometry.dispose(); });
    marks.clear(); pyramids.length = 0; risers.length = 0;
    // territories go to the shader
    const C = uniforms.uC.value;
    let n = 0;
    ords.length = 0;
    r.centroids.forEach((c, i) => { if (n < MAXC) { ords.push(order(c, false)); C[n++].set(c[0], c[1], r.groups[i], 1); } });
    r.spurious.forEach((c, j) => { if (n < MAXC) { ords.push(order(c, true)); C[n++].set(c[0], c[1], -1 - j, 1); } });
    uniforms.uN.value = n;
    groups = r.groups;
    uniforms.uHover.value = -1;
    uniforms.uTheta.value = th;
    uniforms.uAlt.value = r.links.length ? 0.5 : 0.18;
    const scale = r.centroids.length > 30 ? 0.6 : 1;
    const benchmark = (c, dashed, i) => {
      const top = sample(to, c[0], c[1]) + 0.75;
      const m = new THREE.Mesh(pyramid, dashed ? spurMat : accMat);
      m.position.set(c[0], top, c[1]);
      m.scale.setScalar(scale);
      m.rotation.x = Math.PI; // point down at the summit, like a survey marker
      m.userData.i = i;
      marks.add(m);
      const pole = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(c[0], top - 0.75, c[1]), new THREE.Vector3(c[0], top - 0.23 * scale, c[1])]),
        poleMat,
      );
      marks.add(pole);
      risers.push({ m, pole, top, ord: order(c, dashed), s: scale });
      return m;
    };
    r.centroids.forEach((c, i) => pyramids.push(benchmark(c, false, i)));
    r.spurious.forEach((c) => benchmark(c, true, -1));
    if (r.ghosts.length) {
      const g = new Float32Array(r.ghosts.length * 3);
      r.ghosts.forEach(([x, y], k) => g.set([x, sample(to, x, y) + 0.12, y], k * 3));
      const gg = new THREE.BufferGeometry();
      gg.setAttribute("position", new THREE.BufferAttribute(g, 3));
      marks.add(new THREE.Points(gg, ghostMat));
    }
    if (r.links.length) {
      const seg = [];
      for (const [a, b] of r.links) {
        const A = r.centroids[a], B = r.centroids[b];
        seg.push(new THREE.Vector3(A[0], sample(to, A[0], A[1]) + 0.25, A[1]), new THREE.Vector3(B[0], sample(to, B[0], B[1]) + 0.25, B[1]));
      }
      marks.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(seg), linkMat));
    }
    // dragging θ updates in place; a new algorithm, sheet or order blooms in
    uniforms.uOn.value = 1;
    if (!bloom || reduced) { growStart = -1; place(1); }
    else { growStart = performance.now(); place(0); }
  };

  // sizing: on wide screens push the terrain right of the copy
  const resize = () => {
    const w = el.clientWidth, h = el.clientHeight, wide = w > 960;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // narrow boxes: back the camera off until the sheet (about ±11.5 units) fits the width
    const k = wide ? 1 : Math.max(1, 11.5 / (Math.tan(Math.PI / 12) * camera.aspect) / Math.hypot(27, 27));
    camera.position.set(0, wide ? 25 : 27 * k, wide ? 30 : 27 * k);
    camera.lookAt(0, 0, 0);
    if (wide) {
      // centre the terrain in the space right of the copy, measured on the capped content box
      const cs = getComputedStyle(document.documentElement), rem = parseFloat(cs.fontSize) || 16;
      const cw = Math.min(w, (parseFloat(cs.getPropertyValue("--hero-max")) || 96) * rem);
      const target = (w - cw) / 2 + cw * (0.72 + 0.05 * Math.min(1, Math.max(0, (w - 1440) / 400)));
      camera.setViewOffset(w, h, -(target - w / 2), -h * 0.03, w, h);
    } else camera.clearViewOffset();
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(el);
  resize();

  // drag to rotate, with inertia
  let yaw = -0.35, vel = 0, dragging = false, lastX = 0, tilt = 0, targetTilt = 0;
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  let hovered = -1;
  el.addEventListener("pointerdown", (e) => { dragging = true; lastX = e.clientX; el.setPointerCapture(e.pointerId); });
  el.addEventListener("pointerup", () => { dragging = false; });
  el.addEventListener("pointermove", (e) => {
    const b = el.getBoundingClientRect();
    if (dragging) { vel = (e.clientX - lastX) * 0.005; yaw += vel; lastX = e.clientX; }
    targetTilt = ((e.clientY - b.top) / b.height - 0.5) * 0.12;
    ndc.set(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObjects(pyramids, false)[0];
    const i = hit ? hit.object.userData.i : -1;
    if (i !== hovered) {
      hovered = i;
      uniforms.uHover.value = i < 0 ? -1 : groups[i];
      el.style.cursor = i >= 0 ? "pointer" : dragging ? "grabbing" : "grab";
    }
    onHover(i >= 0 ? { i, x: e.clientX - b.left, y: e.clientY - b.top } : null);
  });
  el.addEventListener("pointerleave", () => { hovered = -1; uniforms.uHover.value = -1; onHover(null); });

  let visible = true;
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(el);

  const ease = (t) => 1 - Math.pow(1 - Math.min(1, t), 3);
  const tick = (now) => {
    requestAnimationFrame(tick);
    if (!visible || document.hidden) return;
    if (morphStart >= 0) {
      const raw = (now - morphStart) / 1000, t = ease(raw), f = new Float32Array(to.length);
      for (let k = 0; k < f.length; k++) f[k] = from[k] + (to[k] - from[k]) * t;
      applyField(f);
      // hand off to the bloom while the surface is still settling its last few percent, no dead pause
      if (raw >= 0.55 && !shown) {
        shown = true; marks.visible = true;
        if (pending) { buildMarks(pending.r, pending.theta, pending.bloom); pending = null; }
      }
      if (raw >= 1) morphStart = -1;
    }
    if (growStart >= 0) {
      const g = Math.min(1, (now - growStart) / 2200);
      place(g);
      if (g >= 1) growStart = -1;
    }
    if (!dragging) { vel *= 0.94; yaw += vel + (reduced ? 0 : 0.0007); }
    tilt += (targetTilt - tilt) * 0.05;
    fit += (fitTo - fit) * (reduced ? 1 : 0.06);
    world.scale.setScalar(fit);
    world.rotation.set(tilt, yaw, 0);
    renderer.render(scene, camera);
  };
  requestAnimationFrame(tick);

  return {
    setData(X) {
      points = X;
      // fit wide datasets (the spirals) inside the same footprint as the blobs
      let ext = 0;
      for (const [x, y] of X) ext = Math.max(ext, Math.hypot(x, y));
      fitTo = Math.min(1, 8.8 / ext);
      const next = densityField(X);
      if (reduced || morphStart === -2) { applyField(next); from = to = next; morphStart = -1; return; }
      from = field; to = next; morphStart = performance.now(); shown = false;
      marks.visible = false;
      uniforms.uOn.value = 0;
    },
    setRun(r, th, bloom) {
      if (!shown) pending = { r, theta: th, bloom: true };
      else buildMarks(r, th, bloom);
    },
    setPalette(p) {
      uniforms.uGround.value.set(p.ground);
      uniforms.uContour.value.set(p.contour);
      uniforms.uAcc.value.set(p.acc);
      uniforms.uTint.value = p.tint;
      uniforms.uGrid.value = p.grid;
      uniforms.uSpur.value.set(p.spur);
      uniforms.uInk.value.set(p.ink);
      dotMat.color.set(p.ink);
      accMat.color.set(p.acc);
      spurMat.color.set(p.spur);
      poleMat.color.set(p.ink);
      ghostMat.color.set(p.acc);
      linkMat.color.set(p.acc);
    },
  };
}
