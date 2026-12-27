/* Reads the small data files made by compact.mjs and draws a run on a canvas. The start page and the explorer both use it. */

const kept = new Map(), lost = () => { const note = document.querySelector('#lost'); if (note) note.hidden = false; };   // says that a file did not arrive, instead of an empty drawing
const once = (url, read) => {
  if (!kept.has(url)) { const p = fetch(url).then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return read(r); }); kept.set(url, p); p.catch(() => { kept.delete(url); lost(); }); }
  return kept.get(url);
};

/* Partner of every cell at the next level, for shapes whose branches differ a little in size from level to level.
   a and b list the ramps of pseudotime [first, last, cells] of both levels: the stem, then each branch. Cells of a branch keep their order;
   the few that a branch has too many are spread evenly and go to the branches that have too few, matched by pseudotime. */
export function pairs(a, b) {
  const to = [], spare = [], free = []; let i = 0, j = 0;
  a.forEach(([t0, t1, n], r) => {
    const [u0, u1, m] = b[r], k = Math.abs(n - m), out = new Set(Array.from({ length: k }, (_, x) => Math.floor((x + .5) * Math.max(n, m) / k)));
    let p = 0, q = 0;
    while (p < n || q < m) {
      if (n > m && out.has(p)) { spare.push([t0 + (t1 - t0) * p / (n - 1), i + p]); p++; }
      else if (m > n && out.has(q)) { free.push([u0 + (u1 - u0) * q / (m - 1), j + q]); q++; }
      else to[i + p++] = j + q++;
    }
    i += n; j += m;
  });
  const early = (x, y) => x[0] - y[0]; spare.sort(early); free.sort(early); spare.forEach(([, p], x) => { to[p] = free[x][1]; });
  return to;
}

/* runs.json, with pseudotime and type of every cell written out, and the function that fetches the maps of a shape when they are needed. */
export async function open(base) {
  const d = await once(base + 'runs.json', (r) => r.json()); if (d.maps) return d;
  const n = d.cells, last = d.levels - 1;
  for (const s of d.shapes) {
    s.names = [...new Set(s.types.flat().map((t) => t[0]))];
    const time = s.time.map((ramps) => { const a = new Float32Array(n); let i = 0; for (const [u, v, c] of ramps) for (let k = 0; k < c; k++) a[i++] = u + (v - u) * k / (c - 1); return a; });
    const type = s.types.map((blocks) => { const a = new Uint8Array(n); let i = 0; for (const [name, c] of blocks) { a.fill(s.names.indexOf(name), i, i + c); i += c; } return a; });
    s.timeAt = (l) => time[time.length > 1 ? l : 0]; s.typeAt = (l) => type[type.length > 1 ? l : 0];
    s.pair = s.time.length > 1 ? s.time.slice(1).map((t, l) => pairs(s.time[l], t)) : null;
    s.value = (m, pos) => { const a = Math.min(last - 1, Math.floor(pos)), v = s.metrics[m]; return v[a] + (v[a + 1] - v[a]) * (pos - a); };
  }
  d.shape = (key) => d.shapes.find((s) => s.key === key);
  d.maps = (key, map) => once(`${base}${map}/${key}.bin`, async (r) => {          // 0..1 over the frame, y down
    const b = new Uint8Array(await r.arrayBuffer()), m = d.levels * n * 2, out = new Float32Array(m);
    for (let i = 0; i < m; i++) out[i] = (b[i] * 4 + (b[m + (i >> 2)] >> ((i & 3) * 2) & 3)) / 1023;
    return out;
  });
  return d;
}

/* The cells of a shape at a position of the slider, also between two levels: x, y, time, type of each cell. */
export function cellsAt(s, maps, pos, out = { xy: new Float32Array(1000), time: new Float32Array(500), type: new Uint8Array(500) }) {
  const n = 500, a = Math.min(18, Math.floor(pos)), k = pos - a, A = a * n * 2, B = A + n * 2, pair = k ? s.pair?.[a] : null, l = k < .5 ? a : a + 1, T = s.timeAt(l), Y = s.typeAt(l);
  for (let i = 0; i < n; i++) {
    const j = pair ? pair[i] : i, c = l === a ? i : j;
    out.xy[2 * i] = maps[A + 2 * i] * (1 - k) + maps[B + 2 * j] * k; out.xy[2 * i + 1] = maps[A + 2 * i + 1] * (1 - k) + maps[B + 2 * j + 1] * k;
    out.time[i] = T[c]; out.type[i] = Y[c];
  }
  return out;
}

/* ---- colours, read from the style sheet so that light and dark follow the page */
const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
export function colours(el) {
  const css = getComputedStyle(el), v = (n) => css.getPropertyValue(n).trim(), stops = [0, 1, 2, 3, 4, 5].map((i) => rgb(v('--t' + i)));
  const time = Array.from({ length: 65 }, (_, i) => { const p = i / 64 * 5, a = Math.min(4, Math.floor(p)); return `rgb(${stops[a].map((x, c) => Math.round(x + (stops[a + 1][c] - x) * (p - a)))})`; });
  return { time, types: [0, 1, 2, 3, 4, 5].map((i) => v('--c' + i)), ink: v('--ink'), soft: v('--soft'), line: v('--line'), strong: v('--strong'), panel: v('--panel'), paper: v('--paper'), metric: v('--metric') };
}
/* Branches: one colour each, early cells in a lighter shade; the stem is grey. Other shapes: one colour per type, in the order of the path. */
export function typeColour(s, c, i) {
  if (s.kind !== 'branching') return [c.types[i % 6], 1];
  return i === 0 ? [c.strong, 1] : [c.types[(i - 1 >> 1) % 6], (i - 1) % 2 ? 1 : .55];
}
export function sheet(canvas, w, h = w) {                      // a canvas at the resolution of the screen
  const r = Math.min(3, devicePixelRatio || 1), W = Math.round(w * r), H = Math.round(h * r); if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const x = canvas.getContext('2d'); x.setTransform(r, 0, 0, r, 0, 0); x.clearRect(0, 0, w, h); return x;
}

/* Cells are drawn in a fixed mixed order, so that the last turn of a ring does not cover the turns before it. */
const mixed = Array.from({ length: 500 }, (_, i) => i * 193 % 500);

/* One map. Where cells lie apart, each keeps a thin rim in the ground colour; where they follow each other closely they join to a line. */
export function drawCells(x, size, s, cells, c, { by = 'time', r = 3.6, margin = .05, only } = {}) {
  const { xy, time, type } = cells, n = time.length, m = r + size * margin, w = size - 2 * m;
  for (const i of mixed) {
    const a = m + xy[2 * i] * w, b = m + xy[2 * i + 1] * w, j = i + 1 < n ? i + 1 : i - 1, u = m + xy[2 * j] * w - a, v = m + xy[2 * j + 1] * w - b;
    const [fill, alpha] = by === 'time' ? [c.time[Math.round(time[i] * 64)], 1] : typeColour(s, c, type[i]), dim = only && !only(i);
    const rim = Math.min(1, (Math.hypot(u, v) / r - 2) / 4); if (rim > 0) { x.globalAlpha = dim ? .3 * rim : rim; x.fillStyle = c.panel; x.beginPath(); x.arc(a, b, r + .9, 0, 7); x.fill(); }
    x.globalAlpha = dim ? .12 : alpha; x.fillStyle = fill; x.beginPath(); x.arc(a, b, r, 0, 7); x.fill();
  }
  x.globalAlpha = 1;
  if (by === 'type' && s.kind === 'discrete') {                 // the number of a type stands in the middle of its cells
    const at = s.names.map(() => [0, 0, 0]); for (let i = 0; i < n; i++) { const t = at[type[i]]; t[0] += xy[2 * i]; t[1] += xy[2 * i + 1]; t[2]++; }
    x.font = `700 ${Math.max(14, Math.round(size * .038))}px Atkinson, sans-serif`; x.textAlign = 'center'; x.textBaseline = 'middle'; x.lineJoin = 'round'; x.lineWidth = 5; x.strokeStyle = c.panel; x.fillStyle = c.ink;
    at.forEach(([u, v, k], t) => { const a = m + u / k * w, b = m + v / k * w, text = s.names[t].replace(/\D+/, ''); x.strokeText(text, a, b); x.fillText(text, a, b); });
  }
}
/* What the colours of the cell types mean, as [name, colour, opacity]. A branch is listed once, in the colour of its late cells; its early cells are paler. */
export function typeKey(s, c) {
  return s.names.map((n, i) => [n, ...typeColour(s, c, i)]).filter(([n]) => !/, early$/.test(n)).map(([n, f, a]) => [n.replace(', late', ''), f, a]);
}
/* The same at the size of a stamp. */
export function drawSmall(x, size, { xy, time }, c, m = size * .1, r = Math.max(1.3, size * .026)) {
  const w = size - 2 * m - r;
  for (const i of mixed) { x.fillStyle = c.time[Math.round(time[i] * 64)]; x.fillRect(m + xy[2 * i] * w, m + xy[2 * i + 1] * w, r, r); }
}
