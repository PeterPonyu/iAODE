/* Small data files for the pages, made from the 320 saved runs in public/data/chunks/ (35 MB).

   node compact.mjs <target folder>       (build.mjs calls it; it takes a few seconds and needs no package)

   What it writes:
     runs.json         the 16 shapes: identifiers, continuity, the six metrics, pseudotime and cell types of all runs
     pca/<shape>.bin   the PCA maps of the 20 runs of one shape, 25 000 bytes (16 shapes: 400 000 bytes)
     umap/<shape>.bin  the same for UMAP
     runs/<id>.json    every run on its own, cut out of the saved file without a change
     metrics.csv       one line per run: shape, continuity, six metrics

   What it does to the maps: PCA and UMAP leave the direction of their axes open, so the maps of neighbouring levels can be
   turned or mirrored against each other. Here every map is turned (and mirrored if needed) onto the map of the next higher level
   by a rigid Procrustes fit, starting from the highest level, and scaled to fill the same frame. Nothing else is changed:
   distances inside a map keep their proportions, and "half" in runs.json says how many units half a frame is wide.

   Cells keep the order of the saved files. In 13 shapes cell i has the same pseudotime and type at all 20 levels.
   In the three branching shapes the number of cells per branch changes a little from level to level; pairs() in src/runs.js
   finds the partner of a cell by branch and pseudotime, and the fit below uses the same pairs.

   Format of a .bin file: 20 levels x 500 cells x (x, y), 10 bits per number, x to the right and y down, 0..1023 over the frame.
   First the upper 8 bits of all 20 000 numbers, one byte each, then the lower 2 bits, four numbers to a byte, lowest first. */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { pairs } from './src/runs.js';

const HERE = path.dirname(fileURLToPath(import.meta.url)), DATA = path.join(HERE, 'public', 'data');
export const LEVELS = 20, CELLS = 500;
export const METRICS = ['spectral_decay', 'anisotropy', 'participation_ratio', 'trajectory_directionality', 'manifold_dimensionality', 'noise_resilience'];
/* A metric with six decimals. The pages show two of them, and these must be the ones that the saved value rounds to. */
const value = (v) => { const u = +v.toFixed(6); if (u.toFixed(2) !== v.toFixed(2)) throw new Error(`${v} would be shown as ${u.toFixed(2)}`); return u; };

/* The 16 shapes in the order of the pages. */
const SHAPES = [
  ['line', 'Line', (p) => p.trajectory_type === 'linear'],
  ...[2, 3, 4].map((n) => [`branches-${n}`, `${n} branches`, (p) => p.trajectory_type === 'branching' && p.n_branches === n]),
  ...[2, 3, 4].map((n) => [`ring-${n}`, `Ring, ${n} turns`, (p) => p.trajectory_type === 'cyclic' && p.n_cycles === n]),
  ...[['linear', 'line', 'line'], ['branching', 'fork', 'fork'], ['cyclic', 'ring', 'ring']].flatMap(([target, key, word]) =>
    [8, 10, 12].map((k) => [`clusters-${key}-${k}`, `${k} clusters to a ${word}`, (p) => p.trajectory_type === 'discrete' && p.target_trajectory === target && p.n_clusters === k])),
];

/* The text of every run in a chunk file, exactly as saved. */
function cut(text) {
  const out = []; let depth = 0, from = 0, quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) { if (c === '\\') i++; else if (c === '"') quoted = false; continue; }
    if (c === '"') quoted = true;
    else if (c === '{' || c === '[') { if (++depth === 2) from = i; }
    else if ((c === '}' || c === ']') && --depth === 1) out.push(text.slice(from, i + 1));
  }
  return out;
}

function load() {
  const runs = [];
  for (const f of fs.readdirSync(path.join(DATA, 'chunks')).filter((f) => /^chunk_\d+\.json$/.test(f)).sort((a, b) => parseInt(a.slice(6)) - parseInt(b.slice(6))))
    for (const text of cut(fs.readFileSync(path.join(DATA, 'chunks', f), 'utf8'))) runs.push({ text, ...JSON.parse(text) });
  return runs;
}

/* ---- pseudotime and types as runs of equal steps */
function ramps(time) {                               // [first, last, number of cells], a new one wherever time falls back or repeats
  const out = []; let from = 0;
  for (let i = 1; i <= time.length; i++) if (i === time.length || time[i] <= time[i - 1]) { out.push([time[from], time[i - 1], i - from]); from = i; }
  return out;
}
function blocks(names) {                             // [name, number of cells]
  const out = []; for (const n of names) if (out.length && out.at(-1)[0] === n) out.at(-1)[1]++; else out.push([n, 1]);
  return out;
}

/* ---- alignment: the rotation, with or without a mirror, that brings map a (centred) closest to map b (centred) */
const mean = (m) => { let x = 0, y = 0; for (const p of m) { x += p[0]; y += p[1]; } return [x / m.length, y / m.length]; };
const centre = (m) => { const [x, y] = mean(m); return m.map((p) => [p[0] - x, p[1] - y]); };
function turnOnto(a, b, pair) {
  let xx = 0, xy = 0, yx = 0, yy = 0;
  a.forEach(([x, y], i) => { const [u, v] = b[pair ? pair[i] : i]; xx += x * u; xy += x * v; yx += y * u; yy += y * v; });
  const plain = Math.hypot(xx + yy, xy - yx), mirror = Math.hypot(xx - yy, xy + yx) > plain, s = mirror ? -1 : 1;
  const angle = Math.atan2(xy - s * yx, xx + s * yy), c = Math.cos(angle), d = Math.sin(angle);
  return a.map(([x, y]) => [x * c - s * y * d, x * d + s * y * c]);
}

/* The highest level sets the direction: early cells on the left; a ring starts at the top and runs clockwise. */
function direct(map, time, ring, turns) {
  if (ring) {
    const n = Math.max(4, Math.round(CELLS / turns / 40)), at = (from) => mean(map.slice(from, from + n)), [x, y] = at(0), a = Math.PI / 2 - Math.atan2(y, x), c = Math.cos(a), s = Math.sin(a);
    const m = map.map(([u, v]) => [u * c - v * s, u * s + v * c]), quarter = m[Math.round(CELLS / turns / 4)][0];
    return m.map(([u, v]) => [quarter < 0 ? -u : u, v]);
  }
  let left = 0, middle = 0; map.forEach(([x, y], i) => { left += x * (time[i] - .5); middle += y * (Math.abs(time[i] - .5) < .2 ? 1 : 0); });
  return map.map(([x, y]) => [left < 0 ? -x : x, middle < 0 ? -y : y]);
}

/* A steady frame for the 20 maps of a shape: middle and half width follow the maps slowly, and every cell stays inside. */
function frames(maps, steady) {
  const box = maps.map((m) => { const x = m.map((p) => p[0]), y = m.map((p) => p[1]), a = [Math.min(...x), Math.max(...x), Math.min(...y), Math.max(...y)]; return [(a[0] + a[1]) / 2, (a[2] + a[3]) / 2, Math.max(a[1] - a[0], a[3] - a[2]) / 2]; });
  if (!steady) return box;
  const smooth = box.map((_, l) => { const near = box.map((b, k) => [b, Math.exp(-((k - l) ** 2) / 8)]), w = near.reduce((s, n) => s + n[1], 0); return [0, 1, 2].map((j) => near.reduce((s, [b, k]) => s + b[j] * k, 0) / w); });
  const need = maps.map((m, l) => Math.max(...m.map((p) => Math.max(Math.abs(p[0] - smooth[l][0]), Math.abs(p[1] - smooth[l][1])))) / smooth[l][2]);
  return smooth.map((f, l) => [f[0], f[1], f[2] * Math.max(1, need[l])]);
}

function pack(maps, frame) {
  const n = LEVELS * CELLS * 2, out = new Uint8Array(n + n / 4); let i = 0;
  maps.forEach((m, l) => { const [cx, cy, h] = frame[l]; for (const [x, y] of m) for (const v of [(x - cx) / h, (cy - y) / h]) { const u = Math.max(0, Math.min(1023, Math.round((v + 1) * 511.5))); out[i] = u >> 2; out[n + (i >> 2)] |= (u & 3) << ((i & 3) * 2); i++; } });
  return out;
}

export function compact(target) {
  const runs = load(), used = new Set(), shapes = [], rows = [];
  for (const d of ['pca', 'umap', 'runs']) fs.mkdirSync(path.join(target, d), { recursive: true });
  for (const r of runs) fs.writeFileSync(path.join(target, 'runs', r.id + '.json'), r.text + '\n');

  for (const [key, name, test] of SHAPES) {
    const of = runs.filter((r) => test(r.parameters)).sort((a, b) => a.parameters.continuity - b.parameters.continuity); of.forEach((r) => used.add(r.id));
    if (of.length !== LEVELS || of.some((r) => r.metadata.pseudotime.length !== CELLS)) throw new Error(`${key}: ${of.length} runs`);
    const kind = of[0].parameters.trajectory_type, branching = kind === 'branching', ring = kind === 'cyclic' || of[0].parameters.target_trajectory === 'cyclic';
    /* The saved branch numbers are drawn at random and listed apart from the cells, so they do not say on which branch a cell lies.
       The order of the cells does: first the stem, then one branch after the other, each with its own ramp of pseudotime. */
    const time = of.map((r) => ramps(r.metadata.pseudotime)), types = of.map((r) => blocks(r.metadata.cell_types.map((t) => t.replace(/^Branch\d+_/, ''))));
    if (branching) time.forEach((t, l) => { let b = 0; types[l] = []; t.forEach(([, , n], j) => { const names = blocks(of[l].metadata.cell_types.slice(b, b + n).map((s) => s.replace(/^Branch\d+_/, ''))); names.forEach(([s, m]) => types[l].push([j ? `Branch ${j}, ${s.toLowerCase()}` : s, m])); b += n; }); });
    const same = (a) => a.every((x) => JSON.stringify(x) === JSON.stringify(a[0])); if (!branching && !(same(time) && same(types))) throw new Error(`${key}: cells differ between levels`);
    const pair = branching ? time.slice(1).map((_, l) => pairs(time[l], time[l + 1])) : null;

    const half = {};
    for (const map of ['pca', 'umap']) {
      const maps = of.map((r) => centre(r.embeddings[map])), top = LEVELS - 1;
      maps[top] = direct(maps[top], of[top].metadata.pseudotime, ring && map === 'pca', of[0].parameters.n_cycles || 1);
      for (let l = top - 1; l >= 0; l--) maps[l] = turnOnto(maps[l], maps[l + 1], pair && pair[l]);
      const frame = frames(maps, map === 'pca'); half[map] = frame.map((f) => +f[2].toPrecision(4));
      fs.writeFileSync(path.join(target, map, key + '.bin'), pack(maps, frame));
    }
    const short = (a) => a.map((x) => x.map((v) => typeof v === 'number' ? +v.toFixed(6) : v));
    shapes.push({ key, name, kind, ids: of.map((r) => r.id), continuity: of.map((r) => +r.parameters.continuity.toFixed(6)), metrics: METRICS.map((m) => of.map((r) => value(r.metrics[m]))),
      time: (branching ? time : time.slice(0, 1)).map(short), types: (branching ? types : types.slice(0, 1)).map((t) => t.map(([n, c]) => [n.replace('_', ' '), c])), half });
    of.forEach((r) => rows.push([r.id, name, r.parameters.continuity, ...METRICS.map((m) => r.metrics[m])]));
  }
  if (used.size !== runs.length) throw new Error(`${runs.length - used.size} runs belong to no shape`);
  fs.writeFileSync(path.join(target, 'runs.json'), JSON.stringify({ levels: LEVELS, cells: CELLS, metrics: METRICS, shapes }));
  fs.writeFileSync(path.join(target, 'metrics.csv'), [['id', 'shape', 'continuity', ...METRICS], ...rows].map((r) => r.map((v) => /,/.test(v) ? `"${v}"` : v).join(',')).join('\n') + '\n');
  return { runs: runs.length, shapes };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const target = process.argv[2]; if (!target) throw new Error('node compact.mjs <target folder>');
  const { runs } = compact(path.resolve(target)); console.log(`${runs} runs, ${SHAPES.length} shapes`);
}
