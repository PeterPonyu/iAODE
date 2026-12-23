/* The slider on the start page: 16 shapes, 20 levels of continuity, 500 cells. Data and drawing come from the explorer (explorer/runs.js). */
import { open, cellsAt, colours, typeKey, drawCells, drawSmall, sheet } from '../explorer/runs.js';

const $ = (q, el = document) => el.querySelector(q), box = $('#glide'), pick = $('.pick', box), big = $('.map canvas', box), name = $('.map h2', box), key = $('.key', box), read = $('.read', box);
const slider = $('#c'), value = $('.dial output', box), ends = box.querySelectorAll('.ends span'), play = $('.play', box), still = matchMedia('(prefers-reduced-motion: reduce)');
const more = $('#more'); more.dataset.to = more.getAttribute('href');
const NAMES = { spectral_decay: 'Spectral decay', anisotropy: 'Anisotropy', participation_ratio: 'Participation ratio', trajectory_directionality: 'Trajectory directionality', manifold_dimensionality: 'Manifold dimensionality', noise_resilience: 'Noise resilience' };

const d = await open(new URL('../explorer/data/', import.meta.url).href), last = d.levels - 1;
let now = d.shape('clusters-fork-8'), pos = 0, want = 0, by = 'time', c = colours(box), playing = 0;

/* ---- the 16 shapes */
const small = new Map();
const tile = (key) => {
  const s = d.shape(key), b = document.createElement('button'), n = key.match(/\d+/); b.type = 'button'; b.setAttribute('aria-label', s.name);
  b.innerHTML = `<canvas aria-hidden="true"></canvas>${n ? `<span aria-hidden="true">${n[0]}</span>` : ''}`; b.onclick = () => choose(s); small.set(s, { b, canvas: b.firstChild }); return b;
};
const group = (text, range, tiles) => { const g = document.createElement('div'); g.innerHTML = `<b>${text} <span>${range}</span></b>`; g.append(...tiles); pick.append(g); }, gap = () => document.createElement('span');
group('Clusters that join', '0 to 1', [8, 10, 12].flatMap((k) => ['line', 'fork', 'ring'].map((t) => tile(`clusters-${t}-${k}`))));
group('Paths', '0.85 to 0.99', [2, 3, 4].flatMap((k) => [k === 2 ? tile('line') : gap(), tile(`branches-${k}`), tile(`ring-${k}`)]));

/* ---- the six metrics */
const lines = d.metrics.map((m, i) => { const p = document.createElement('div'); p.className = 'metric'; p.innerHTML = `<span>${NAMES[m]}</span><output></output><canvas aria-hidden="true"></canvas>`; read.append(p); return { i, out: $('output', p), canvas: $('canvas', p) }; });

const buffer = cellsAt(now, new Float32Array(40000), 0), maps = {};
const level = () => Math.round(pos);
function draw() {
  const w = big.clientWidth;
  if (maps[now.key]) drawCells(sheet(big, w), w, now, cellsAt(now, maps[now.key], pos, buffer), c, { by, r: Math.max(3, w * .0098) });
  for (const [s, t] of small) if (maps[s.key]) { const v = t.canvas.clientWidth; drawSmall(sheet(t.canvas, v), v, cellsAt(s, maps[s.key], pos), c); }
  const same = d.shapes.filter((s) => (s.kind === 'discrete') === (now.kind === 'discrete'));
  for (const { i, out, canvas } of lines) {
    const W = canvas.clientWidth, H = canvas.clientHeight, x = sheet(canvas, W, H), X = (l) => 5 + (W - 10) * l / last, Y = (v) => H - 5 - (H - 10) * v;
    x.strokeStyle = c.line; x.lineWidth = 1; for (const v of [0, 1]) { x.beginPath(); x.moveTo(0, Y(v) + .5); x.lineTo(W, Y(v) + .5); x.stroke(); }
    const path = (s) => { x.beginPath(); s.metrics[i].forEach((v, l) => x[l ? 'lineTo' : 'moveTo'](X(l), Y(v))); x.stroke(); };
    x.lineJoin = 'round'; x.strokeStyle = c.strong; x.globalAlpha = .45; same.forEach((s) => s !== now && path(s)); x.globalAlpha = 1;
    x.strokeStyle = c.metric; x.lineWidth = 2.6; path(now);
    x.beginPath(); x.arc(X(pos), Y(now.value(i, pos)), 6, 0, 7); x.fillStyle = c.panel; x.fill(); x.beginPath(); x.arc(X(pos), Y(now.value(i, pos)), 4.6, 0, 7); x.fillStyle = c.ink; x.fill();
    out.textContent = now.metrics[i][level()].toFixed(2);
  }
  value.textContent = now.continuity[level()].toFixed(3); slider.value = pos;
  more.href = `${more.dataset.to}?a=${now.key}@${+now.continuity[level()].toFixed(3)}${by === 'type' ? '&colour=type' : ''}`;
  slider.setAttribute('aria-valuetext', `continuity ${now.continuity[level()].toFixed(3)}, level ${level() + 1} of ${d.levels}`);
}
let frame = 0, then = 0;
function step(t) {
  const dt = Math.min(50, t - then || 16); then = t;
  if (playing > 0) { want = pos = Math.min(last, pos + dt / playing * last); if (pos === last) stop(); }
  else if (playing) { want = pos = Math.min(7, pos + (.35 + 1.3 * pos / 7 * (1 - pos / 7) * 2) * dt * 7 / -playing); if (pos === 7) stop(); }
  else { pos += (want - pos) * (1 - Math.exp(-dt / 70)); if (Math.abs(want - pos) < .004) pos = want; }
  draw(); frame = playing || pos !== want ? requestAnimationFrame(step) : 0;
}
const go = () => { if (still.matches && !playing) { pos = want; draw(); } else if (!frame) { then = performance.now(); frame = requestAnimationFrame(step); } };
const stop = () => { playing = 0; want = Math.round(pos); play.setAttribute('aria-pressed', 'false'); };

function legend() {
  if (by === 'time') key.innerHTML = '<span>early <i class="ramp"></i> late in pseudotime</span>';
  else if (now.kind === 'discrete') key.textContent = 'Each number is a cell type, in the order of the path.';
  else key.innerHTML = typeKey(now, c).map(([n, f, a]) => `<span><i style="background:${f};opacity:${a}"></i>${n}</span>`).join('') + (now.kind === 'branching' ? '<span>paler: early</span>' : '');
}
async function choose(s) {
  now = s; name.textContent = s.name; for (const [x, t] of small) t.b.setAttribute('aria-pressed', x === s);
  const discrete = s.kind === 'discrete'; ends[0].textContent = discrete ? '0: separate clusters' : '0.85: noisy'; ends[1].textContent = discrete ? '1: one continuum' : '0.99: almost no noise';
  legend(); maps[s.key] ||= await d.maps(s.key, 'pca'); draw();
}
slider.addEventListener('input', () => { playing = 0; play.setAttribute('aria-pressed', 'false'); want = +slider.value; go(); });
slider.addEventListener('change', () => { want = Math.round(want); go(); });
slider.addEventListener('keydown', (e) => { const by = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 5, PageDown: -5, Home: -99, End: 99 }[e.key]; if (!by) return; e.preventDefault(); stop(); want = Math.max(0, Math.min(last, Math.round(want) + by)); go(); });
for (const b of box.querySelectorAll('[data-by]')) b.onclick = () => { by = b.dataset.by; for (const o of box.querySelectorAll('[data-by]')) o.setAttribute('aria-pressed', o === b); legend(); draw(); };
play.addEventListener('click', () => { if (playing > 0) { stop(); return; } if (pos > last - .5) pos = want = 0; playing = 5200; play.setAttribute('aria-pressed', 'true'); go(); });
const repaint = () => { c = colours(box); legend(); draw(); }; addEventListener('zf-theme', repaint); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', repaint);
new ResizeObserver(draw).observe(box);

/* The page opens with a short glide out of the separate clusters. ?at=<shape>@<level> opens at that place, without it. */
const [key0, at0] = (new URLSearchParams(location.search).get('at') || '').split('@'); pos = want = d.shape(key0) ? Math.max(0, Math.min(last, Math.round(+at0) || 0)) : still.matches ? 7 : 0;
await choose(d.shape(key0) || now); if (!d.shape(key0) && !still.matches) setTimeout(() => { if (!playing && want === 0) { playing = -2600; go(); } }, 700);
for (const s of d.shapes) d.maps(s.key, 'pca').then((m) => { maps[s.key] = m; draw(); });

/* ---- all public files by species */
const files = $('#files');
new IntersectionObserver(async (seen, me) => {
  if (!seen.some((e) => e.isIntersecting)) return; me.disconnect();
  const { load, swarm } = await import('../datasets/files.js'), { axis, files: all } = await load(), of = (name, test) => { const items = all.filter(test); return { name, note: `${items.length} files`, items }; };
  const rows = [of('Mouse', (f) => f.species === 'Mouse'), of('Human', (f) => f.species === 'Human'), of('Zebrafish, planarian, chicken, Drosophila', (f) => !/Mouse|Human/.test(f.species))];
  $('#files canvas').setAttribute('aria-label', `All ${all.length} files by number of cells. ${rows.map((r) => `${r.name}: ${r.note}.`).join(' ')}`);
  swarm(files, { rows, axis, ticks: [100, 1000, 10000, 100000], limit: 58, base: files.dataset.base });
}, { rootMargin: '600px' }).observe(files);

/* ---- copy the reference */
for (const b of document.querySelectorAll('[data-copy]')) b.onclick = async () => { const t = b.textContent; try { await navigator.clipboard.writeText($(b.dataset.copy).textContent); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren($(b.dataset.copy)); b.textContent = 'Selected, press Ctrl+C'; } setTimeout(() => { b.textContent = t; }, 1800); };
