/* The files of the collection as dots along a number line, one dot per file, packed side by side.
   Used by the start page (by species), the study pages (one study among the others) and the statistics page. */
let got;
const lost = () => { for (const canvas of document.querySelectorAll('.swarm canvas')) canvas.replaceWith(Object.assign(document.createElement('p'), { textContent: 'The drawing did not load. Load the page again to see it.' })); };
export const load = () => got ||= fetch(new URL('files.json', import.meta.url)).then((r) => { if (!r.ok) throw new Error(`files.json: ${r.status}`); return r.json(); }).then((d) => ({ ...d, files: d.files.map(([s, cells, sp, acc, features]) => ({ gse: d.studies[s][0], assay: d.studies[s][1], title: d.studies[s][2], cells, species: d.species[sp], acc, features })) })).catch((e) => { lost(); throw e; });
export const num = (n) => Math.round(n).toLocaleString('en-US');

/* Places dots of radius r at their x and as close to the middle line as the dots before them allow, up to "limit" away from it.
   A dot that finds no room there is set beside its pile. Large groups of equal numbers come first, so that they stay where they belong. */
function pack(list, r, limit, gap = 1) {
  const D = 2 * r + gap, done = [];
  for (const p of list) for (let k = 0, x = p.x; ; k++) {
    p.x = x + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * D; const near = done.filter((q) => Math.abs(p.x - q.x) < D), tries = [0];
    for (const q of near) { const h = Math.sqrt(D * D - (p.x - q.x) ** 2); tries.push(q.y - h, q.y + h); }
    p.y = tries.sort((a, b) => Math.abs(a) - Math.abs(b)).find((y) => (Math.abs(y) <= limit || k > 40) && near.every((q) => (p.x - q.x) ** 2 + (y - q.y) ** 2 >= D * D - .01));
    if (p.y !== undefined) { done.push(p); break; }
  }
  return list;
}

/* rows: [{ name, items }], where every item is a file; value: which number; axis: [from, to], log or not; ticks: numbers to mark;
   on: which files are coloured (all if left out); zones: [[limit, text]] cut the axis into named parts; unit: word after the last tick;
   limit: how far the dots may stand from the middle line of their row */
export function swarm(figure, { rows, value = (f) => f.cells, axis, log = true, ticks, on, zones, unit = 'cells', r: size, limit = 78, base = '' }) {
  const canvas = figure.querySelector('canvas'), x = canvas.getContext('2d'), tip = document.createElement('p'); tip.className = 'tip'; tip.hidden = true; figure.append(tip);
  const at = log ? (v) => Math.log(v / axis[0]) / Math.log(axis[1] / axis[0]) : (v) => (v - axis[0]) / (axis[1] - axis[0]);
  let dots = [], W = 0, H = 0, hit = null;
  function place() {
    W = canvas.clientWidth; const r = size || (W < 520 ? 2.6 : 3.5), top = zones ? 46 : 0; dots = []; let y = top;
    for (const row of rows) {
      const equal = new Map(); for (const f of row.items) equal.set(value(f), (equal.get(value(f)) || 0) + 1); const many = (p) => equal.get(value(p.f)) > 7 ? 1 : 0;
      const put = pack(row.items.map((f) => ({ f, r, x: r + 3 + at(value(f)) * (W - 2 * r - 6) })).sort((a, b) => (on ? on(b.f) - on(a.f) : 0) || many(b) - many(a) || a.x - b.x), r, W < 520 ? limit * 1.25 : limit);
      const up = Math.max(...put.map((p) => -p.y)) + r, down = Math.max(...put.map((p) => p.y)) + r, title = row.name ? 24 : 0;
      row.top = y; row.mid = y + title + 4 + up; put.forEach((p) => { p.y += row.mid; }); y = row.mid + down + 12; dots.push(...put);
    }
    H = y + 26; canvas.style.height = H + 'px'; paint();
  }
  function paint() {
    const k = Math.min(3, devicePixelRatio || 1); canvas.width = Math.round(W * k); canvas.height = Math.round(H * k); x.setTransform(k, 0, 0, k, 0, 0);
    const css = getComputedStyle(figure), c = (n) => css.getPropertyValue(n).trim(), X = (v) => { const r = dots[0].r; return r + 3 + at(v) * (W - 2 * r - 6); };
    x.font = '14px Atkinson, sans-serif'; x.textBaseline = 'alphabetic'; x.lineWidth = 1;
    let free = W + 9; for (let i = ticks.length; i--;) {         // from the right, so that the last tick keeps its unit; a label without room is left out
      const t = ticks[i], u = Math.round(X(t)) + .5, last = i === ticks.length - 1, text = num(t) + (last ? ' ' + unit : ''), w = x.measureText(text).width, from = Math.max(0, Math.min(W - w, u - (last ? x.measureText(num(t)).width / 2 : w / 2)));
      x.strokeStyle = c('--line'); x.beginPath(); x.moveTo(u, zones ? 44 : 0); x.lineTo(u, H - 22); x.stroke(); if (from + w > free - 8) continue;
      x.fillStyle = c('--ink'); x.textAlign = 'left'; x.fillText(text, from, H - 5); free = from;
    }
    if (zones) {
      x.strokeStyle = c('--strong'); x.fillStyle = c('--ink'); const at = zones.map(([limit]) => limit ? Math.round(X(limit)) + .5 : W), room = at[1] - at[0] > 74;
      zones.forEach(([limit, name, count], i) => {
        if (limit) { x.setLineDash([3, 3]); x.beginPath(); x.moveTo(at[i], 4); x.lineTo(at[i], H - 22); x.stroke(); x.setLineDash([]); }
        const left = i === 0 || (!room && i === 1), u = left ? at[i] - 7 : at[i - 1] + 7, low = !room && (i === 1 || i === 2); x.textAlign = left ? 'right' : 'left';
        x.font = '700 14px Atkinson, sans-serif'; x.fillText(name, u, low ? 34 : 16); if (room) { x.font = '14px Atkinson, sans-serif'; x.fillText(count, u, 34); }
      });
      x.font = '14px Atkinson, sans-serif';
    }
    for (const row of rows) if (row.name) { x.textAlign = 'left'; x.font = '700 15px Atkinson, sans-serif'; const w = x.measureText(row.name).width; x.fillStyle = c('--ground') || c('--paper'); const more = row.note && w + 8 + x.measureText(row.note).width < W; x.fillRect(0, row.top, w + (more ? 90 : 8), 20); x.fillStyle = c('--ink'); x.fillText(row.name, 0, row.top + 15); if (more) { x.font = '14px Atkinson, sans-serif'; x.fillText(row.note, w + 8, row.top + 15); } }
    const mark = (p, r) => { x.beginPath(); if (p.f.assay === 'ATAC') x.roundRect(p.x - r * .9, p.y - r * .9, r * 1.8, r * 1.8, r * .45); else x.arc(p.x, p.y, r, 0, 7); x.fill(); };
    const hue = { ATAC: c('--sim'), RNA: c('--data') }, strong = c('--strong');
    x.globalAlpha = .42; x.fillStyle = strong; for (const p of dots) if (on && !on(p.f)) mark(p, p.r); x.globalAlpha = 1;
    for (const p of dots) if (!on || on(p.f)) { if (on) { x.fillStyle = c('--ink'); mark(p, p.r + 2); } x.fillStyle = hue[p.f.assay]; mark(p, p.r + (on ? .6 : 0)); }
    if (hit) { x.fillStyle = c('--ink'); mark(hit, hit.r + 2.6); x.fillStyle = on && !on(hit.f) ? strong : hue[hit.f.assay]; mark(hit, hit.r + .8); }
  }
  const find = (e) => { const b = canvas.getBoundingClientRect(), u = e.clientX - b.left, v = e.clientY - b.top; let best = null, far = 18 * 18; for (const p of dots) { const q = (p.x - u) ** 2 + (p.y - v) ** 2; if (q < far) { far = q; best = p; } } return best; };
  const link = (f) => `${base}${f.gse}/`;
  function say(p) {
    hit = p; paint(); tip.hidden = !p; canvas.style.cursor = p ? 'pointer' : ''; if (!p) return;
    tip.innerHTML = `<b>${num(value(p.f))} ${unit}</b> ${p.f.acc}, ${p.f.species.toLowerCase()}, ${p.f.assay}<br><a href="${link(p.f)}">${p.f.gse}</a> <span></span>`; tip.querySelector('span').textContent = p.f.title;
    const w = tip.offsetWidth; tip.style.left = `${Math.max(0, Math.min(W - w, p.x - w / 2)) + canvas.offsetLeft}px`; tip.style.top = `${canvas.offsetTop + p.y + 14}px`;
  }
  let touch = false;
  canvas.addEventListener('pointerdown', (e) => { touch = e.pointerType !== 'mouse'; });
  canvas.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse') { const p = find(e); if (p !== hit) say(p); } });
  canvas.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') say(null); });
  canvas.addEventListener('click', (e) => { const p = find(e); if (touch) say(p); else if (p) location.href = link(p.f); });
  new ResizeObserver(() => { if (canvas.clientWidth !== W) { hit = null; tip.hidden = true; place(); } }).observe(canvas);
  document.fonts?.ready.then(() => W && paint()); addEventListener('zf-theme', paint); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', paint);
}
