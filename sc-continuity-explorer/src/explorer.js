/* The Continuity Explorer: up to four of the 320 runs side by side, their six metrics, and all runs on one sheet. */
import { open, cellsAt, colours, typeKey, drawCells, drawSmall, sheet } from './runs.js';

const $ = (q, el = document) => el.querySelector(q), $$ = (q, el = document) => [...el.querySelectorAll(q)], make = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstChild; };
const bench = $('#bench'), place = $('.runs', bench), d = await open(new URL('data/', import.meta.url).href), last = d.levels - 1, still = matchMedia('(prefers-reduced-motion: reduce)');
const LETTERS = 'ABCD', NAMES = $$('[data-metric]').map((b) => b.textContent), near = (s, v) => s.continuity.reduce((b, x, l) => Math.abs(x - v) < Math.abs(s.continuity[b] - v) ? l : b, 0), group = (s) => s.kind === 'discrete' ? 0 : 1;
const state = { map: 'pca', by: 'time', metric: 0, from: 0, to: 1, type: null, sheet: 'maps', active: null, runs: [] }, asked = new URLSearchParams(location.search);
const tone = (L) => `--k:var(--run-${L.toLowerCase()});--on:var(--on-${L.toLowerCase()})`;
let c = colours(bench), hover = null;

/* ---- one run: a map with its shape, its continuity and its file */
const narrow = matchMedia('(max-width:560px)').matches;           // two selects side by side have room for the short names only
const options = [['Clusters that join, 0 to 1', 0], ['Paths, 0.85 to 0.99', 1]].map(([name, g]) => `<optgroup label="${name}">${d.shapes.filter((s) => group(s) === g).map((s) => `<option value="${s.key}">${narrow ? s.name.replace(' to a ', ', ') : s.name}</option>`).join('')}</optgroup>`).join('');
function add(key, level, slot = [0, 1, 2, 3].find((i) => !state.runs.some((r) => r.slot === i))) {
  const L = LETTERS[slot], el = make(`<article class="run" style="${tone(L)}" aria-label="Run ${L}">
    <div class="run-head"><b class="disc">${L}</b><select class="f-select" aria-label="Shape of run ${L}">${options}</select><button type="button" class="shut" aria-label="Remove run ${L}"><svg viewBox="0 0 16 16" stroke="currentColor" stroke-width="2.200" aria-hidden="true"><path d="m3 3 10 10M13 3 3 13"/></svg></button></div>
    <div class="map has-tip"><canvas role="img"></canvas><p class="tip" hidden></p></div>
    <div class="level"><input class="f-slider" type="range" min="0" max="${last}" step="any" aria-label="Continuity of run ${L}"><output></output></div>
    <div class="types" role="group" aria-label="Show one cell type of run ${L}"></div>
    <p class="get"><a class="f-link" download>Download <span>run </span>${L}<span> as JSON</span></a></p></article>`);
  const r = { slot, L, el, s: d.shape(key), pos: level, want: level, canvas: $('canvas', el), tip: $('.tip', el), select: $('select', el), slider: $('input', el), out: $('output', el), file: $('.get a', el), types: $('.types', el), cells: { xy: new Float32Array(1000), time: new Float32Array(500), type: new Uint8Array(500) } };
  r.select.onchange = () => { state.active = r; r.s = d.shape(r.select.value); state.type = null; changed(); };
  $('.shut', el).onclick = () => { state.runs = state.runs.filter((x) => x !== r); el.remove(); if (state.active === r) state.active = state.runs[0]; changed(); $('.add').focus(); };
  el.addEventListener('pointerdown', () => { if (state.active !== r) { state.active = r; marks(); } }); el.addEventListener('focusin', () => { if (state.active !== r) { state.active = r; marks(); } });
  r.slider.addEventListener('input', () => move(r, +r.slider.value)); r.slider.addEventListener('change', () => move(r, Math.round(r.want)));
  r.slider.addEventListener('keydown', (e) => { const by = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 5, PageDown: -5, Home: -99, End: 99 }[e.key]; if (by) { e.preventDefault(); move(r, Math.max(0, Math.min(last, Math.round(r.want) + by))); } });
  r.canvas.addEventListener('pointermove', (e) => point(r, e)); r.canvas.addEventListener('pointerdown', (e) => point(r, e)); r.canvas.addEventListener('pointerleave', () => { hover = null; $$('.map .tip').forEach((t) => { t.hidden = true; }); paint(); });
  state.runs.push(r); state.runs.sort((a, b) => a.slot - b.slot); const next = state.runs[state.runs.indexOf(r) + 1]; place.insertBefore(el, next ? next.el : null); return r;
}

/* ---- moving */
const level = (r) => Math.max(0, Math.min(last, Math.round(r.pos)));
let frame = 0, then = 0;
function move(r, to) { for (const x of $('#together').checked ? state.runs : [r]) x.want = to; if (still.matches) { state.runs.forEach((x) => { x.pos = x.want; }); paint(); marks(); keep(); } else if (!frame) { then = performance.now(); frame = requestAnimationFrame(step); } }
function step(t) {
  const k = 1 - Math.exp(-Math.min(50, t - then || 16) / 70); then = t; let more = false;
  for (const r of state.runs) { r.pos += (r.want - r.pos) * k; if (Math.abs(r.want - r.pos) < .004) r.pos = r.want; else more = true; }
  paint(); marks(); frame = more ? requestAnimationFrame(step) : 0; if (!more) keep();
}

/* ---- the maps */
const maps = {}, wanted = (key, map = state.map) => { const k = `${map}/${key}`; if (!maps[k]) { maps[k] = 'soon'; d.maps(key, map).then((m) => { maps[k] = m; paint(); drawSheet(key); }, () => { delete maps[k]; }); } return maps[k] === 'soon' ? null : maps[k]; };
const size = (r) => { const w = r.canvas.clientWidth; return [w, Math.max(2.3, w * .0098), .05]; };
function shown(r) {                                             // which cells are in the chosen part of pseudotime, or of the chosen type
  if (state.by === 'type') { const t = r.s.names.map((n) => n === state.type || n.startsWith(state.type + ',')); return state.type && t.includes(true) ? (i) => t[r.cells.type[i]] : undefined; }
  return state.from > 0 || state.to < 1 ? (i) => r.cells.time[i] >= state.from - .001 && r.cells.time[i] <= state.to + .001 : undefined;
}
function paint() {
  for (const r of state.runs) {
    const [w, rad, margin] = size(r), m = wanted(r.s.key), l = level(r), x = sheet(r.canvas, w);
    if (m) {
      cellsAt(r.s, m, r.pos, r.cells); drawCells(x, w, r.s, r.cells, c, { by: state.by, r: rad, margin, only: shown(r) });
      if (hover?.run && hover.s === r.s) { const i = same(hover, r), a = rad + w * margin, f = w - 2 * a; x.strokeStyle = c.ink; x.lineWidth = 2.4; x.beginPath(); x.arc(a + r.cells.xy[2 * i] * f, a + r.cells.xy[2 * i + 1] * f, rad + 4, 0, 7); x.stroke(); }
      if (state.map === 'pca') bar(x, w, r, rad + w * margin);
    }
    const v = r.s.continuity[l]; r.out.textContent = v.toFixed(3); r.slider.value = r.pos; r.slider.setAttribute('aria-valuetext', `continuity ${v.toFixed(3)}`); r.canvas.setAttribute('aria-label', `${state.map.toUpperCase()} map of run ${r.L}: ${r.s.name}, continuity ${v.toFixed(3)}`);
    r.file.href = `data/runs/${r.s.ids[l]}.json`;
  }
  readout();
}
function bar(x, w, r, m) {                                      // a scale: how long 0.1, 0.5, 1, 2 units are on this map
  const a = Math.min(last - 1, Math.floor(r.pos)), h = r.s.half.pca, half = h[a] + (h[a + 1] - h[a]) * (r.pos - a), one = (w - 2 * m) / 2 / half, u = [5, 2, 1, .5, .2, .1, .05].find((v) => v * one < w * .26);
  x.strokeStyle = c.ink; x.lineWidth = 2; x.beginPath(); x.moveTo(8, w - 9); x.lineTo(8 + u * one, w - 9); x.stroke(); x.fillStyle = c.ink; x.font = '14px Atkinson, sans-serif'; x.textAlign = 'left'; x.textBaseline = 'alphabetic'; x.strokeStyle = c.panel; x.lineWidth = 5; x.lineJoin = 'round'; x.strokeText(`${u}`, 8, w - 15); x.fillText(`${u}`, 8, w - 15);
}
/* The same cell in another run of the shape. In branching shapes the branches differ a little in size between levels: follow the pairs. */
function same(from, r) {
  let i = from.i, a = level(from.run), b = level(r); if (!r.s.pair) return i;
  for (; a < b; a++) i = r.s.pair[a][i]; for (; a > b; a--) i = r.s.pair[a - 1].indexOf(i); return i;
}
function point(r, e) {
  const [w, rad, margin] = size(r), b = r.canvas.getBoundingClientRect(), a = rad + w * margin, f = w - 2 * a, u = (e.clientX - b.left - a) / f, v = (e.clientY - b.top - a) / f, only = shown(r); let best = -1, far = (14 / f) ** 2;
  for (let i = 0; i < 500; i++) { if (only && !only(i)) continue; const q = (r.cells.xy[2 * i] - u) ** 2 + (r.cells.xy[2 * i + 1] - v) ** 2; if (q < far) { far = q; best = i; } }
  $$('.map .tip').forEach((t) => { t.hidden = true; }); hover = best < 0 ? null : { run: r, s: r.s, i: best }; paint(); if (!hover) return;
  const l = level(r), t = r.tip; t.hidden = false; t.innerHTML = `<b>${r.s.names[r.s.typeAt(l)[best]]}</b><br>pseudotime ${r.s.timeAt(l)[best].toFixed(2)}`;
  const X = a + r.cells.xy[2 * best] * f, Y = a + r.cells.xy[2 * best + 1] * f; t.style.left = `${Math.max(0, Math.min(w - t.offsetWidth, X - t.offsetWidth / 2))}px`; t.style.top = `${Y > w * .6 ? Y - t.offsetHeight - 12 : Y + 14}px`;
}
function types() {                                              // the cell types of every run, as switches; a branch counts as one
  for (const r of state.runs) {
    r.types.hidden = state.by !== 'type'; if (r.types.hidden) continue;
    const list = typeKey(r.s, c), short = (n) => n.replace('Type ', '').replace(/Branch ([2-9])/, '$1');
    r.types.replaceChildren(...list.map(([n, f, a]) => { const b = make(`<button type="button" aria-pressed="${state.type === n}" aria-label="${n}"><i style="background:${f};opacity:${a}"></i>${short(n)}</button>`); b.onclick = () => { state.type = state.type === n ? null : n; types(); paint(); }; return b; }), ...(r.s.kind === 'branching' ? [make('<span>paler: early</span>')] : []));
  }
}

/* ---- the metrics: a table with a scale, and one of them over all levels */
const table = $('.values'), chart = $('.over canvas'), chartTip = $('.over .tip'); let panels = [], cross = null;
function head() {
  $('thead tr', table).replaceChildren(make('<th scope="col">Metric</th>'), make('<th scope="col" class="track"><span>0</span><span>1</span></th>'), ...state.runs.map((r) => make(`<th scope="col" class="is-num"><b class="disc" style="${tone(r.L)}">${r.L}</b></th>`)));
  $$('tbody tr', table).forEach((tr, m) => { $$('td', tr).forEach((t) => t.remove()); const dots = make(`<td class="track" aria-hidden="true"><div>${state.runs.map((r) => `<i style="${tone(r.L)}"></i>`).join('')}</div></td>`); tr.append(dots, ...state.runs.map(() => make('<td class="is-num"></td>'))); tr.classList.toggle('on', m === state.metric); $('button', tr).setAttribute('aria-pressed', m === state.metric); });
}
function readout() {
  $$('tbody tr', table).forEach((tr, m) => { const dots = $$('i', tr), cells = $$('td.is-num', tr); state.runs.forEach((r, k) => { if (!cells[k]) return; dots[k].style.left = r.s.value(m, r.pos) * 100 + '%'; cells[k].textContent = r.s.metrics[m][level(r)].toFixed(2); }); });
  const W = chart.clientWidth, H = chart.clientHeight; if (!W) return; const x = sheet(chart, W, H), m = state.metric, used = [0, 1].filter((g) => state.runs.some((r) => group(r.s) === g)), left = 26, gap = 44, w = (W - left - 10 - gap * (used.length - 1)) / used.length, top = 12, foot = H - 40;
  const Y = (v) => foot - (foot - top) * v; x.font = '14px Atkinson, sans-serif'; x.textBaseline = 'middle';
  panels = used.map((g, k) => ({ g, a: left + k * (w + gap), w, X: (l) => left + k * (w + gap) + w * l / last }));
  for (const p of panels) {
    x.lineWidth = 1; for (const v of [0, .5, 1]) { x.strokeStyle = c.line; x.beginPath(); x.moveTo(p.a, Math.round(Y(v)) + .5); x.lineTo(p.a + p.w, Math.round(Y(v)) + .5); x.stroke(); if (p === panels[0]) { x.fillStyle = c.ink; x.textAlign = 'right'; x.fillText(v, left - 7, Y(v)); } }
    const some = d.shapes.find((s) => group(s) === p.g); x.fillStyle = c.ink; for (const [l, where] of [[0, 'left'], [last, 'right']]) { x.textAlign = where; x.fillText(some.continuity[l].toString(), p.X(l), H - 24); } x.textAlign = 'center'; if (p.w > 180) x.fillText('continuity', p.a + p.w / 2, H - 24); else if (p === panels[0]) x.fillText('continuity', (left + W - 10) / 2, H - 7); x.textAlign = 'left';
    const line = (s) => { x.beginPath(); s.metrics[m].forEach((v, l) => x[l ? 'lineTo' : 'moveTo'](p.X(l), Y(v))); x.stroke(); };
    x.lineJoin = 'round'; x.strokeStyle = c.strong; x.globalAlpha = .4; d.shapes.filter((s) => group(s) === p.g && !state.runs.some((r) => r.s === s)).forEach(line); x.globalAlpha = 1;
    const mine = state.runs.filter((r) => group(r.s) === p.g); x.lineWidth = 2.4;
    mine.forEach((r) => { const twins = mine.filter((q) => q.s === r.s), i = twins.indexOf(r); x.strokeStyle = colour(r); if (twins.length > 1) { x.setLineDash([9, 9 * (twins.length - 1)]); x.lineDashOffset = -9 * i; } line(r.s); x.setLineDash([]); });
    if (cross && cross.g === p.g) { x.strokeStyle = c.ink; x.lineWidth = 1; x.beginPath(); x.moveTo(p.X(cross.l), top); x.lineTo(p.X(cross.l), foot); x.stroke(); }
    [...mine].sort((a, b) => (a === state.active) - (b === state.active)).forEach((r) => { const u = p.X(r.pos), v = Y(r.s.value(m, r.pos)); x.fillStyle = c.panel; x.beginPath(); x.arc(u, v, 12.5, 0, 7); x.fill(); x.fillStyle = colour(r); x.beginPath(); x.arc(u, v, 10.5, 0, 7); x.fill(); x.fillStyle = colour(r, '--on'); x.font = '700 14px Atkinson, sans-serif'; x.textAlign = 'center'; x.fillText(r.L, u, v + 1); x.font = '14px Atkinson, sans-serif'; });
  }
}
const colour = (r, name = '--k') => getComputedStyle(r.el).getPropertyValue(name).trim();
function choose(m) { state.metric = m; head(); $('#about').innerHTML = $(`[data-metric="${m}"]`).dataset.about; $('.over h2').textContent = NAMES[m]; readout(); if (state.sheet !== 'maps') { state.sheet = String(m); $('#show').value = state.sheet; drawSheet(); } keep(); }
let drag = null;
const under = (e) => { const b = chart.getBoundingClientRect(), u = e.clientX - b.left, p = panels.find((q) => u > q.a - 16 && u < q.a + q.w + 16); return p && { p, l: Math.max(0, Math.min(last, (u - p.a) / p.w * last)), v: 1 - (e.clientY - b.top - 12) / (chart.clientHeight - 52) }; };
chart.addEventListener('pointerdown', (e) => { const q = under(e), l = q && Math.round(q.l); if (!q) return; const mine = state.runs.filter((r) => group(r.s) === q.p.g); drag = mine.sort((a, b) => Math.hypot((a.pos - q.l) / 8, a.s.metrics[state.metric][l] - q.v) - Math.hypot((b.pos - q.l) / 8, b.s.metrics[state.metric][l] - q.v))[0]; state.active = drag; chart.setPointerCapture(e.pointerId); move(drag, q.l); });
chart.addEventListener('pointermove', (e) => {
  const q = under(e); if (drag && q) { cross = null; chartTip.hidden = true; if (group(drag.s) === q.p.g) move(drag, q.l); return; }
  cross = q ? { g: q.p.g, l: Math.round(q.l) } : null; chartTip.hidden = !cross; readout(); if (!cross) return;
  const mine = state.runs.filter((r) => group(r.s) === cross.g); chartTip.innerHTML = `continuity ${mine[0].s.continuity[cross.l].toFixed(3)}<br>${mine.map((r) => `${r.L} <b>${r.s.metrics[state.metric][cross.l].toFixed(2)}</b>`).join('&emsp;')}`;
  const u = q.p.X(cross.l), w = chartTip.offsetWidth; chartTip.style.left = `${u + 14 + w > chart.clientWidth ? u - w - 14 : u + 14}px`; chartTip.style.top = '8px';
});
for (const end of ['pointerup', 'pointercancel']) chart.addEventListener(end, () => { if (drag) { move(drag, Math.round(drag.want)); drag = null; } });
chart.addEventListener('pointerleave', () => { cross = null; chartTip.hidden = true; readout(); });

/* ---- all runs on one sheet */
const rows = new Map(); let seen = false, picking = false;
const wide = () => $('#sheet').clientWidth > 700, columns = () => Array.from({ length: wide() ? d.levels : 10 }, (_, k) => wide() ? k : Math.round(k * last / 9));      // every second level on a phone
for (const g of [0, 1]) {
  const box = $(`[data-group="${g}"]`); box.append(make('<div class="tops" aria-hidden="true"></div>'));
  for (const s of d.shapes.filter((q) => group(q) === g)) {
    const row = make(`<div class="row"><button type="button">${s.name}</button><canvas aria-hidden="true"></canvas></div>`), canvas = $('canvas', row); box.append(row); rows.set(s.key, { s, canvas, g });
    $('button', row).onclick = () => { state.active.s = s; state.type = null; changed(); said(); };
    const at = (e) => { const b = canvas.getBoundingClientRect(), cols = columns(); return cols[Math.max(0, Math.min(cols.length - 1, Math.floor((e.clientX - b.left) / b.width * cols.length)))]; };
    canvas.addEventListener('pointerdown', (e) => { picking = true; if (e.pointerType === 'mouse') canvas.setPointerCapture(e.pointerId); const r = state.active, other = r.s !== s; r.s = s; r.pos = r.want = at(e); if (other) { state.type = null; changed(); } else { paint(); marks(); keep(); } said(); });
    canvas.addEventListener('pointermove', (e) => { const l = at(e); if (picking && state.active.s === s && e.pointerType === 'mouse') { if (Math.round(state.active.want) !== l) { move(state.active, l); said(l); } return; } if (e.pointerType === 'mouse') tell(s, l, canvas); });
    canvas.addEventListener('pointerleave', () => { $('#sheet>.tip').hidden = true; });
  }
}
addEventListener('pointerup', () => { picking = false; });
function tell(s, l, canvas) {
  const t = $('#sheet>.tip'), box = $('#sheet').getBoundingClientRect(), b = canvas.getBoundingClientRect(), cols = columns(), w = b.width / cols.length; t.hidden = false;
  t.innerHTML = `<b>${s.name}</b>, ${s.continuity[l].toFixed(3)}<br>${NAMES[state.metric]} ${s.metrics[state.metric][l].toFixed(2)}`; const u = b.left - box.left + (cols.indexOf(l) + .5) * w - t.offsetWidth / 2; t.style.left = `${Math.max(0, Math.min(box.width - t.offsetWidth, u))}px`; t.style.top = `${b.bottom - box.top + 6}px`;
}
const said = (l) => { const r = state.active; $('#said').innerHTML = `Run ${r.L} is now “${r.s.name}” at ${r.s.continuity[l ?? Math.round(r.want)].toFixed(3)}. <a class="f-link" href="#bench">Up to the maps</a>`; };
const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t)), hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
function drawSheet(only) {
  if (!seen) return; const cols = columns(), css = getComputedStyle($('#sheet')), ramp = ['--m0', '--m1', '--m2'].map((n) => hex(css.getPropertyValue(n).trim()));
  for (const { s, canvas } of rows.values()) {
    if (only && s.key !== only) continue; const W = canvas.clientWidth, w = W / cols.length, h = Math.round(state.sheet === 'maps' ? w : Math.min(w, 38)); if (canvas.style.height !== h + 'px') canvas.style.height = h + 'px';
    const x = sheet(canvas, W, h), mine = state.runs.filter((r) => r.s === s), soft = { ...c, panel: c.paper };
    if (state.sheet === 'maps') { const m = wanted(s.key); if (m) cols.forEach((l, k) => { x.save(); x.translate(k * w, 0); drawSmall(x, w, cellsAt(s, m, l), soft, w * .09, Math.max(1, w * .03)); x.restore(); }); }
    else cols.forEach((l, k) => { const v = s.metrics[+state.sheet][l], f = v < .5 ? mix(ramp[0], ramp[1], v * 2) : mix(ramp[1], ramp[2], v * 2 - 1), light = (f[0] * .299 + f[1] * .587 + f[2] * .114) > 140; x.fillStyle = `rgb(${f})`; x.beginPath(); x.roundRect(k * w + 1, 1, w - 2, h - 2, 3); x.fill(); if (w > 38) { x.fillStyle = light ? '#0f141b' : '#fff'; x.font = '14px Atkinson, sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(v.toFixed(2), (k + .5) * w, h / 2 + 1); } });
    for (const r of mine) { const l = level(r), k = cols.reduce((b, q, i) => Math.abs(q - l) < Math.abs(cols[b] - l) ? i : b, 0), twins = mine.filter((q) => level(q) === l).indexOf(r); x.strokeStyle = colour(r); x.lineWidth = 3; x.beginPath(); x.roundRect(k * w + 1.5 + twins * 4, 1.5 + twins * 4, w - 3 - twins * 8, h - 3 - twins * 8, 5); x.stroke();
      if (w > 30) { const u = k * w + 11 + twins * 18; x.fillStyle = colour(r); x.beginPath(); x.roundRect(u - 9.500, 2, 18, 17, 4); x.fill(); x.fillStyle = colour(r, '--on'); x.font = '700 13px Atkinson, sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(r.L, u - .5, 11.5); } }
  }
}
function tops() {                                               // the levels above the columns: three digits if there is room, else ".85"
  const cols = columns(), full = ($('#sheet').clientWidth - 154) / cols.length > 40, text = (v) => v === 0 || v === 1 ? v : full ? v.toFixed(3) : v.toFixed(2).slice(1);
  for (const g of [0, 1]) { const s = d.shapes.find((q) => group(q) === g); $(`[data-group="${g}"] .tops`).replaceChildren(...cols.map((l) => { const i = document.createElement('i'); i.textContent = text(s.continuity[l]); return i; })); }
}
let drawn = [];
function marks() {                                              // the frames on the sheet, and which run a click there changes
  const now = state.runs.map((r) => `${r.s.key}|${level(r)}|${r.L}`), old = drawn; drawn = now;
  for (const key of new Set([...old.filter((k) => !now.includes(k)), ...now.filter((k) => !old.includes(k))].map((k) => k.split('|')[0]))) drawSheet(key);
  $$('#target button').forEach((b) => b.setAttribute('aria-pressed', b.textContent === state.active?.L));
}
function target() { $('#target').replaceChildren(...state.runs.map((r) => { const b = make(`<button type="button" aria-label="Run ${r.L}"><b class="disc" style="${tone(r.L)}">${r.L}</b></button>`); b.onclick = () => { state.active = r; marks(); }; return b; })); }

/* ---- the address keeps the selection */
function keep() {
  const p = new URLSearchParams(); for (const r of state.runs) p.set(r.L.toLowerCase(), `${r.s.key}@${+r.s.continuity[Math.round(r.want)].toFixed(3)}`);
  if (state.map !== 'pca') p.set('map', state.map); if (state.by !== 'time') p.set('colour', state.by); if (state.metric) p.set('metric', d.metrics[state.metric]);
  history.replaceState(null, '', `?${p.toString().replace(/%40/g, '@')}${location.hash}`);
}
function changed() {
  bench.dataset.n = state.runs.length; for (const r of state.runs) r.select.value = r.s.key; $('.add').disabled = state.runs.length > 3; $$('.shut', bench).forEach((b) => { b.hidden = state.runs.length < 2; }); $('#together').closest('label').hidden = state.runs.length < 2;
  $('.time-key').hidden = state.by !== 'time'; $('#order').hidden = !(state.by === 'type' && state.runs.some((r) => r.s.kind === 'branching')); $('#apart').hidden = state.map !== 'umap';
  for (const b of $$('[data-map]')) b.setAttribute('aria-pressed', b.dataset.map === state.map); for (const b of $$('[data-by]')) b.setAttribute('aria-pressed', b.dataset.by === state.by);
  target(); types(); head(); paint(); marks(); keep();
}

/* ---- controls */
for (const b of $$('[data-map]')) b.onclick = () => { state.map = b.dataset.map; changed(); drawSheet(); };
for (const b of $$('[data-by]')) b.onclick = () => { state.by = b.dataset.by; state.type = null; changed(); };
$$('[data-metric]').forEach((b, m) => { b.onclick = () => choose(m); });
$('.add').onclick = () => { const f = state.active || state.runs[0], l = Math.round(f.want); state.active = add(f.s.key, l > 9 ? 2 : 17); changed(); state.active.select.focus(); };
const [from, to] = $$('.brush input'); for (const i of [from, to]) i.addEventListener('input', () => { if (+from.value > +to.value - 4) { if (i === from) from.value = +to.value - 4; else to.value = +from.value + 4; } state.from = from.value / 100; state.to = to.value / 100; $('.brush').style.setProperty('--from', from.value + '%'); $('.brush').style.setProperty('--to', to.value + '%'); from.setAttribute('aria-valuetext', state.from.toFixed(2)); to.setAttribute('aria-valuetext', state.to.toFixed(2)); paint(); });
$('#show').onchange = (e) => { state.sheet = e.target.value; if (state.sheet !== 'maps') choose(+state.sheet); else drawSheet(); $('#sheet').classList.toggle('is-values', state.sheet !== 'maps'); };
$('#copy').onclick = async (e) => { const b = e.currentTarget, t = b.textContent; try { await navigator.clipboard.writeText(location.href.replace(/#.*$/, '')); b.textContent = 'Copied'; } catch { b.textContent = 'Copy it from the address bar'; } setTimeout(() => { b.textContent = t; }, 1800); };

/* ---- start */
if (asked.get('map') === 'umap') state.map = 'umap'; if (asked.get('colour') === 'type') state.by = 'type'; state.metric = Math.max(0, d.metrics.indexOf(asked.get('metric')));
[...LETTERS].forEach((L, slot) => { const [key, v] = (asked.get(L.toLowerCase()) || '').split('@'), s = d.shape(key); if (s) add(key, near(s, +v || 0), slot); });
if (!state.runs.length) { add('clusters-fork-8', 3); add('clusters-fork-8', 17); }
state.active = state.runs[0]; changed(); choose(state.metric);
const repaint = () => { c = colours(bench); types(); paint(); drawSheet(); }; addEventListener('zf-theme', repaint); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', repaint); document.fonts?.ready.then(paint);
let width = 0; new ResizeObserver(() => { paint(); if ($('#sheet').clientWidth !== width) { width = $('#sheet').clientWidth; tops(); drawSheet(); } }).observe(bench);
new IntersectionObserver((e, me) => { if (e.some((x) => x.isIntersecting)) { me.disconnect(); seen = true; tops(); drawSheet(); } }, { rootMargin: '500px' }).observe($('#sheet'));
document.documentElement.classList.add('ready');
