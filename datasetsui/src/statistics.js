/* The two dot drawings of the statistics page. */
import { load, swarm } from './files.js';
const d = await load(), of = (a) => d.files.filter((f) => f.assay === a), rows = [{ name: 'ATAC', note: '434 files', items: of('ATAC') }, { name: 'RNA', note: '183 files', items: of('RNA') }];
const n = (lo, hi) => { const k = d.files.filter((f) => f.cells >= lo && f.cells < hi).length; return `${k} files`; };
swarm(document.querySelector('#cells'), { rows, axis: d.axis, ticks: [100, 1000, 10000, 100000], r: innerWidth < 600 ? 0 : 3, zones: [[5000, 'Tiny', n(0, 5000)], [10000, 'Small', n(5000, 1e4)], [20000, 'Medium', n(1e4, 2e4)], [null, 'Large', n(2e4, 1e9)]], base: '../datasets/' });
swarm(document.querySelector('#peaks'), { rows: [{ items: of('ATAC') }], value: (f) => f.features, axis: [0, 300000], log: false, ticks: [0, 100000, 200000, 300000], unit: 'peaks', base: '../datasets/' });

/* files per study: the same note as at the dots */
const box = document.querySelector('.has-tip'), tip = document.createElement('p'); tip.className = 'tip'; tip.hidden = true; box.append(tip);
for (const a of box.querySelectorAll('a')) {
  const show = () => { tip.innerHTML = `<b>${a.dataset.n} ${a.dataset.n === '1' ? 'file' : 'files'}</b> ${a.getAttribute('aria-label').split(',')[0]}<br>`; tip.append(a.dataset.t); tip.hidden = false; const b = box.getBoundingClientRect(), r = a.getBoundingClientRect(); tip.style.left = `${Math.max(0, Math.min(b.width - tip.offsetWidth, r.left - b.left))}px`; tip.style.top = `${r.bottom - b.top + 6}px`; };
  a.addEventListener('pointerenter', show); a.addEventListener('focus', show); a.addEventListener('pointerleave', () => { tip.hidden = true; }); a.addEventListener('blur', () => { tip.hidden = true; });
}
