/* Builds the Continuity Explorer as plain files:  node build.mjs   (or npm run build)   ->  out/
     out/index.html              the explorer (its older address out/explorer/ forwards to it)
     out/runs.js                 reads and draws the runs; the start page of the site uses it too
     out/data/                   the saved runs as they are (chunks/, metadata/, manifest.json) and the small files made by compact.mjs */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { CELLS, compact } from './compact.mjs';
import { BASE, moved, num, page } from '../shell.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url)), OUT = path.join(HERE, 'out'), SAVED = path.join(HERE, 'public', 'data');
fs.mkdirSync(path.join(OUT, 'explorer'), { recursive: true });
fs.cpSync(SAVED, path.join(OUT, 'data'), { recursive: true });
const { runs } = compact(path.join(OUT, 'data')), manifest = JSON.parse(fs.readFileSync(path.join(SAVED, 'manifest.json'), 'utf8'));
if (runs !== manifest.total_simulations) throw new Error(`${runs} runs, but the manifest names ${manifest.total_simulations}`);
const bytes = (f) => fs.statSync(path.join(OUT, 'data', f)).size, mb = (n) => n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.round(n / 1e3)} KB`;

/* ---- the metrics as LSE.py computes them, each with a drawing of the variances along the axes of a data set */
const SHARE = [.4, .22, .13, .08, .055, .04, .028, .02, .015, .012], H = 74, bar = (v, i, cls, from = 0) => `<rect class="${cls}" x="${i * 12}" y="${(H - v * 160).toFixed(1)}" width="9" height="${((v - from) * 160).toFixed(1)}" rx="1.500"/>`, all = (pick) => SHARE.map((v, i) => bar(v, i, pick(i) ? 'm' : 'g')).join('');
const top = (v, i) => `${i * 12 + 4.5} ${(H - v * 160).toFixed(1)}`, sum = SHARE.map((_, i) => SHARE.slice(0, i + 1).reduce((a, b) => a + b, 0)), art = (x) => `<svg viewBox="0 0 118 76" aria-hidden="true">${x}</svg>`;
const METRICS = [
  ['Spectral decay', 'How fast the variance falls from axis to axis: 0.6 times a logistic function of the slope of the log variances, plus 0.4 times the share of the first axis.', art(all((i) => i === 0) + `<path class="l" d="M${SHARE.map((_, i) => top(.42 * Math.exp(-i * .42), i)).join('L')}"/>`)],
  ['Anisotropy', 'How unequal the axes are: a weighted mean of six measures, among them the ratio of the largest to the smallest variance, the ratios between neighbours, and the entropy.', art(all(() => false) + `<path class="l" d="M0 ${H - SHARE[0] * 160}${SHARE.map((v, i) => `V${(H - v * 160).toFixed(1)}H${i * 12 + 10.5}`).join('')}"/>`)],
  ['Participation ratio', 'High when few axes carry the variance: 1 − (Σλ)² / (n Σλ²), where λ are the variances along the n axes.', art(SHARE.map((v, i) => bar(Math.min(v, .1), i, 'g') + (v > .1 ? bar(v, i, 'm', .1) : '')).join('') + `<path class="h" d="M0 ${H - 16}H118"/>`)],
  ['Trajectory directionality', 'The share of the variance that lies along the first axis.', art(all((i) => i === 0))],
  ['Manifold dimensionality', 'How few axes are enough: the mean of six scores, from the axes needed for 80, 90 and 95% of the variance, the Kaiser criterion, the elbow and the slope.', art(all((i) => i < 4) + `<path class="h" d="M0 ${H - .8 * 70}H118M0 ${H - .9 * 70}H118M0 ${H - .95 * 70}H118"/><path class="l" d="M${sum.map((v, i) => `${i * 12 + 4.5} ${(H - v * 70).toFixed(1)}`).join('L')}"/>`)],
  ['Noise resilience', 'The variance along the first two axes divided by that along all others, then by 10, and at most 1.', art(all((i) => i < 2))],
];
const chunks = Array.from({ length: manifest.total_chunks }, (_, i) => `chunks/chunk_${i}.json`), link = (f, name = f) => `<a class="f-link" href="data/${f}" download>${name}</a>`;

fs.writeFileSync(path.join(OUT, 'index.html'), page({
  path: 'explorer/', section: 'explorer/', image: 'explorer', styles: ['explorer/explorer.css'], scripts: ['explorer/explorer.js'],
  title: 'Continuity Explorer: 320 simulated trajectories | iAODE',
  description: 'Compare up to four of 320 simulated single-cell data sets with a known continuity: PCA and UMAP maps, pseudotime, cell types and six metrics. Download any run.',
  main: `<div class="f-wrap" data-kind="simulated">
<div class="top"><h1>Continuity Explorer</h1><p>${runs} simulated data sets of ${CELLS} cells, each with a known continuity. Put up to four side by side, move their sliders, and see what the six metrics make of them.</p></div>
<section class="f-stage bench" id="bench" data-n="2" aria-label="Runs side by side">
<div class="tools">
<div class="f-seg" role="group" aria-label="Map"><button type="button" data-map="pca" aria-pressed="true">PCA</button><button type="button" data-map="umap" aria-pressed="false">UMAP</button></div>
<div class="f-seg" role="group" aria-label="Colour"><button type="button" data-by="time" aria-pressed="true">Pseudotime</button><button type="button" data-by="type" aria-pressed="false">Cell type</button></div>
<div class="time-key" role="group" aria-label="Show a part of pseudotime"><span>early</span><div class="brush"><input type="range" min="0" max="100" value="0" aria-label="Show cells from pseudotime"><input type="range" min="0" max="100" value="100" aria-label="Show cells up to pseudotime"></div><span>late</span></div>
<label class="together"><input type="checkbox" id="together"> Move all runs together</label>
<button type="button" class="f-btn is-quiet add">Add a run</button>
</div>
<p class="f-note" id="lost" role="alert" hidden>The data did not load. Check your connection and <a class="f-link" href="">load the page again</a>.</p>
<div class="runs"></div>
<div class="readout">
<table class="values"><caption class="sr">The six metrics of the runs on display</caption><thead><tr></tr></thead><tbody>${METRICS.map(([name, about], i) => `<tr><th scope="row"><button type="button" data-metric="${i}" data-about="${about}">${name}</button></th></tr>`).join('')}</tbody></table>
<div class="over"><h2>${METRICS[0][0]}</h2><p id="about">${METRICS[0][1]}</p><div class="has-tip"><canvas role="img" aria-label="The chosen metric at all 20 levels of continuity. The table lists the values of the runs on display, the sheet below those of all runs."></canvas><p class="tip" hidden></p></div></div>
</div>
<div class="bench-foot"><p id="apart" hidden>UMAP was computed for every run on its own. Compare the structure of the maps, not positions or distances between them.</p><p id="order" hidden>Branches are numbered in the order in which their cells are stored. The branch numbers written in the files are listed in another order.</p>
<p>Each dot is a cell. The maps of a shape are turned and scaled so that neighbouring levels match; the bar on a PCA map gives the scale. In the chart, drag a run to another level; grey lines are the other shapes. The address of this page keeps your selection.</p><button type="button" class="f-btn is-quiet" id="copy">Copy the address</button></div>
<noscript><p class="f-note">The explorer needs JavaScript. All runs can be <a href="#files">downloaded below</a>.</p></noscript>
</section>
</div>
<section class="f-section" id="all" data-kind="simulated"><div class="f-wrap">
<div class="f-two is-even head"><h2>All ${runs} runs</h2><p>Every row is a shape, every column a level of continuity. Click a map, or drag along a row, to open a run in the explorer.</p></div>
<div class="sheet-tools"><label>Show <select class="f-select" id="show"><option value="maps">the maps</option>${METRICS.map(([name], i) => `<option value="${i}">${name.toLowerCase()}</option>`).join('')}</select></label><div class="f-row"><span>Open as run</span><div class="f-seg" id="target" role="group" aria-label="Run that a click changes"></div></div><output id="said"></output></div>
<div id="sheet"><div data-group="0"><h3>Clusters that join</h3></div><div data-group="1"><h3>Paths</h3></div><p class="tip" hidden></p></div>
</div></section>
<section class="f-section" id="metrics" data-kind="metrics"><div class="f-wrap">
<div class="f-two is-even head"><h2>What the six metrics measure</h2><p>All six come from the variances of the cells along the principal axes of the 50-dimensional data. They lie between 0 and 1, and a higher value means that the cells come closer to one clean path of few dimensions.</p></div>
<dl class="six">${METRICS.map(([name, about, svg]) => `<div>${svg}<dt>${name}</dt><dd>${about}</dd></div>`).join('\n')}</dl>
<p class="f-cap">Drawings, not data: the share of the variance along each axis, largest first. The code is in <a class="f-link" href="https://github.com/PeterPonyu/iAODE/blob/frontend/LSE.py">LSE.py</a>.</p>
</div></section>
<section class="f-section" id="files" data-kind="simulated"><div class="f-wrap f-two is-even">
<div class="f-text"><h2>How the runs were made</h2>
<p>Each run is a cloud of 500 cells in 50 dimensions. On a <b>path</b> (line, branches, ring) the cells follow a curve in the first three dimensions, and the other 47 hold noise with a standard deviation of 1 − continuity.</p>
<p><b>Clusters</b> start as 8, 10 or 12 separate groups. As continuity rises, the cells leave the centre of their group for their place on a line, a fork or a ring, the noise shrinks, and the groups move together.</p>
<p>UMAP used 15 neighbours and a minimum distance of 0.1. The random seed is 42 plus the number of the run. The simulator and the settings are in <a href="https://github.com/PeterPonyu/iAODE/tree/frontend">the repository</a>.</p></div>
<div><h2>Files</h2><table class="files-list"><tbody>
<tr><td>${link('metrics.csv')}</td><td>One line per run: shape, continuity, six metrics</td><td>${mb(bytes('metrics.csv'))}</td></tr>
<tr><td>${chunks.map((f, i) => link(f, i ? String(i + 1) : 'Part 1')).join(' ')}</td><td>All runs with maps, pseudotime, cell types, metrics and settings, as JSON</td><td>${mb(chunks.reduce((n, f) => n + bytes(f), 0))}</td></tr>
<tr><td>${link('manifest.json')}</td><td>Settings of the simulation</td><td>${mb(bytes('manifest.json'))}</td></tr></tbody></table>
<p class="f-text" style="margin-top:14px">A single run can be downloaded under its map. In the branching shapes the fields <code>branch_id</code> and <code>cell_types</code> list the branch numbers in another order than the cells; the order of the cells and their pseudotime tell the branches apart.</p></div>
</div></section>`,
}));
fs.writeFileSync(path.join(OUT, 'explorer', 'index.html'), moved('explorer/explorer/', 'explorer/', 'Continuity Explorer | iAODE'));
for (const f of ['runs.js', 'explorer.js', 'explorer.css']) fs.copyFileSync(path.join(HERE, 'src', f), path.join(OUT, f));
console.log(`${num(runs)} runs`);
