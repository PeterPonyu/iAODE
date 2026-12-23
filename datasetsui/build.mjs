/* Builds the data set browser as plain files:  node build.mjs   (or npm run build)   ->  out/
     out/datasets/index.html            the table of all studies
     out/datasets/<GSE>/index.html      one page per study
     out/statistics/index.html          what the collection contains
     out/datasets/files.json            all files with cells, features and size, for the drawings
   The data are the four files in src/data/ as they are; nothing is rounded, renamed or left out on the way. */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { BASE, esc, num, page } from '../shell.mjs';
import { statistics } from './statistics.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url)), OUT = path.join(HERE, 'out'), read = (f) => JSON.parse(fs.readFileSync(path.join(HERE, 'src', 'data', f), 'utf8'));
const write = (f, text) => { const to = path.join(OUT, f); fs.mkdirSync(path.dirname(to), { recursive: true }); fs.writeFileSync(to, text); };
const GEO = 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=';

/* ---- the studies */
const SIZES = { tiny: 'under 5,000 cells', small: '5,000 to 9,999', medium: '10,000 to 19,999', large: '20,000 or more' };
const count = (list) => { const m = new Map(); for (const x of list) m.set(x, (m.get(x) || 0) + 1); return [...m].sort((a, b) => b[1] - a[1]).map(([k]) => k); };
const sum = (list) => list.reduce((a, b) => a + b, 0), median = (list) => [...list].sort((a, b) => a - b)[Math.floor(list.length / 2)];   // of an even number of values the upper of the two in the middle, as on this page since 2026-02
const studies = ['ATAC', 'RNA'].flatMap((assay) => {
  const measured = new Map(read(`${assay}_h5_analysis.json`).map((m) => [m.gseAccession + m.dataFileName, m])), by = new Map();
  for (const f of read(`${assay}datasets.json`)) {
    const m = measured.get(f.gseAccession + f.dataFileName); if (!m) throw new Error(`no measurement for ${f.dataFileName}`);
    if (!by.has(f.gseAccession)) by.set(f.gseAccession, { gse: f.gseAccession, assay, title: f.title, authors: f.authors, files: [] });
    by.get(f.gseAccession).files.push({ name: f.dataFileName, acc: /^(GSM|GSE)\d+/.exec(f.dataFileName)?.[0] || f.gseAccession, species: f.organism, source: f.source, platform: f.platform, cells: m.nCells, features: m.nPeaks ?? m.nGenes, mb: m.dataFileSize, size: m.category });
  }
  return [...by.values()];
}).sort((a, b) => a.gse.slice(3) - b.gse.slice(3));
for (const s of studies) Object.assign(s, { species: count(s.files.map((f) => f.species)), platforms: count(s.files.map((f) => f.platform)), sources: count(s.files.map((f) => f.source).filter((x) => x && x !== 'Unknown')), cells: sum(s.files.map((f) => f.cells)), mb: sum(s.files.map((f) => f.mb)) });
const files = studies.flatMap((s, i) => s.files.map((f) => ({ ...f, study: i, assay: s.assay }))), of = (assay, list = files) => list.filter((x) => x.assay === assay);

/* ---- small parts */
const well = (assay) => `<span class="f-tag" data-kind="${assay === 'ATAC' ? 'simulated' : 'data'}"><i class="f-well${assay === 'ATAC' ? ' is-square' : ''}"></i>${assay}</span>`;
const LO = 80, HI = 170000, at = (cells) => Math.log(cells / LO) / Math.log(HI / LO);          // the common axis of every drawing of cells: logarithmic, 80 to 170,000
const list = (a, most = 9) => a.length > most ? `${a.slice(0, most).join(', ')} and ${a.length - most} more` : a.join(', ');
const range = (a) => { const lo = Math.min(...a), hi = Math.max(...a); return lo === hi ? num(lo) : `${num(lo)} to ${num(hi)}`; };
const W = 190, px = (cells) => +(5 + at(cells) * (W - 10)).toFixed(1);                          // the small strips in the table
const strip = (s) => {
  const H = 24, r = 3.6, marks = s.files.map((f) => { const x = px(f.cells); return s.assay === 'ATAC' ? `<rect x="${+(x - r).toFixed(1)}" y="8.400" width="7.200" height="7.200" rx="1.600" data-z="${f.size[0]}"/>` : `<circle cx="${x}" cy="12" r="${r}" data-z="${f.size[0]}"/>`; }).join('').replace(/(\.\d*?)0+"/g, '$1"');
  return `<svg class="strip" viewBox="0 0 ${W} ${H}" aria-hidden="true">${marks}</svg>`;
};
const q = (o) => '?' + Object.entries(o).map(([k, v]) => `${k}=${encodeURIComponent(v).replace(/%20/g, '+')}`).join('&amp;');

/* ---- the table */
const species = count(files.map((f) => f.species)), platforms = count(files.map((f) => f.platform));
const rows = studies.map((s) => `<tr data-a="${s.assay}" data-s="${esc(s.species.join('|'))}" data-p="${esc(s.platforms.join('|'))}" data-z="${count(s.files.map((f) => f.size[0])).join('')}" data-n="${s.files.length}" data-c="${s.cells}" data-w="${esc([s.authors, ...s.sources.slice(4), ...new Set(s.files.map((f) => f.acc).filter((a) => a !== s.gse))].join(' '))}"><td class="is-id"><a href="${s.gse}/">${s.gse}</a></td><td class="is-main">${esc(s.title)}${s.sources.length ? `<small>${esc(list(s.sources, 4))}</small>` : ''}</td><td>${well(s.assay)}</td><td>${s.species.join(', ')}<small>${s.platforms.map(esc).join(', ')}</small></td><td class="is-num">${s.files.length}</td><td class="is-num">${num(s.cells)}</td><td class="is-strip">${strip(s)}</td></tr>`).join('\n');
const option = (value, text = value) => `<option value="${esc(value)}">${esc(text)}</option>`;
const head = (key, text, cls = '') => `<th scope="col" data-key="${key}"${cls && ` class="${cls}"`}${key === 'gse' ? ' aria-sort="ascending"' : ''}><button type="button">${text}</button></th>`;
write('datasets/index.html', page({
  path: 'datasets/', section: 'datasets/', image: 'datasets', styles: ['datasets/datasets.css'], scripts: ['/assets/chain/plate.js', 'datasets/table.js'],
  title: 'Dataset Browser: 113 public single-cell studies | iAODE',
  description: '93 scATAC-seq and 20 scRNA-seq studies from NCBI GEO, 617 files in one format. Search by title, sample, species, platform and number of cells.',
  main: `<div class="f-wrap" data-kind="data">
<div class="f-two intro">
  <div class="f-text"><h1>Dataset Browser</h1>
    <p class="f-lead">The public data collected for the iAODE article: ${of('ATAC', studies).length} scATAC-seq studies with ${of('ATAC').length} files and ${of('RNA', studies).length} scRNA-seq studies with ${of('RNA').length} files, all from NCBI GEO.</p>
    <p>Every file is a filtered matrix of Cell Ranger in the 10x h5 format, peaks by cells for ATAC and genes by cells for RNA. Open a study for its files, their cells and their GEO records.</p>
    <p><a href="${BASE}statistics/">What the collection contains</a>, in five charts.</p></div>
  <well-plate site="iaode"></well-plate>
</div>
<h2 class="sr">All studies</h2>
<form class="f-filter" id="filter" role="search">
  <div class="f-search"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.500 15.500 5 5"/></svg><input type="search" name="q" placeholder="Title, sample, author or GEO number" aria-label="Search the studies" autocomplete="off"></div>
  <div class="f-seg" role="group" aria-label="Assay"><button type="button" data-assay="" aria-pressed="true">All</button><button type="button" data-assay="ATAC" data-kind="simulated" aria-pressed="false"><i class="f-well is-square"></i>ATAC</button><button type="button" data-assay="RNA" aria-pressed="false"><i class="f-well"></i>RNA</button></div>
  <select class="f-select" name="species" aria-label="Species"><option value="">Any species</option>${species.map((s) => option(s)).join('')}</select>
  <select class="f-select" name="platform" aria-label="Platform"><option value="">Any platform</option>${platforms.map((s) => option(s)).join('')}</select>
  <select class="f-select" name="size" aria-label="Size of the files"><option value="">Files of any size</option>${Object.entries(SIZES).map(([k, v]) => option(k, `${k[0].toUpperCase() + k.slice(1)}: ${v}`)).join('')}</select>
</form>
<p class="shown"><output id="shown" for="filter">113 studies, 617 files</output> <button type="button" class="f-link clear" id="clear" hidden>Clear all filters</button></p>
<div class="f-tablebox"><table class="f-table is-stack studies" id="studies" style="--k1:${px(1000)}px;--k2:${px(10000)}px;--k3:${px(100000)}px">
<thead><tr>${head('gse', 'Study')}${head('title', 'Title and sample')}${head('assay', 'Assay')}${head('species', 'Species and platform')}${head('files', 'Files', 'is-num')}${head('cells', 'Cells', 'is-num')}<th scope="col" class="is-strip">Cells per file${[[1000, '1k'], [10000, '10k'], [100000, '100k']].map(([v, t]) => `<i style="left:${px(v)}px">${t}</i>`).join('')}</th></tr></thead>
<tbody>
${rows}
</tbody></table></div>
<p id="none" class="f-lead" hidden>No study fits. <button type="button" class="f-link clear">Clear all filters</button></p>
</div>
<div class="f-section"></div>`,
}));

/* ---- one page per study */
studies.forEach((s, i) => {
  const what = s.assay === 'ATAC' ? 'Peaks' : 'Genes', most = Math.max(...s.files.map((f) => f.cells)), n = s.files.length, one = n === 1, mixedS = s.species.length > 1, mixedP = s.platforms.length > 1;
  const link = (key, v) => `<a href="../${q({ [key]: v })}">${esc(v)}</a>`, before = studies[(i || studies.length) - 1], after = studies[(i + 1) % studies.length];
  const near = (t, w, x) => `<a href="../${t.gse}/" rel="${x}"><span>${w}</span><b>${t.gse}</b> ${esc(t.title)}</a>`;
  const long = `${s.gse}: ${s.title}`;
  write(`datasets/${s.gse}/index.html`, page({
    path: `datasets/${s.gse}/`, section: 'datasets/', image: 'datasets', styles: ['datasets/datasets.css'], scripts: ['datasets/study.js'],
    title: (long.length > 100 ? long.slice(0, long.lastIndexOf(' ', 97)) + ' …' : long) + ' | iAODE',
    description: `sc${s.assay}-seq, ${s.species.join(' and ')}: ${one ? 'one file' : n + ' files'} with ${num(s.cells)} cells. GEO series ${s.gse}, ${s.authors}.`.slice(0, 158),
    main: `<div class="f-wrap study is-${s.assay}" data-kind="data">
<div class="f-head-block"><nav aria-label="Up"><a class="f-link" href="../">All data sets</a></nav><h1>${s.gse}</h1><p class="f-lead">${esc(s.title)}</p></div>
<dl class="f-facts">
<div><dt>Assay</dt><dd>${well(s.assay).replace(s.assay + '</span>', `sc${s.assay}-seq</span>`)}</dd></div>
<div><dt>Species</dt><dd>${s.species.map((v) => link('species', v)).join(', ')}</dd></div>
<div><dt>Platform</dt><dd>${s.platforms.map((v) => link('platform', v)).join(', ')}</dd></div>
<div><dt>Files</dt><dd>${n}</dd></div>
<div><dt>Cells</dt><dd>${num(s.cells)}</dd></div>
<div><dt>${what} per file</dt><dd>${range(s.files.map((f) => f.features))}</dd></div>
<div><dt>Size</dt><dd>${s.mb.toFixed(1)} MB</dd></div>
<div><dt>Authors</dt><dd>${esc(s.authors)}</dd></div>
</dl>
<p class="f-row out"><a class="f-btn" href="${GEO}${s.gse}">Open ${s.gse} in GEO</a>${s.sources.length ? `<span>Sample${s.sources.length > 1 ? 's' : ''}: ${esc(list(s.sources))}</span>` : ''}</p>
<h2>${one ? 'The file' : `The ${n} files`}</h2>
<figure class="swarm" data-study="${s.gse}"><canvas role="img" aria-label="Number of cells: ${esc(s.files.slice(0, 12).map((f) => `${f.acc} ${num(f.cells)}`).join(', '))}${n > 12 ? ' and more, see the table' : ''}"></canvas><figcaption class="f-cap">Cells per file. Filled: this study. Grey: the other ${of(s.assay).length - n} ${s.assay} files of the collection.</figcaption></figure>
<div class="f-tablebox"><table class="f-table is-stack files">
<thead><tr><th scope="col">Record</th><th scope="col">File</th><th scope="col">Sample</th>${mixedS ? '<th scope="col">Species</th>' : ''}${mixedP ? '<th scope="col">Platform</th>' : ''}<th scope="col">Cells</th><th scope="col" class="is-num">${what}</th><th scope="col" class="is-num">MB</th></tr></thead>
<tbody>
${s.files.map((f) => `<tr><td class="is-id"><a href="${GEO}${f.acc}">${f.acc}</a></td><td class="is-name">${esc(f.name).replace(/_/g, '_<wbr>')}</td><td class="is-from">${esc(f.source)}</td>${mixedS ? `<td class="is-from">${f.species}</td>` : ''}${mixedP ? `<td class="is-from">${esc(f.platform)}</td>` : ''}<td class="is-bar"><i style="width:${(f.cells / most * 100).toFixed(1)}%"></i><span>${num(f.cells)}</span></td><td class="is-num" data-u="${what.toLowerCase()}">${num(f.features)}</td><td class="is-num" data-u="MB">${f.mb}</td></tr>`).join('\n')}
</tbody></table></div>
<nav class="near" aria-label="Neighbouring studies">${near(before, 'Previous study', 'prev')}${near(after, 'Next study', 'next')}</nav>
</div>`,
  }));
});

/* ---- statistics, data for the drawings, styles and scripts */
statistics({ studies, files, of, sum, median, species, platforms, write, well, q });
write('datasets/files.json', JSON.stringify({ axis: [LO, HI], species, studies: studies.map((s) => [s.gse, s.assay, s.title]), files: files.map((f) => [f.study, f.cells, species.indexOf(f.species), f.acc, f.features]) }));
for (const f of ['datasets.css', 'table.js', 'study.js', 'files.js', 'statistics.js']) fs.copyFileSync(path.join(HERE, 'src', f), path.join(OUT, 'datasets', f));
console.log(`${studies.length} studies, ${files.length} files, ${num(sum(files.map((f) => f.cells)))} cells`);
