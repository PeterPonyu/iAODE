/* The files of one study among all files of the same assay. */
import { load, swarm } from './files.js';
const figure = document.querySelector('[data-study]'), d = await load(), gse = figure.dataset.study, assay = d.studies.find((s) => s[0] === gse)[1];
swarm(figure, { rows: [{ items: d.files.filter((f) => f.assay === assay) }], axis: d.axis, ticks: [100, 1000, 10000, 100000], on: (f) => f.gse === gse, base: '../' });
