/* Search, filters and sorting of the table of studies. The state is kept in the address, so a selection can be sent to someone. */
const $ = (q) => document.querySelector(q), form = $('#filter'), table = $('#studies'), body = table.tBodies[0], plate = $('well-plate'), clear = document.querySelectorAll('.clear');
const rows = [...body.rows].map((tr) => ({ tr, gse: tr.cells[0].textContent, text: `${tr.cells[0].textContent} ${tr.cells[1].textContent} ${tr.dataset.w}`.toLowerCase(), title: tr.cells[1].textContent, assay: tr.dataset.a, species: tr.dataset.s.split('|'), platform: tr.dataset.p.split('|'), size: tr.dataset.z, files: +tr.dataset.n, cells: +tr.dataset.c }));
const from = new URLSearchParams(location.search), first = { files: -1, cells: -1 };
const state = { q: from.get('q') || '', type: /^(ATAC|RNA)$/i.test(from.get('type') || '') ? from.get('type').toUpperCase() : '', species: from.get('species') || '', platform: from.get('platform') || '', size: from.get('size') || '', sort: from.get('sort') || '' };
const known = (name, v) => [...form[name].options].find((o) => o.value.toLowerCase() === v.toLowerCase())?.value || '';
for (const name of ['species', 'platform', 'size']) { state[name] = known(name, state[name]); form[name].value = state[name]; }
form.q.value = state.q;

function sort() {
  const [key, turn] = state.sort ? [state.sort.replace(/^-/, ''), state.sort[0] === '-' ? -1 : 1] : ['gse', 1];
  const by = { gse: (r) => +r.gse.slice(3), title: (r) => r.title.toLowerCase(), assay: (r) => r.assay, species: (r) => r.species[0], files: (r) => r.files, cells: (r) => r.cells }[key] || ((r) => +r.gse.slice(3));
  rows.sort((a, b) => { const u = by(a), v = by(b); return (u < v ? -1 : u > v ? 1 : 0) * turn || a.gse.slice(3) - b.gse.slice(3); });
  body.append(...rows.map((r) => r.tr));
  for (const th of table.querySelectorAll('th[data-key]')) { if (th.dataset.key === key) th.setAttribute('aria-sort', turn > 0 ? 'ascending' : 'descending'); else th.removeAttribute('aria-sort'); }
}
function filter() {
  const words = state.q.toLowerCase().split(/\s+/).filter(Boolean), z = state.size[0]; let studies = 0, files = 0; const keep = [];
  for (const r of rows) {
    const ok = (!state.type || r.assay === state.type) && (!state.species || r.species.includes(state.species)) && (!state.platform || r.platform.includes(state.platform)) && (!z || r.size.includes(z)) && words.every((w) => r.text.includes(w));
    const marks = [...r.tr.querySelectorAll('.strip [data-z]')]; for (const m of marks) m.classList.toggle('off', !!z && m.dataset.z !== z);
    r.tr.hidden = !ok; if (ok) { studies++; files += z ? marks.filter((m) => m.dataset.z === z).length : r.files; keep.push(r.gse); }
  }
  const all = studies === rows.length; $('#shown').textContent = all ? `${studies} studies, ${files} files` : `${studies} of ${rows.length} studies, ${files} ${files === 1 ? 'file' : 'files'}${z ? ' of this size' : ''}`;
  $('#none').hidden = studies > 0; table.hidden = !studies; clear[0].hidden = all && !state.q;
  for (const b of form.querySelectorAll('[data-assay]')) b.setAttribute('aria-pressed', b.dataset.assay === state.type);
  if (plate.show) plate.show(all ? undefined : keep); else plate.only = all ? undefined : keep;      // the plate dims the other studies, or will when it has loaded
  const p = new URLSearchParams(Object.entries(state).filter(([, v]) => v)); history.replaceState(null, '', p.size ? `?${p}` : location.pathname);
}
form.addEventListener('submit', (e) => e.preventDefault());
form.addEventListener('input', (e) => { if (e.target.name) { state[e.target.name] = e.target.value.trim(); filter(); } });
for (const b of form.querySelectorAll('[data-assay]')) b.onclick = () => { state.type = b.dataset.assay; filter(); };
for (const b of clear) b.onclick = () => { form.reset(); Object.assign(state, { q: '', type: '', species: '', platform: '', size: '' }); filter(); form.q.focus(); };
for (const th of table.querySelectorAll('th[data-key]')) th.firstChild.onclick = () => { const k = th.dataset.key, now = th.getAttribute('aria-sort'), down = now ? now === 'ascending' : first[k] < 0; state.sort = (down ? '-' : '') + k; if (state.sort === 'gse') state.sort = ''; sort(); filter(); };
sort(); filter();
