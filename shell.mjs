/* The frame of every page built on this branch: head data, header, foot. The look itself (style sheets, fonts, mark, light/dark switch)
   lives once, with the start page, in site/assets/ on the branch `main`; the pages here only link to it. */
export const BASE = process.env.BASE_PATH || '/iAODE/', HOST = 'https://peterponyu.github.io';
export const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
export const num = (n) => Math.round(n).toLocaleString('en-US');

const NAV = [['explorer/', 'Explorer', 'simulated'], ['datasets/', 'Data sets', 'data'], ['statistics/', 'Statistics', 'data'], ['#method', 'Method', 'methods'], ['#software', 'Software and article', 'code']];

/* path: address below the base; styles, scripts: addresses below the base; section: the part of the site the page belongs to */
export function page({ path, title, description, image, section, styles = [], scripts = [], head = '', main }) {
  const url = HOST + BASE + path, pic = `${HOST}${BASE}assets/og/${image}.png`;
  const nav = NAV.map(([to, name, kind]) => `<a href="${BASE}${to}" data-kind="${kind}"${to === section ? ` aria-current="${path === section ? 'page' : 'true'}"` : ''}>${name}</a>`).join('');
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${esc(title)}</title>
<meta name="description" content="${esc(description)}">
<meta name="robots" content="index, follow">
<link rel="canonical" href="${url}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="iAODE">
<meta property="og:title" content="${esc(title)}">
<meta property="og:description" content="${esc(description)}">
<meta property="og:url" content="${url}">
<meta property="og:image" content="${pic}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="theme-color" content="#ffffff" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#0d1116" media="(prefers-color-scheme: dark)">
<link rel="icon" href="${BASE}assets/iaode.svg" type="image/svg+xml">
<script src="${BASE}assets/theme.js"></script>
<link rel="stylesheet" href="${BASE}assets/family.css">
<link rel="stylesheet" href="${BASE}assets/site.css">
${styles.map((s) => `<link rel="stylesheet" href="${BASE}${s}">\n`).join('')}${head}</head>
<body class="f-page">
<a class="f-skip" href="#main">Skip to the content</a>
<header class="f-head"><div class="f-wrap">
  <a class="f-brand" href="${BASE}"><img src="${BASE}assets/iaode.svg" alt="">iAODE</a>
  <nav class="f-nav" aria-label="Site">${nav}</nav>
  <button class="f-theme" data-theme-toggle aria-label="Light or dark"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="8.5"/><path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="currentColor"/></svg></button>
</div></header>
<main id="main">
${main}
</main>
<footer class="f-foot"><div class="f-wrap"><a href="${HOST}/">Zeyu Fu</a><a href="https://github.com/PeterPonyu/iAODE">Code on GitHub</a><a href="https://doi.org/10.5281/zenodo.18453103">doi:10.5281/zenodo.18453103</a><a href="https://github.com/PeterPonyu/iAODE/blob/main/LICENSE">MIT licence</a><a href="${BASE}earlier/">Earlier version of this site</a></div></footer>
${scripts.map((s) => `<script ${s.endsWith('plate.js') ? 'defer' : 'type="module"'} src="${s.startsWith('/') ? s : BASE + s}"></script>\n`).join('')}<script src="/assets/chain/chain.js" defer></script>
</body>
</html>
`;
}

/* A page that has moved. The rest of the address (query and anchor) comes along. */
export const moved = (path, to, name) => `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${esc(name)}</title>
<meta name="description" content="This page has moved to ${HOST}${BASE}${to}">
<link rel="canonical" href="${HOST}${BASE}${to}">
<link rel="icon" href="${BASE}assets/iaode.svg" type="image/svg+xml">
<script>location.replace('${BASE}${to}' + location.search + location.hash)</script>
<meta http-equiv="refresh" content="1; url=${BASE}${to}">
<script src="${BASE}assets/theme.js"></script>
<link rel="stylesheet" href="${BASE}assets/family.css">
</head>
<body class="f-page"><main class="f-wrap f-section"><h1>${esc(name)}</h1><p class="f-lead">This page is now at <a href="${BASE}${to}">${HOST.slice(8)}${BASE}${to}</a>.</p></main></body>
</html>
`;
