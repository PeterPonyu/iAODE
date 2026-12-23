# Continuity Explorer

Makes <https://peterponyu.github.io/iAODE/explorer/>: 320 simulated data sets with a known continuity, 16 shapes at
20 levels, 500 cells each.

```bash
npm run build      # writes out/, needs Node 22 or later and no packages
```

| File | What it does |
|---|---|
| `public/data/` | the runs as they were simulated: seven files with PCA and UMAP maps, pseudotime, cell types, six metrics and settings |
| `compact.mjs` | makes small files from them: one per shape and map, one JSON file per run, and `metrics.csv` |
| `build.mjs` | writes the page and copies the data |
| `src/runs.js` | reads the small files and draws a run; the start page uses it too |
| `src/explorer.js`, `src/explorer.css` | the explorer itself |

`compact.mjs` also turns the maps. PCA and UMAP leave the direction of their axes open, so every map is rotated, and mirrored
where needed, onto the map of the next level. Distances inside a map keep their proportions. The comment at the top of the
file explains the format.

The saved runs are served unchanged at `explorer/data/manifest.json`, `explorer/data/metadata/` and `explorer/data/chunks/`.
Keep these addresses: the earlier version of the site reads the same files.

The address keeps the selection, for example
`explorer/?a=clusters-fork-8@0.158&b=ring-3@0.93&map=umap&colour=type&metric=anisotropy`.

## Metrics

`LSE.py` at the top of this branch computes them from the variances along the principal axes of a run: spectral decay,
anisotropy, participation ratio, trajectory directionality, manifold dimensionality and noise resilience. All lie between
0 and 1, and higher means closer to one clean path. The page explains each of them.
