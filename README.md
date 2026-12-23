<div align="center">
  <a href="https://peterponyu.github.io/">
    <img src="https://peterponyu.github.io/assets/badges/iAODE.svg" width="64" alt="iAODE">
  </a>
</div>

# Data pages of the iAODE site

This branch holds two parts of <https://peterponyu.github.io/iAODE/> and the data behind them.

| Folder | What it makes |
|---|---|
| [`datasetsui/`](datasetsui) | the [Dataset Browser](https://peterponyu.github.io/iAODE/datasets/) with 113 public studies, and the [statistics](https://peterponyu.github.io/iAODE/statistics/) of the collection |
| [`sc-continuity-explorer/`](sc-continuity-explorer) | the [Continuity Explorer](https://peterponyu.github.io/iAODE/explorer/) with 320 simulated data sets of known continuity |
| [`shell.mjs`](shell.mjs) | head, header and foot of every page in both parts |

The Python package, the start page and the style sheets are on the branch [`main`](https://github.com/PeterPonyu/iAODE).

## Build

Node 22 or later is enough. There are no packages to install.

```bash
(cd datasetsui && npm run build)
(cd sc-continuity-explorer && npm run build)
```

Each command writes plain HTML, CSS and JavaScript to `out/` in its folder. The site is served below `/iAODE/`;
for another address, set `BASE_PATH`, for example `BASE_PATH=/test/ npm run build`.

To look at the whole site, put the parts together with the script on `main`:

```bash
python scripts/assemble_site.py <datasetsui/out> <sc-continuity-explorer/out> preview/iAODE
python -m http.server --directory preview      # http://localhost:8000/iAODE/
```

## Publishing

The workflow `pages.yml` on `main` builds both folders from this branch, adds the start page, checks every link and
publishes the site. A push to this branch does not publish by itself; start that workflow afterwards.

## Data

| Files | Content |
|---|---|
| `ATACdatasets.json`, `RNAdatasets.json` | the files of the 113 studies with title, authors, species, tissue and platform, from `ATAC_parse_datasets.py` and `RNA_parse_datasets.py` |
| `ATAC_h5_analysis.json`, `RNA_h5_analysis.json` | number of cells and of peaks or genes, and size of every file |
| `sc-continuity-explorer/public/data/` | the 320 simulated runs, from `simulator.py` |
| `latent_space_simulator.py`, `LSE.py` | the simulator and the six metrics |

The species of GSE206767 and GSE216175 was corrected from mouse to human on 23 December 2026 after the GEO record.
