# Dataset Browser

Makes <https://peterponyu.github.io/iAODE/datasets/>, one page for each of the 113 studies, and
<https://peterponyu.github.io/iAODE/statistics/>.

```bash
npm run build      # writes out/, needs Node 22 or later and no packages
```

| File | What it does |
|---|---|
| `src/data/*.json` | the studies and their files: 93 scATAC-seq studies with 434 files, 20 scRNA-seq studies with 183 files |
| `build.mjs` | reads the data and writes the table, the study pages and `files.json` |
| `statistics.mjs` | writes the statistics page |
| `src/table.js` | search, filters and sorting of the table; they are kept in the address, for example `?type=RNA&species=Mouse` |
| `src/files.js` | the drawing with one dot per file, also used on the start page |
| `src/study.js`, `src/statistics.js` | the drawings on the study pages and the statistics page |
| `src/datasets.css` | styles of these pages; the shared ones are in `site/assets/` on `main` |

To add or correct a study, change the files in `src/data/` and build again. Every number on the pages is counted from them.
