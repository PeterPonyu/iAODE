"""Put the start page, the dataset browser and the Continuity Explorer together and check the result.

python scripts/assemble_site.py <browser/out> <explorer/out> <target folder>

The two apps are built from the branch `frontend`. The script stops with an error if a link inside the site
leads nowhere or if data files are missing, so a broken site is never published.
"""
import json
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import unquote, urldefrag, urljoin

BASE = "/iAODE/"
HOST = "https://peterponyu.github.io"
SITE = Path(__file__).resolve().parents[1] / "site"
LATER = ("earlier/",)  # the workflow adds the earlier version of the site after this script
# The earlier version reads the saved runs too, from explorer/data/: manifest.json, chunks/ and these files. Their addresses must not change.
METADATA = ("continuity_index", "metrics_summary", "parameter_lookup", "trajectory_index")


def assemble(browser, explorer, target):
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise SystemExit(f"{target} is not empty")
    shutil.copytree(browser, target, dirs_exist_ok=True)
    shutil.copytree(explorer, target / "explorer")
    shutil.copytree(SITE, target, dirs_exist_ok=True)
    for old in ("404/index.html", "explorer/404.html", "explorer/404/index.html"):  # the error pages of the earlier version
        (target / old).parent.mkdir(exist_ok=True)
        shutil.copy(SITE / "404.html", target / old)
    (target / ".nojekyll").touch()


def pages(target):
    return sorted(target.rglob("*.html"))


def write_sitemap(target):
    """All pages except the error page and the pages that only forward to a new address."""
    urls = []
    for page in pages(target):
        url = f"{HOST}{BASE}{page.parent.relative_to(target).as_posix()}/".replace("/./", "/")
        if page.name == "index.html" and f'<link rel="canonical" href="{url}">' in page.read_text(encoding="utf-8"):
            urls.append(url)
    rows = "\n".join(f"  <url><loc>{url}</loc></url>" for url in sorted(urls))
    (target / "sitemap.xml").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{rows}\n</urlset>\n',
        encoding="utf-8")
    return len(urls)


def broken_links(target):
    """Every address below /iAODE/ in the pages, their preview pictures and the imports of the scripts must be files of the site."""
    bad, seen = [], 0
    looks = {"*.html": r'(?:href|src|action)="([^"]+)"|property="og:image" content="([^"]+)"',
             "*.js": r"(?:from|import\()\s*'(\.[^']+)'",
             "*.css": r"""url\(["']?([^"')]+)["']?\)"""}
    for kind, look in looks.items():
        for file in sorted(target.rglob(kind)):
            here = f"{HOST}{BASE}{file.relative_to(target).as_posix()}"
            for match in re.finditer(look, file.read_text(encoding="utf-8")):
                link = next(group for group in match.groups() if group)
                url = urldefrag(urljoin(here, link.replace("&amp;", "&")))[0].split("?")[0]
                if not url.startswith(HOST + BASE) or url[len(HOST + BASE):].startswith(LATER):
                    continue
                seen += 1
                goal = target / unquote(url[len(HOST + BASE):])
                if not (goal.is_file() or (goal / "index.html").is_file()):
                    bad.append(f"{file.relative_to(target)} -> {link}")
    return seen, bad


def check_simulation(target):
    """The saved runs are complete, and so are the small files made from them."""
    data = target / "explorer" / "data"
    manifest = json.loads((data / "manifest.json").read_text())
    chunks = sorted((data / "chunks").glob("chunk_*.json"))
    count = 0
    for chunk in chunks:
        content = json.loads(chunk.read_text())
        count += len(content if isinstance(content, list) else content.get("simulations", content))
    if len(chunks) != manifest["total_chunks"] or count != manifest["total_simulations"]:
        raise SystemExit(f"simulation data incomplete: {count} runs in {len(chunks)} files")
    shapes = json.loads((data / "runs.json").read_text())["shapes"]
    wanted = [data / "runs" / f"{run}.json" for shape in shapes for run in shape["ids"]]
    wanted += [data / kind / f"{shape['key']}.bin" for shape in shapes for kind in ("pca", "umap")]
    wanted += [data / "metadata" / f"{name}.json" for name in METADATA]
    missing = [file.name for file in wanted if not file.is_file()]
    if missing or sum(len(shape["ids"]) for shape in shapes) != count:
        raise SystemExit(f"files of the explorer incomplete: {', '.join(missing[:10]) or 'runs.json'}")
    return count


def check_studies(target):
    """Every study of the drawings has its page."""
    studies = json.loads((target / "datasets" / "files.json").read_text())["studies"]
    missing = [gse for gse, *_ in studies if not (target / "datasets" / gse / "index.html").is_file()]
    if missing:
        raise SystemExit(f"study pages missing: {', '.join(missing[:10])}")
    return len(studies)


def main(browser, explorer, target):
    target = Path(target)
    assemble(Path(browser), Path(explorer), target)
    urls = write_sitemap(target)
    runs, studies = check_simulation(target), check_studies(target)
    seen, bad = broken_links(target)
    if bad:
        raise SystemExit(f"{len(bad)} broken links:\n" + "\n".join(bad[:30]))
    print(f"{len(pages(target))} pages, {urls} in the sitemap, {seen} internal links resolve, {studies} studies, {runs} simulated runs")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
