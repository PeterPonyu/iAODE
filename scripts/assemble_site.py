"""Put the front page, the dataset browser and the Continuity Explorer together and check the result.

python scripts/assemble_site.py <browser/out> <explorer/out> <target folder>

The two apps are built from the branch `frontend`. The script stops with an error if a link inside the site
leads nowhere or if the simulated data are incomplete, so a broken site is never published.
"""
import json
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import unquote, urldefrag, urljoin

BASE = "/iAODE/"
HOST = "https://peterponyu.github.io"
STRIP = '<script src="/assets/chain/chain.js" defer></script>'
SITE = Path(__file__).resolve().parents[1] / "site"


def assemble(browser, explorer, target):
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise SystemExit(f"{target} is not empty")
    shutil.copytree(browser, target, dirs_exist_ok=True)
    shutil.copytree(explorer, target / "explorer")
    shutil.copytree(SITE, target, dirs_exist_ok=True)
    (target / ".nojekyll").touch()


def pages(target):
    return sorted(target.rglob("*.html"))


def add_strip(target):
    """One line per page: it shows how this site connects to the other public sites."""
    for page in pages(target):
        text = page.read_text(encoding="utf-8")
        if STRIP not in text:
            page.write_text(text.replace("</body>", STRIP + "</body>", 1), encoding="utf-8")


def write_sitemap(target):
    urls = [f"{HOST}{BASE}{page.parent.relative_to(target).as_posix()}/".replace("/./", "/")
            for page in pages(target) if page.name == "index.html" and "404" not in page.parts]
    rows = "\n".join(f"  <url><loc>{url}</loc></url>" for url in sorted(urls))
    (target / "sitemap.xml").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{rows}\n</urlset>\n',
        encoding="utf-8")
    return len(urls)


def broken_links(target):
    """Every address below /iAODE/ in the pages must be a file of the site."""
    bad, seen = [], 0
    for page in pages(target):
        here = f"{HOST}{BASE}{page.relative_to(target).as_posix()}"
        for link in re.findall(r'(?:href|src)="([^"]+)"', page.read_text(encoding="utf-8")):
            url = urldefrag(urljoin(here, link.replace("&amp;", "&")))[0].split("?")[0]
            if not url.startswith(HOST + BASE):
                continue
            seen += 1
            file = target / unquote(url[len(HOST + BASE):])
            if not (file.is_file() or (file / "index.html").is_file()):
                bad.append(f"{page.relative_to(target)} -> {link}")
    return seen, bad


def check_simulation(target):
    data = target / "explorer" / "data"
    manifest = json.loads((data / "manifest.json").read_text())
    chunks = sorted((data / "chunks").glob("chunk_*.json"))
    count = 0
    for chunk in chunks:
        content = json.loads(chunk.read_text())
        count += len(content if isinstance(content, list) else content.get("simulations", content))
    if len(chunks) != manifest["total_chunks"] or count != manifest["total_simulations"]:
        raise SystemExit(f"simulation data incomplete: {count} runs in {len(chunks)} files")
    return count


def main(browser, explorer, target):
    target = Path(target)
    assemble(Path(browser), Path(explorer), target)
    add_strip(target)
    urls = write_sitemap(target)
    runs = check_simulation(target)
    seen, bad = broken_links(target)
    if bad:
        raise SystemExit(f"{len(bad)} broken links:\n" + "\n".join(bad[:30]))
    print(f"{len(pages(target))} pages, {urls} in the sitemap, {seen} internal links resolve, {runs} simulated runs")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
