import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def page() -> str:
    return (ROOT / "site" / "index.html").read_text(encoding="utf-8")


def test_front_page_opens_the_tools_of_this_site() -> None:
    html = page()
    for name, address in (
        ("Continuity Explorer", "/iAODE/explorer/"),
        ("Dataset Browser", "/iAODE/datasets/"),
        ("Statistics", "/iAODE/statistics/"),
    ):
        assert name in html
        assert f'href="{address}"' in html


def test_public_page_contains_scpportal_tool_routes() -> None:
    html = page()
    assert "https://peterponyu.github.io/scportal/datasets/" in html
    assert "https://peterponyu.github.io/scportal/explorer/" in html
    assert "localhost" not in html.lower()
    assert "/iAODE/frontend/" not in html


def small_apps(folder: Path, runs: int = 2) -> tuple[Path, Path]:
    """Two minimal builds with the addresses and the data files that the site needs."""
    browser, explorer = folder / "browser", folder / "explorer"
    head = '<html><head><link rel="canonical" href="https://peterponyu.github.io/iAODE/{}"></head><body></body></html>'
    for path, address in ((browser / "datasets", "datasets/"), (browser / "statistics", "statistics/"), (browser / "datasets" / "GSE1", "datasets/GSE1/"),
                          (explorer, "explorer/"), (explorer / "explorer", "explorer/")):  # the last one forwards to explorer/
        path.mkdir(parents=True, exist_ok=True)
        (path / "index.html").write_text(head.format(address))
    (browser / "datasets" / "files.js").touch()
    (browser / "datasets" / "files.json").write_text('{"studies": [["GSE1", "ATAC"]]}')
    (explorer / "runs.js").touch()
    data = explorer / "data"
    for part in ("chunks", "metadata", "runs", "pca", "umap"):
        (data / part).mkdir(parents=True)
    (data / "manifest.json").write_text('{"total_chunks": 1, "total_simulations": 2}')
    (data / "chunks" / "chunk_0.json").write_text(json.dumps([{"id": i} for i in range(runs)]))
    (data / "runs.json").write_text('{"shapes": [{"key": "line", "ids": ["a", "b"]}]}')
    metadata = [f"metadata/{name}.json" for name in ("continuity_index", "metrics_summary", "parameter_lookup", "trajectory_index")]
    for file in ("runs/a.json", "runs/b.json", "pca/line.bin", "umap/line.bin", *metadata):
        (data / file).touch()
    return browser, explorer


def load_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location("assemble_site", ROOT / "scripts" / "assemble_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_site_is_assembled_and_every_link_resolves(tmp_path) -> None:
    script = load_script()
    script.main(*small_apps(tmp_path), tmp_path / "site")
    front = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert front.count("/assets/chain/chain.js") == 1
    for old in ("explorer/explorer/index.html", "404/index.html", "explorer/404/index.html", "explorer/404.html"):
        assert (tmp_path / "site" / old).is_file()  # the addresses used before still open
    sitemap = (tmp_path / "site" / "sitemap.xml").read_text()
    assert "https://peterponyu.github.io/iAODE/explorer/</loc>" in sitemap
    assert "explorer/explorer/" not in sitemap and "404" not in sitemap


def test_a_missing_page_stops_the_deployment(tmp_path) -> None:
    script = load_script()
    browser, explorer = small_apps(tmp_path)
    (browser / "statistics" / "index.html").unlink()
    with pytest.raises(SystemExit, match="broken links"):
        script.main(browser, explorer, tmp_path / "site")


def test_missing_simulation_runs_stop_the_deployment(tmp_path) -> None:
    script = load_script()
    with pytest.raises(SystemExit, match="incomplete"):
        script.main(*small_apps(tmp_path, runs=1), tmp_path / "site")


@pytest.mark.parametrize("file", ["runs/b.json", "umap/line.bin", "metadata/metrics_summary.json"])
def test_a_missing_file_of_the_explorer_stops_the_deployment(tmp_path, file) -> None:
    script = load_script()
    browser, explorer = small_apps(tmp_path)
    (explorer / "data" / file).unlink()
    with pytest.raises(SystemExit, match="incomplete"):
        script.main(browser, explorer, tmp_path / "site")


def test_a_missing_script_stops_the_deployment(tmp_path) -> None:
    script = load_script()
    browser, explorer = small_apps(tmp_path)
    (explorer / "runs.js").unlink()
    with pytest.raises(SystemExit, match="broken links"):
        script.main(browser, explorer, tmp_path / "site")


def test_a_missing_study_page_stops_the_deployment(tmp_path) -> None:
    script = load_script()
    browser, explorer = small_apps(tmp_path)
    (browser / "datasets" / "GSE1" / "index.html").unlink()
    with pytest.raises(SystemExit, match="study pages missing"):
        script.main(browser, explorer, tmp_path / "site")
