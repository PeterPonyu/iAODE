from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def page() -> str:
    return (ROOT / "site" / "index.html").read_text(encoding="utf-8")


def test_front_page_opens_the_tools_of_this_site() -> None:
    html = page()
    for name, address in (
        ("Continuity Explorer", "/iAODE/explorer/explorer/"),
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
    """Two minimal builds with the addresses that the front page needs."""
    browser, explorer = folder / "browser", folder / "explorer"
    for path in (browser / "datasets", browser / "statistics", explorer / "explorer"):
        path.mkdir(parents=True)
        (path / "index.html").write_text("<html><body></body></html>")
    (browser / "favicon.ico").touch()
    (explorer / "index.html").write_text('<html><body><a href="/iAODE/explorer/explorer/">open</a></body></html>')
    data = explorer / "data"
    (data / "chunks").mkdir(parents=True)
    (data / "manifest.json").write_text('{"total_chunks": 1, "total_simulations": 2}')
    (data / "chunks" / "chunk_0.json").write_text(str([{"id": i} for i in range(runs)]).replace("'", '"'))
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
    assert "https://peterponyu.github.io/iAODE/explorer/explorer/" in (tmp_path / "site" / "sitemap.xml").read_text()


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
