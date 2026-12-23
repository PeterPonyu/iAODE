"""Draw the small pictures of the front page from the data of the Continuity Explorer.

python scripts/draw_previews.py path/to/explorer/data site/index.html

It replaces the two blocks between <!-- previews --> and <!-- metrics --> markers.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

NAMES = {"linear": "Linear", "branching": "Branching", "cyclic": "Cyclic", "discrete": "Discrete clusters"}
METRICS = [
    ("spectral_decay", "Spectral decay"), ("anisotropy", "Anisotropy"),
    ("participation_ratio", "Participation ratio"), ("trajectory_directionality", "Trajectory directionality"),
    ("manifold_dimensionality", "Manifold dimensionality"), ("noise_resilience", "Noise resilience"),
]


def load(folder):
    runs = []
    for path in sorted(Path(folder, "chunks").glob("chunk_*.json")):
        data = json.loads(path.read_text())
        part = data if isinstance(data, list) else data.get("simulations", data)
        runs += list(part.values()) if isinstance(part, dict) else part
    return runs


def picture(run, size=200, pad=12, steps=6):
    """500 cells as dots, in six steps of pseudotime."""
    xy, time = run["embeddings"]["umap"], run["metadata"]["pseudotime"]
    xs, ys = [p[0] for p in xy], [p[1] for p in xy]
    scale = (size - 2 * pad) / max(max(xs) - min(xs), max(ys) - min(ys))
    mid = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    low, high = min(time), max(time)
    groups = defaultdict(list)
    for (x, y), t in zip(xy, time):
        px, py = size / 2 + (x - mid[0]) * scale, size / 2 - (y - mid[1]) * scale
        groups[min(steps - 1, int((t - low) / (high - low or 1) * steps))].append(f"M{px:.0f} {py:.0f}h0")
    paths = "".join(f'<path class="t{k}" d="{"".join(groups[k])}"/>' for k in sorted(groups))
    return f'<svg viewBox="0 0 {size} {size}" aria-hidden="true">{paths}</svg>'


def previews(runs):
    out = []
    for kind, name in NAMES.items():
        own = [r for r in runs if r["parameters"]["trajectory_type"] == kind]
        if kind == "discrete":
            own = [r for r in own if r["parameters"]["continuity"] == 0]
            text = f"{len([r for r in runs if r['parameters']['trajectory_type'] == kind])} runs, from separate clusters to one trajectory"
        else:
            text = f"{len(own)} runs, continuity 0.85 to 0.99"
        level = 0 if kind == "discrete" else 0.95
        run = min(own, key=lambda r: abs(r["parameters"]["continuity"] - level))
        out.append(f'<a class="run" href="/iAODE/explorer/explorer/">{picture(run)}<b>{name}</b><span>{text}</span></a>')
    return "\n".join(out)


def curves(runs, w=170, h=92):
    out = []
    for key, name in METRICS:
        lines = []
        for kind in ("linear", "branching", "cyclic"):
            level = defaultdict(list)
            for r in runs:
                if r["parameters"]["trajectory_type"] == kind:
                    level[r["parameters"]["continuity"]].append(r["metrics"][key])
            points = [((c - 0.85) / 0.14 * (w - 8) + 4, h - 4 - sum(v) / len(v) * (h - 8)) for c, v in sorted(level.items())]
            lines.append(f'<polyline class="{kind}" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}"/>')
        out.append(
            f'<figure><figcaption>{name}</figcaption><svg viewBox="0 0 {w} {h}" role="img" aria-label="{name} rises with continuity in all three trajectory types">'
            f'<path class="grid" d="M4 4H{w - 4}M4 {h / 2:.0f}H{w - 4}M4 {h - 4}H{w - 4}"/>{"".join(lines)}</svg></figure>')
    return "\n".join(out)


def main(folder, page):
    runs, page = load(folder), Path(page)
    text = page.read_text()
    for name, block in (("previews", previews(runs)), ("metrics", curves(runs))):
        text, n = re.subn(rf"(<!-- {name} -->).*?(<!-- /{name} -->)", lambda m: f"{m[1]}\n{block}\n{m[2]}", text, flags=re.S)
        if n != 1:
            raise SystemExit(f"{page} needs one {name} block")
    page.write_text(text)
    print(f"{len(runs)} runs drawn, page {len(text) / 1024:.0f} KB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
