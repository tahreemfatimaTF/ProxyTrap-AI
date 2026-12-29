"""Inline the measured results and trained weights into one self-contained HTML page."""
from pathlib import Path


def build(results_dir, target):
    here, results_dir, target = Path(__file__).parent, Path(results_dir), Path(target)
    html = (here / "template.html").read_text(encoding="utf-8")
    for key, name in (("__RESULTS__", "results.json"), ("__WEIGHTS__", "weights.json")):
        html = html.replace(key, (results_dir / name).read_text(encoding="utf-8"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target
