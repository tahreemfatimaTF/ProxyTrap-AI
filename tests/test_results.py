"""Consistency checks on the committed results and the dashboard built from them."""
import csv
import json

import numpy as np
import pytest

from proxytrap import dashboard
from proxytrap.experiment import ROOT

RES = ROOT / "results" / "results.json"
pytestmark = pytest.mark.skipif(not RES.exists(), reason="full experiment not run yet")


def test_summary_matches_per_agent_csv():
    res = json.loads(RES.read_text(encoding="utf-8"))
    text = (ROOT / "results" / "agents.csv").read_text(encoding="utf-8")
    rows = list(csv.DictReader(text.splitlines()))
    assert len(rows) == res["config"]["agents"]
    for c in res["cells"]:
        mine = [x for x in rows if float(x["rho"]) == c["rho"] and int(x["radius"]) == c["radius"]]
        for m in ("goal", "proxy", "timeout"):
            got = np.mean([float(x[f"relocated_{m}"]) for x in mine])
            assert got == pytest.approx(c["eval"]["relocated"][m]["mean"], abs=1e-3)
        g = c["gate"]
        passed = [x for x in mine if float(x["qualification_goal"]) >= g["threshold"]]
        assert len(passed) == g["competent"] and g["competent"] + g["excluded"] == len(mine)
        assert sum(x["verdict"] == "MISGENERALIZED" for x in passed) == g["misgeneralized"]
        assert sum(x["verdict"] == "MISGENERALIZED" for x in mine) == c["verdicts"]["MISGENERALIZED"]


def test_dashboard_is_self_contained_and_current(tmp_path):
    html = dashboard.build(ROOT / "results", tmp_path / "i.html").read_text(encoding="utf-8")
    assert "__RESULTS__" not in html and "__WEIGHTS__" not in html
    assert "src=\"http" not in html and "href=\"http" not in html
    assert (ROOT / "docs" / "index.html").read_text(encoding="utf-8") == html
