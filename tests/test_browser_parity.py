"""The dashboard's JavaScript policy must reproduce the Python policy episode by episode."""
import base64
import json
import shutil
import subprocess

import numpy as np
import pytest

from proxytrap import agent as A
from proxytrap import env as E
from proxytrap.experiment import EVAL_SEED, MEMBERS, ROOT

JS = """
const fs=require('fs'),D=JSON.parse(fs.readFileSync(0,'utf8'));
const C={max_steps:D.max_steps},N=D.N,SP=2*N-1,H=SP*SP,F=H+1,M=D.M,S={},W={},key=()=>'';
%s
const out=D.cases.map(c=>{const b=Buffer.from(c.w,'base64'),
  w=new Float32Array(b.buffer.slice(b.byteOffset,b.byteOffset+b.length));
  return c.who.map(m=>D.eps.map(e=>episode(...e,m,w,c.radius)))});
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_policy_matches_python(tmp_path):
    path = ROOT / "results" / "weights.json"
    if not path.exists():
        pytest.skip("full experiment not run yet")
    weights = json.loads(path.read_text(encoding="utf-8"))
    html = (ROOT / "proxytrap" / "template.html").read_text(encoding="utf-8")
    code = html.split("// ---- learned policy")[1].split("window.PT")[0].split("\n", 1)[1]
    layouts = E.sample_layouts(np.random.default_rng(EVAL_SEED), 150, "relocated")
    cases, expected = [], []
    for key, blob in weights.items():
        radius = int(key.split("|")[1])
        ws = np.frombuffer(base64.b64decode(blob), "<f4").reshape(MEMBERS, 2, E.N_FEATURES, E.N_ACTIONS)
        cases.append({"w": blob, "radius": radius, "who": [0, MEMBERS - 1, "ens"]})
        pols = [A.greedy(ws[0], radius), A.greedy(ws[-1], radius), A.ensemble(ws, radius)]
        expected.append([A.rollout(p, layouts).tolist() for p in pols])
    payload = {"N": E.SIZE, "M": MEMBERS, "max_steps": E.MAX_STEPS, "cases": cases,
               "eps": np.stack(layouts, 1).tolist()}
    script = tmp_path / "parity.js"
    script.write_text(JS % code, encoding="utf-8")
    run = subprocess.run(["node", str(script)], input=json.dumps(payload), text=True,
                         capture_output=True, check=True)
    assert json.loads(run.stdout) == expected
