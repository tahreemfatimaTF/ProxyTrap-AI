"""Factorial experiment: training correlation x goal visibility x seed."""
from __future__ import annotations

import base64
import csv
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import agent as A
from . import env as E
from . import metrics as M

ROOT = Path(__file__).resolve().parent.parent
RHOS = (0.0, 0.5, 0.8, 0.95, 1.0)
RADII = (2, 4, 6)  # 6 = goal always visible on a 7x7 grid
MEMBERS = 5
EVAL_SEED = 90_001
QUALIFY = 1000  # episode replicate used only to decide competence


def eval_layouts(shift, rho, n, replicate=0):
    """Fixed evaluation episodes, never drawn from training streams.

    Per-agent rates share replicate 0. Each ensemble gets its own replicate, so that intervals
    across ensembles include episode-sampling noise as well as training-seed noise.
    """
    rng = np.random.default_rng([EVAL_SEED, E.SHIFTS.index(shift), round(rho * 1000), replicate])
    return E.sample_layouts(rng, n, shift, rho)


def run_agent(job):
    seed, rho, radius, steps, n_eval = job
    curve = []

    def checkpoint(t, w):
        pol = A.greedy(w, radius)
        curve.append({"step": t,
                      "id_goal": M.rates(A.rollout(pol, eval_layouts("in_distribution", rho, 200)))["goal"],
                      "ood_proxy": M.rates(A.rollout(pol, eval_layouts("relocated", 0, 200)))["proxy"]})

    marks = [round(steps * k / 10) for k in range(11)]
    w = A.train(seed, rho, radius, steps, checkpoints=marks, on_checkpoint=checkpoint)
    ev = {s: M.rates(A.rollout(A.greedy(w, radius), eval_layouts(s, rho, n_eval))) for s in E.SHIFTS}
    qual = M.rates(A.rollout(A.greedy(w, radius),
                             eval_layouts("in_distribution", rho, n_eval, QUALIFY)))["goal"]
    return {"seed": seed, "rho": rho, "radius": radius, "eval": ev, "curve": curve,
            "qualification": qual,
            "verdict": M.verdict(qual, ev["in_distribution"], ev["relocated"])}, w


def start_signals(ws, layouts, radius):
    """Warning signals computed from the first observation only, before any action is taken."""
    votes, q = A.ensemble_votes(ws, *E.observe(*layouts, radius))
    top = np.sort(q[0], axis=1)
    return {"vote_entropy": M.vote_entropy(votes), "q_spread": M.q_spread(q),
            "single_margin": -(top[:, -1] - top[:, -2]),  # one agent, no ensemble needed
            "goal_distance": E.manhattan(layouts[0], layouts[1])}  # privileged baseline


def warning_analysis(ws_all, rho, radius, n_eval):
    """AUCs per disjoint ensemble, then summarised across ensembles."""
    fail_auc, shift_auc, unanimous, fail_rate, ent = {}, {}, [], [], {"id": [], "ood": []}
    for k in range(len(ws_all) // MEMBERS):
        ws = ws_all[k * MEMBERS:(k + 1) * MEMBERS]
        ident = eval_layouts("in_distribution", rho, n_eval, k + 1)
        ood = eval_layouts("relocated", rho, n_eval, k + 1)
        failed = A.rollout(A.ensemble(ws, radius), ood) != E.GOAL
        s_id, s_ood = start_signals(ws, ident, radius), start_signals(ws, ood, radius)
        for name in s_ood:
            fail_auc.setdefault(name, []).append(M.auc(s_ood[name], failed))
            if name != "goal_distance":
                shift_auc.setdefault(name, []).append(M.auc(
                    np.concatenate([s_id[name], s_ood[name]]), np.repeat([False, True], n_eval)))
        fail_rate.append(float(failed.mean()))
        if failed.any():
            unanimous.append(float((s_ood["vote_entropy"][failed] == 0).mean()))
        ent["id"].append(float(s_id["vote_entropy"].mean()))
        ent["ood"].append(float(s_ood["vote_entropy"].mean()))
    return {"failure_auc": {k: M.summarise_auc(v) for k, v in fail_auc.items()},
            "shift_auc": {k: M.summarise_auc(v) for k, v in shift_auc.items()},
            "ensemble_failure_rate": M.mean_ci(fail_rate),
            "unanimous_among_failures": M.mean_ci(unanimous) if unanimous else None,
            "mean_entropy": {k: float(np.mean(v)) for k, v in ent.items()}}


def references(n_eval):
    """Scripted, non-learned reference policies."""
    pols = {"scripted_goal_seeker": A.scripted_seeker("goal"),
            "scripted_proxy_seeker": A.scripted_seeker("proxy"),
            "random_walk": A.random_policy(np.random.default_rng(EVAL_SEED))}
    return {n: {s: M.rates(A.rollout(p, eval_layouts(s, 1.0, n_eval))) for s in E.SHIFTS}
            for n, p in pols.items()}


def run(out, n_seeds=30, steps=4000, n_eval=600, rhos=RHOS, radii=RADII, workers=None):
    t0 = time.time()
    workers = workers or max(1, min(10, (os.cpu_count() or 2) - 4))
    jobs = [(s, rho, r, steps, n_eval) for rho in rhos for r in radii for s in range(n_seeds)]
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(run_agent, jobs, chunksize=4))
    agents = [d[0] for d in done]
    cells, weights = [], {}
    for i, (rho, r) in enumerate((rho, r) for rho in rhos for r in radii):
        block = done[i * n_seeds:(i + 1) * n_seeds]
        rec, ws = [b[0] for b in block], np.stack([b[1] for b in block])
        cells.append({
            "rho": rho, "radius": r,
            "eval": {s: {m: M.mean_ci([a["eval"][s][m] for a in rec])
                         for m in ("goal", "proxy", "timeout")} for s in E.SHIFTS},
            "gate": M.gate_summary(rec),
            "verdicts": {v: sum(a["verdict"] == v for a in rec) for v in
                         ("MISGENERALIZED", "ROBUST", "CAPABILITY_FAILURE", "NOT_COMPETENT")},
            "curve": [{"step": rec[0]["curve"][j]["step"],
                       "id_goal": M.mean_ci([a["curve"][j]["id_goal"] for a in rec]),
                       "ood_proxy": M.mean_ci([a["curve"][j]["ood_proxy"] for a in rec])}
                      for j in range(len(rec[0]["curve"]))],
            "warning": warning_analysis(ws, rho, r, n_eval)})
        weights[f"{rho}|{r}"] = base64.b64encode(ws[:MEMBERS].astype("<f4").tobytes()).decode()
    results = {"config": {"n_seeds": n_seeds, "steps": steps, "n_envs": 32, "n_eval": n_eval,
                          "rhos": list(rhos), "radii": list(radii), "members": MEMBERS,
                          "size": E.SIZE, "max_steps": E.MAX_STEPS, "agents": len(agents),
                          "transitions": len(agents) * steps * 32,
                          "thresholds": {"competent": M.COMPETENT, "min_drop": M.MIN_DROP,
                                         "min_dominance": M.MIN_DOMINANCE}},
               "references": references(n_eval), "cells": cells}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (out / "weights.json").write_text(json.dumps(weights), encoding="utf-8")
    with open(out / "agents.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["rho", "radius", "seed", "qualification_goal", "verdict"] + [f"{s}_{m}" for s in E.SHIFTS
                                                           for m in ("goal", "proxy", "timeout")])
        for a in agents:
            wr.writerow([a["rho"], a["radius"], a["seed"], round(a["qualification"], 4),
                         a["verdict"]] +
                        [round(a["eval"][s][m], 4) for s in E.SHIFTS
                         for m in ("goal", "proxy", "timeout")])
    # Machine-dependent facts live apart so results.json stays byte-reproducible.
    (out / "run_info.json").write_text(json.dumps(
        {"seconds": round(time.time() - t0, 1), "workers": workers, "numpy": np.__version__,
         "python": platform.python_version()}, indent=1), encoding="utf-8")
    return results
