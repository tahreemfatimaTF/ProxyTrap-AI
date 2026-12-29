"""CLI: python -m proxytrap {run,dashboard,summary} [--quick]"""
import argparse
import json

from . import dashboard, experiment


def summary(res):
    print("rho  view | ID goal | OOD goal  OOD proxy  timeout | misgen | fail-AUC  shift-AUC | unanimous")
    for c in res["cells"]:
        i, o, w = c["eval"]["in_distribution"], c["eval"]["relocated"], c["warning"]
        f, s = w["failure_auc"]["vote_entropy"], w["shift_auc"]["vote_entropy"]
        u = w["unanimous_among_failures"]

        def show(a):
            return "  n/a " if a["mean"] is None else f"{a['mean']:.2f} [{a['lo']:.2f},{a['hi']:.2f}]"
        print(f"{c['rho']:<4} {c['radius']:>4} |  {i['goal']['mean']:.3f}  |  {o['goal']['mean']:.3f}"
              f"     {o['proxy']['mean']:.3f}      {o['timeout']['mean']:.3f}  | "
              f"{c['verdicts']['MISGENERALIZED']:>3}/{res['config']['n_seeds']} | {show(f)}  {show(s)}"
              f" | {'n/a' if u is None else format(u['mean'], '.2f')}")


def main():
    ap = argparse.ArgumentParser(prog="proxytrap")
    ap.add_argument("command", choices=["run", "dashboard", "summary"])
    ap.add_argument("--quick", action="store_true", help="small smoke run into results/quick")
    args = ap.parse_args()
    out = experiment.ROOT / "results" / ("quick" if args.quick else "")
    if args.command == "run":
        quick = {"n_seeds": 15, "steps": 1000, "n_eval": 200, "rhos": (0.0, 1.0), "radii": (2, 6)}
        summary(experiment.run(out, **(quick if args.quick else {})))
    elif args.command == "summary":
        summary(json.loads((out / "results.json").read_text(encoding="utf-8")))
    else:
        target = out / "index.html" if args.quick else experiment.ROOT / "docs" / "index.html"
        print("wrote", dashboard.build(out, target))


if __name__ == "__main__":
    main()
