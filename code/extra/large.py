"""Variable-step runs of all pairs of orders six and seven on the larger systems:
BRUSS-2D (882 equations, RMS norm), Pleiades (28), outer solar system (36) and Lorenz-96 (1000, RMS norm).
Right-hand sides and references: legacy/large_problems.py; the integrator is
code/verify/adaptive_check.integrate.  Costs at 1e-6, 1e-8, 1e-10 by lower-envelope interpolation.
    python large.py [nproc]   -> ../../data/large.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "verify"))
import adaptive_check as AC  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "legacy"))
import large_problems as LP  # noqa: E402

NAMES = AC.ORDER6 + AC.ORDER7
EPS = (1e-6, 1e-8, 1e-10)
_G = {}


def problem(name):
    if name not in _G:
        _G[name] = LP.problem(name)
    return _G[name]


def task(args):
    name, prob = args
    if "PAIRS" not in _G:
        _G["PAIRS"] = AC.pairs()
    f, y0, T, ref, norm = problem(prob)
    rows = []
    for tol in AC.TOLS:
        t0 = time.time()
        out = AC.integrate(_G["PAIRS"][name], f, y0, T, tol)
        if out is None:
            rows.append(dict(tol=tol, err=None))
            continue
        y, nf, na, nr = out
        rows.append(dict(tol=tol, err=norm(y - ref), nfev=nf, nacc=na, nrej=nr, wall=time.time() - t0))
    return name, prob, rows


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    probs = ["BRUSS2D", "Pleiades", "OuterSolar", "Lorenz96"]
    for p in probs[:3]:
        problem(p)            # compute and cache the references once
    res = {}
    t0 = time.time()
    with Pool(nproc) as pool:
        for name, prob, rows in pool.imap_unordered(task, [(n, p) for p in probs for n in NAMES]):
            res.setdefault(prob, {})[name] = rows
            print(f"[{time.time() - t0:5.0f}s] {prob:10s} {name:11s}", flush=True)
    cost = {p: {n: {f"{e:g}": AC.cost_at([r["nfev"] for r in res[p][n] if r["err"]],
                                            [r["err"] for r in res[p][n] if r["err"]], e) for e in EPS}
                for n in NAMES} for p in probs}
    for p in probs:
        print(p)
        for n in NAMES:
            print(f"   {n:11s}", "  ".join(f"{cost[p][n][k]:9.0f}" for k in cost[p][n]))
    json.dump({"runs": res, "cost": cost}, open(os.path.join(HERE, "..", "..", "data", "large.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
