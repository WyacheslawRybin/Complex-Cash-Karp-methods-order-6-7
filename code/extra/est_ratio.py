"""Ratio of the embedded error estimate to the true local error along variable-step runs
(as Table est_ratio of the CRK paper, item R4-4 of its review).

For every accepted step, true = || y_{n+1} - u(t_n + h) || with u from (t_n, y_n) by DOP853 of scipy
(rtol 2.2e-14, atol 1e-16); estimate = || y_{n+1} - yhat_{n+1} ||.  Median over the accepted steps
with true > 1e-14, for each pair, problem and tolerance; geometric mean over the problems.
    python est_ratio.py     -> ../../data/est_ratio.json
"""
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "verify"))
import adaptive_check as AC  # noqa: E402

PROBS = ["VanderPol", "Rossler", "Lorenz5", "Kepler", "Brusselator"]
TOLS = [1e-4, 1e-6, 1e-8, 1e-10]
GROUPS = {6: ["CCK6(5)", "CCK6(5)-s", "CRK6(4)", "RK6-opt(4)", "DP6(5)", "Verner6(5)", "Vern6(5)"],
          7: ["CCK7(6)", "CCK7-s(6)", "CRK7(5)", "Verner7(6)", "Vern7"]}


def task(args):
    order, name, prob = args
    if not AC._G or AC._G.get("order") != order:
        AC._init(order)
        AC._G["order"] = order
    pr = AC._G["P"][prob]
    f = pr["f_np"]
    T = float(pr["T"])
    y0 = [float(v) for v in pr["y0"]]

    def freal(t, y):
        return np.real(np.asarray(f(t, y), dtype=complex))

    out = {}
    for tol in TOLS:
        rec = []
        AC.integrate(AC._G["PAIRS"][name], f, y0, T, tol, record=rec)
        ratios = []
        for (t, y, h, y1, y2) in rec:
            u = solve_ivp(freal, (t, t + h), y, method="DOP853", rtol=1e-14, atol=1e-16).y[:, -1]
            true = np.linalg.norm(y1 - u)
            if true > 1e-14:
                ratios.append(np.linalg.norm(y1 - y2) / true)
        out[f"{tol:g}"] = dict(n=len(ratios), median=float(np.median(ratios)) if ratios else None)
    return order, name, prob, out


def main():
    tasks = [(o, n, p) for o, names in GROUPS.items() for n in names if n in AC.pairs() for p in PROBS]
    res = {}
    with Pool(10) as pool:
        for order, name, prob, out in pool.imap_unordered(task, tasks):
            res.setdefault(name, {})[prob] = out
            print(order, name, prob, {k: (round(v["median"], 2) if v["median"] else None) for k, v in out.items()},
                  flush=True)
    table = {}
    for name, d in res.items():
        table[name] = {}
        for tol in TOLS:
            v = [d[p][f"{tol:g}"]["median"] for p in PROBS if d[p][f"{tol:g}"]["median"]]
            table[name][f"{tol:g}"] = math.exp(sum(math.log(x) for x in v) / len(v)) if v else None
        print(f"{name:12s}", "  ".join(f"{t}: {table[name][t]:.3g}" for t in table[name]))
    json.dump({"runs": res, "gmean": table}, open(os.path.join(HERE, "..", "..", "data", "est_ratio.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
