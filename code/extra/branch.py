"""Distance of the complex stages to the branch cut of (r^2)^(3/2) (Appendix test problems, Limitations).

For a complex position difference Q = X + iH relative to a center, r^2 = |X|^2 - |H|^2 + 2i X.H can reach the
branch cut of the principal square root only if |H| >= |X|.  Along the variable-step runs we recompute the stage
arguments Y_i = y_n + h sum_j a_ij k_j of every accepted step and record eta = max |Im Q| / |Re Q| over the stages
and the centers: the origin (Kepler), the two primaries (Arenstorf), all pairs of bodies (N-body problems).
    python branch.py [nproc]     -> ../../data/branch.json
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "verify"))
sys.path.insert(0, os.path.join(HERE, "..", "legacy"))
import adaptive_check as AC  # noqa: E402
import large_problems as LP  # noqa: E402

PAIRS = ["CCK6(5)", "CCK6(5)-s", "CRK6(4)", "CCK7(6)", "CCK7-s(6)", "CRK7(5)"]
PROBS = ["Kepler", "Arenstorf", "Pleiades", "OuterSolar"]
MU = 0.012277471
_G = {}


def positions(prob, Y):
    """list of complex position differences (arrays of dimension 2 or 3)"""
    if prob == "Kepler":
        return [Y[:2]]
    if prob == "Arenstorf":
        q = Y[:2]
        return [q - np.array([-MU, 0.0]), q - np.array([1 - MU, 0.0])]
    if prob == "Pleiades":
        q = np.stack([Y[0:7], Y[7:14]], axis=1)
    else:
        q = Y[:18].reshape(6, 3)
    n = len(q)
    return [q[j] - q[i] for i in range(n) for j in range(i + 1, n)]


def eta_step(pair, f, prob, t, y, h):
    A = pair["A"]
    s = len(pair["b"])
    c = A.sum(axis=1)
    K = np.zeros((s, y.size), complex)
    worst = 0.0
    for i in range(s):
        Y = y + h * (A[i, :i] @ K[:i]) if i else y.astype(complex)
        for d in positions(prob, Y):
            re, im = np.linalg.norm(d.real), np.linalg.norm(d.imag)
            worst = max(worst, im / re if re > 0 else np.inf)
        K[i] = f(t + c[i] * h, Y)
    return worst


def task(args):
    name, prob = args
    if "PAIRS" not in _G:
        _G["PAIRS"] = AC.pairs()
        AC._init(7)
    pair = _G["PAIRS"][name]
    if prob in ("Kepler", "Arenstorf"):
        pr = AC._G["P"][prob]
        f, y0, T = pr["f_np"], np.array([float(v) for v in pr["y0"]]), float(pr["T"])
    else:
        f, y0, T, _, _ = LP.problem(prob)
    rows = []
    for tol in AC.TOLS:
        rec = []
        out = AC.integrate(pair, f, y0, T, tol, record=rec)
        if out is None:
            continue
        eta = max(eta_step(pair, f, prob, t, y, h) for (t, y, h, _, _) in rec)
        rows.append(dict(tol=tol, eta=float(eta), nacc=len(rec)))
    return name, prob, rows


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    res = {}
    with Pool(nproc) as pool:
        for name, prob, rows in pool.imap_unordered(task, [(n, p) for n in PAIRS for p in PROBS]):
            res.setdefault(name, {})[prob] = rows
            e_all = max(r["eta"] for r in rows)
            e6 = max([r["eta"] for r in rows if r["tol"] <= 1.01e-6] or [0])
            print(f"{name:11s} {prob:11s} max eta {e_all:.3f}, tol<=1e-6: {e6:.3f}", flush=True)
    json.dump(res, open(os.path.join(HERE, "..", "..", "data", "branch.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
