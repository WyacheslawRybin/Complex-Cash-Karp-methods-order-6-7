"""CCK7-s(6): the pair (8,7)/(7,6) with the smallest coefficients, max|coef| -> min.

Sequential linear programming on the solution set: at x, with a basis N of the tangent space
(null space of the Jacobian of the 122 conditions), solve
    min t  s.t.  |coef_k|(x) + grad|coef_k| . N dz <= t,  |dz|_inf <= Delta,
then return to the set by minimum-norm Newton iterations; accept if max|coef| decreases.
Starts: the points of the stored CCK7 fronts with max|coef| < 0.6 (inputs/front_E_CCK7.json)
and CCK7(6) itself.  The fast numpy conditions are those of the order 7-8 code (legacy/);
the result is re-checked by code/verify.

    python search_cck7s.py      -> ../data/cck7s_search.json
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "legacy"))
sys.path.insert(0, HERE)
import paths  # noqa: E402
import optimize_E as O  # noqa: E402

F = O.Family("8,7/7,6")
P = F.P


def moduli_and_grad(x):
    nz = P.nz
    xx = np.zeros(2 * nz)
    xx[P.keep] = x
    re, im = xx[:nz], xx[nz:]
    m = np.hypot(re, im)
    G = np.zeros((nz, 2 * nz))
    with np.errstate(invalid="ignore", divide="ignore"):
        G[np.arange(nz), np.arange(nz)] = np.where(m > 0, re / m, 0)
        G[np.arange(nz), nz + np.arange(nz)] = np.where(m > 0, im / m, 0)
    return m, G[:, P.keep]


def tangent(x):
    r, J = F.rJ(x)
    U, s, Vt = np.linalg.svd(J)
    rank = int(np.sum(s > 1e-9 * s[0]))
    return Vt[rank:].T, np.max(np.abs(r)), rank


def slp(x, iters=400, delta=0.05):
    x = F.newton_project(x)
    best = np.max(moduli_and_grad(x)[0])
    for it in range(iters):
        N, res, rank = tangent(x)
        m, G = moduli_and_grad(x)
        GN = G @ N
        k = len(m)
        d = N.shape[1]
        c = np.zeros(d + 1)
        c[-1] = 1.0
        A_ub = np.hstack([GN, -np.ones((k, 1))])
        b_ub = -m
        bounds = [(-delta, delta)] * d + [(0, None)]
        lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not lp.success:
            delta /= 2
            continue
        xn = F.newton_project(x + N @ lp.x[:d])
        rn = np.max(np.abs(F.residual(xn)))
        mn = np.max(moduli_and_grad(xn)[0])
        if rn < 1e-12 and mn < best - 1e-13:
            x, best = xn, mn
            delta = min(delta * 1.5, 0.1)
        else:
            delta /= 2
        if delta < 1e-10:
            break
    return x, best


def abscissae(x):
    A, W = P.unpack(x[None])
    return A[0].sum(axis=1)


def main():
    d = json.load(open(paths.inp("front_E_CCK7.json")))
    starts = []
    for ch in d:
        for p in ch["points"]:
            if p["maxcoef"] is not None and p["maxcoef"] < 0.6 and p["resid"] < 1e-12:
                starts.append((ch["chain"] + f"|B={p['B']}", np.array(p["x"])))
    out = []
    t0 = time.time()
    for name, x0 in starts:
        x, mc = slp(x0)
        c = abscissae(x)
        gaps = min(abs(c[i] - c[j]) for i in range(8) for j in range(i))
        rec = dict(start=name, maxcoef=float(mc), E=float(F.error_constant(x)),
                   resid=float(np.max(np.abs(F.residual(x)))), min_abscissa_gap=float(gaps), x=x.tolist())
        out.append(rec)
        print(f"[{time.time() - t0:5.0f}s] {name:60s} maxcoef={mc:.6f} E={rec['E']:.4e} gap={gaps:.3f}",
              flush=True)
    out.sort(key=lambda r: r["maxcoef"])
    json.dump(out, open(os.path.join(HERE, "..", "data", "cck7s_search.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
