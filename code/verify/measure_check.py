"""Spot check of the measured error constants (fixed step, multiple precision) with an own integrator.

C(h) = ||y_N - y(T)|| / h^p on N = N0 * 2^k, one Richardson step, converged if the last two
extrapolations agree to 1%.  Problems and references of the old papers (read-only).
    python measure_check.py   -> ../../data/verify/measure_check.json
"""
import importlib.util
import json
import os
import sys
from multiprocessing import Pool

import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from load import ROOT, load_json, paths  # noqa: E402

BASE = os.path.join(paths.CODE, "legacy")
N0 = {"Dahlquist": 20, "pendulum": 20, "quadratic": 20, "exponential": 40, "nonautonomous": 40,
      "VanderPol": 40, "Rossler": 40, "Bouali": 100, "Lorenz05": 20, "Lorenz5": 200,
      "Kepler": 200, "RigidBody": 40, "Brusselator": 100}
CASES = [("CCK6(5)", 34, p) for p in ["quadratic", "exponential", "VanderPol", "Lorenz05", "RigidBody", "Rossler"]] + \
        [("CCK6(5)-s", 34, p) for p in ["quadratic", "VanderPol", "Lorenz05"]] + \
        [("CCK7(6)", 45, p) for p in ["quadratic", "exponential", "VanderPol", "Lorenz05"]]


def problems():
    sys.path.insert(0, BASE)
    spec = importlib.util.spec_from_file_location("problems_old", os.path.join(BASE, "problems.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(case):
    name, dps, prob = case
    mp.mp.dps = dps
    m = problems()
    pr = m.P[prob]
    ref = m.references()[prob]
    ref = [mp.mpf(v) for v in ref]
    T = load_json(name)
    s, (m0, p, b) = T.s, T.levels[0]
    A = T.A
    c = [mp.fsum(A[i][j] for j in range(i)) for i in range(s)]
    Tend = mp.mpf(pr["T"])
    rows, ext = [], []
    for k in range(-2, 9):
        N = int(N0[prob] * 2 ** k) if k >= 0 else max(2, N0[prob] // 2 ** (-k))
        h = Tend / N
        y = [mp.mpf(v) for v in pr["y0"]]
        t = mp.mpf(0)
        for _ in range(N):
            K = []
            for i in range(s):
                Y = [y[n] + h * mp.fsum(A[i][j] * K[j][n] for j in range(i)) for n in range(len(y))]
                K.append(pr["f_mp"](t + c[i] * h, Y))
            y = [mp.re(y[n] + h * mp.fsum(b[i] * K[i][n] for i in range(m0))) for n in range(len(y))]
            t = t + h
        err = mp.sqrt(mp.fsum((y[n] - ref[n]) ** 2 for n in range(len(y))))
        C = err / h ** p
        rows.append((N, float(err), float(C)))
        if len(rows) >= 2:
            ext.append(2 * rows[-1][2] - rows[-2][2])
        if len(ext) >= 2 and abs(ext[-1] - ext[-2]) <= 0.01 * abs(ext[-1]):
            break
        if err < mp.mpf(10) ** (-dps + 4):
            break
    conv = len(ext) >= 2 and abs(ext[-1] - ext[-2]) <= 0.01 * abs(ext[-1])
    return case, {"rows": rows, "C": ext[-1] if ext else None, "converged": conv,
                  "order_last": float(mp.log(rows[-2][1] / rows[-1][1], 2)) if len(rows) > 1 else None}


ALL = list(N0)
if len(sys.argv) > 1 and sys.argv[1] == "cck7":
    CASES = [(n, 45, p) for n in ("CCK7-s(6)", "CCK7(6)") for p in ALL]
    OUTNAME = "measure_cck7.json"
else:
    OUTNAME = "measure_check.json"


def main():
    out = {}
    with Pool(10) as pool:
        for case, r in pool.imap_unordered(run, CASES):
            key = f"{case[0]}|{case[2]}"
            out[key] = r
            print(key, f"C={r['C']:.4g}" if r["C"] is not None else None, "conv" if r["converged"] else "NOT conv",
                  f"order {r['order_last']:.3f}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "data", "verify", OUTNAME), "w"), indent=1)


if __name__ == "__main__":
    main()
