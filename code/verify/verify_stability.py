"""Independent re-check of Table tab:stability and of the linear-error statements.

P(z) = 1 + sum_k Re(b^T A^{k-1} 1) z^k for the propagated level; real interval, imaginary interval,
area of {|P| <= 1} and of the preference region {|e^z - P| <= |e^z|} in the left half-plane per s^2.
    python verify_stability.py   -> ../../data/verify/stability.json
"""
import json
import math
import os
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import ROOT, load_json, paths  # noqa: E402

mp.mp.dps = 40


def poly_from_tableau(T):
    m0, p0, b0 = T.levels[0]
    v = [mp.mpc(1)] * T.s
    co = [1.0]
    for _ in range(T.s):
        co.append(float(mp.re(mp.fsum(b0[i] * v[i] for i in range(m0)))))
        v = [mp.fsum(T.A[i][j] * v[j] for j in range(i)) for i in range(T.s)]
    while abs(co[-1]) < 1e-30:
        co.pop()
    return co


def poly_real(name):
    d = json.load(open(paths.inp("rk_tableaux.json"), encoding="utf-8"))[name]
    s = d["stages"]
    A = [[mp.mpf(0)] * s for _ in range(s)]
    for i, row in enumerate(d["A"]):
        for j, x in enumerate(row):
            A[i][j] = mp.mpf(x)
    b = [mp.mpf(x) for x in d["b"]]
    v = [mp.mpf(1)] * s
    co = [1.0]
    for _ in range(s):
        co.append(float(mp.fsum(b[i] * v[i] for i in range(s))))
        v = [mp.fsum(A[i][j] * v[j] for j in range(i)) for i in range(s)]
    while abs(co[-1]) < 1e-30:
        co.pop()
    return co


def P(co, z):
    r = np.zeros_like(z, dtype=complex)
    for c in reversed(co):
        r = r * z + c
    return r


def analyse(co, s):
    # real interval: first x < 0 with |P(x)| > 1
    x = -np.arange(0, 12, 1e-5)
    bad = np.nonzero(np.abs(P(co, x.astype(complex))) > 1 + 1e-12)[0]
    xr = x[bad[0] - 1] if len(bad) else -12.0
    xr = float(mp.findroot(lambda t: abs(sum(c * t ** k for k, c in enumerate(co))) - 1, xr))
    # imaginary interval [0, ymax]: |P(iy)| <= 1
    y = np.arange(1e-4, 6, 1e-5)
    a = np.abs(P(co, 1j * y))
    ymax = 0.0
    if a[0] <= 1:
        bad = np.nonzero(a > 1 + 1e-13)[0]
        ymax = float(y[bad[0] - 1]) if len(bad) else 6.0
    h = 0.004
    X, Y = np.meshgrid(np.arange(-8, 0, h) + h / 2, np.arange(-7, 7, h) + h / 2)
    Z = X + 1j * Y
    Pz = P(co, Z)
    area = float(np.count_nonzero(np.abs(Pz) <= 1)) * h * h
    pref = float(np.count_nonzero(np.abs(np.exp(Z) - Pz) <= np.abs(np.exp(Z)))) * h * h
    p = next(k for k in range(1, len(co)) if abs(co[k] - 1 / math.factorial(k)) > 1e-12) - 1 \
        if any(abs(co[k] - 1 / math.factorial(k)) > 1e-12 for k in range(1, len(co))) else len(co) - 1
    lin = (co[p + 1] if p + 1 < len(co) else 0.0) - 1 / math.factorial(p + 1)
    return {"s": s, "real": xr, "len/s": -xr / s, "ymax": ymax, "area/s2": area / s ** 2,
            "pref/s2": pref / s ** 2, "order_lin": p, "lin_err": abs(lin),
            "fact_eta": (co[p + 1] * math.factorial(p + 1)) if p + 1 < len(co) else 0.0,
            "amp_T6_0.5": float(abs(P(co, np.array([0.5j]))[0])) - 1}


def main():
    cases = {}
    for n in ["CCK6(5)", "CCK7(6)", "RK6-opt", "DP6(5)", "Verner6(5)", "Vern6(5)", "Butcher6", "CRK7-opt"]:
        T = load_json(n)
        s = {"Vern6(5)": 8, "CCK7(6)": 8}.get(n, T.s)
        cases[n] = analyse(poly_from_tableau(T), s)
    for n, key, s in [("Verner7(6)", "Verner7_1978", 10), ("Vern7", "VernerEfficient7", 9),
                      ("Butcher7", "Butcher7_sqrt21", 9), ("RKF7(8)", "Fehlberg7", 11)]:
        cases[n] = analyse(poly_real(key), s)
    for n, r in cases.items():
        print(f"{n:12s} s={r['s']:2d} real={r['real']:.4f} len/s={r['len/s']:.3f} ymax={r['ymax']:.4f} "
              f"area/s2={r['area/s2']:.3f} pref/s2={r['pref/s2']:.3f} p={r['order_lin']} lin={r['lin_err']:.3e} "
              f"(p+1)!eta={r['fact_eta']:.4f} amp(0.5i)-1={r['amp_T6_0.5']:.3e}")
    T6 = cases["CCK6(5)"]["lin_err"]
    for n in ["Verner6(5)", "RK6-opt", "Vern6(5)"]:
        print("linear error T6 /", n, T6 / cases[n]["lin_err"])
    out = os.path.join(ROOT, "data", "verify")
    json.dump(cases, open(os.path.join(out, "stability.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
