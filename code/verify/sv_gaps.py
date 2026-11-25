"""Numerical ranks with singular-value gaps at the CCK tableaux (as Table A3 of the CRK paper).

Each tableau is refined by Gauss-Newton steps with an SVD pseudo-inverse in 100-digit arithmetic;
Jacobians are exact (forward-mode duals), not difference quotients.
    python sv_gaps.py   -> ../../data/verify/sv_gaps.json
"""
import json
import os
import sys
import time

import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual import D  # noqa: E402
from generic_system import System  # noqa: E402
from load import ROOT, load_json  # noqa: E402
from rk_trees import trees_upto  # noqa: E402

DPS = 100
CUT = mp.mpf(10) ** -40


def conv(fr):
    return mp.mpf(fr.numerator) / fr.denominator


def evalJ(S, x):
    one, zero = mp.mpf(1), mp.mpf(0)
    xs = [D.var(v, k, one) for k, v in enumerate(x)]
    eq = S.equations(xs, D.const(one), D.const(zero), conv)
    J = mp.matrix(len(eq), len(x))
    for i, e in enumerate(eq):
        for k, g in e.g.items():
            J[i, k] = g
    return [e.v for e in eq], J


def svd(J):
    U, Sg, V = mp.svd_r(J)
    return U, [Sg[i] for i in range(min(J.rows, J.cols))], V


def gap(sv):
    s1 = sv[0]
    r = sum(1 for v in sv if v > CUT * s1)
    out = {"rank": r, "sigma_r": mp.nstr(sv[r - 1] / s1, 3)}
    out["sigma_r+1"] = mp.nstr(sv[r] / s1, 3) if r < len(sv) else "-"
    return out


def refine(S, x, iters=3):
    for _ in range(iters):
        F, J = evalJ(S, x)
        r = max(abs(f) for f in F)
        if r < mp.mpf(10) ** (-DPS + 8):
            break
        U, sv, V = svd(J)
        k = sum(1 for v in sv if v > CUT * sv[0])
        Fm = mp.matrix(F)
        dx = mp.matrix(len(x), 1)
        for i in range(k):
            coef = sum(U[j, i] * Fm[j] for j in range(len(F))) / sv[i]
            for n in range(len(x)):
                dx[n] += coef * V[i, n]
        x = [x[n] - dx[n] for n in range(len(x))]
    F, J = evalJ(S, x)
    return x, max(abs(f) for f in F), J


def phi_span(S, x, p_minus_1):
    one, zero = mp.mpf(1), mp.mpf(0)
    A, bs = S.unpack(x, zero)
    ph = S.phis(A, one, zero, trees_upto(p_minus_1))
    ts = trees_upto(p_minus_1)
    M = mp.matrix(2 * S.s, len(ts))
    for k, t in enumerate(ts):
        for i in range(S.s):
            M[i, k] = ph[t][i].re
            M[S.s + i, k] = ph[t][i].im
    return M, ph


def run(name, levels):
    t0 = time.time()
    T = load_json(name)
    S = System(T.s, levels)
    x0 = S.pack(T)
    x, res, J = refine(S, x0)
    out = {"name": name, "unknowns": S.nx, "conditions": J.rows, "resid_refined": mp.nstr(res, 3),
           "shift": mp.nstr(max(abs(a - b) for a, b in zip(x, x0)), 3)}
    _, sv, _ = svd(J)
    g = gap(sv)
    g["dim"] = S.nx - g["rank"]
    out["jacobian"] = g
    p = levels[0][1]
    M, ph = phi_span(S, x, p - 1)
    _, svm, _ = svd(M)
    out["span_phi_rho<=p-1"] = gap(svm)
    A, bs = S.unpack(x, mp.mpf(0))
    if T.s == 6:
        # M_5(A) on six stages: rows Re Phi | -Im Phi (without Im b_1), trees of order <= 5
        ts = trees_upto(5)
        M5 = mp.matrix(len(ts), 11)
        for r, t in enumerate(ts):
            for i in range(6):
                M5[r, i] = ph[t][i].re
            for i in range(1, 6):
                M5[r, 5 + i] = -ph[t][i].im
        _, sv5, _ = svd(M5)
        out["M5"] = gap(sv5)
        # 37 conditions of the propagated level alone in the 41 unknowns
        S6 = System(6, [levels[0]])
        _, J6 = evalJ(S6, x[: S6.nx])
        _, sv6, _ = svd(J6)
        out["jacobian_level6"] = gap(sv6)
    cc = []
    for i in range(T.s):
        re = mp.fsum(A[i][j].re for j in range(i))
        im = mp.fsum(A[i][j].im for j in range(i))
        cc.append(mp.mpc(re, im))
    out["c_last_im"] = mp.nstr(mp.im(cc[-1]), 3)
    if T.s == 8:
        out["real_rows_max_im"] = mp.nstr(max(abs(A[i][j].im) for i in range(1, 3) for j in range(i)), 3)
        so2 = 0
        for i in range(2, 8):
            Ac = mp.fsum(mp.mpc(A[i][j].re, A[i][j].im) * cc[j] for j in range(i))
            so2 = max(so2, abs(Ac - cc[i] ** 2 / 2))
        out["stage_order2_resid_i>=3"] = mp.nstr(so2, 3)
        out["b2_both_levels"] = [mp.nstr(abs(mp.mpc(b[1].re, b[1].im)), 3) for b in bs]
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    mp.mp.dps = DPS
    res = {}
    for name, lev in [("CCK6(5)", [(6, 6), (5, 5)]), ("CCK6(5)-s", [(6, 6), (5, 5)]),
                      ("CCK7(6)", [(8, 7), (7, 6)]), ("CCK7-s(6)", [(8, 7), (7, 6)])]:
        r = run(name, lev)
        print(json.dumps(r, indent=1), flush=True)
        res[name] = r
    json.dump(res, open(os.path.join(ROOT, "data", "verify", "sv_gaps.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
