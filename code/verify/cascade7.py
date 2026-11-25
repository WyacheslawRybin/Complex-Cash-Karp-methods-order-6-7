"""Cash-Karp cascade on the coefficient matrix of CCK7-opt(6) and CCK7-s(6): for every level (m, q)
the minimum-norm projected weights of order q on the leading m stages (100 digits), their residual,
the rank of the linear system with its singular-value gap, and the error constant E_{q+1}.
    python cascade7.py   -> ../../data/verify/cascade7.json
"""
import json
import os
import sys

import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generic_system import System  # noqa: E402
from load import ROOT, load_json  # noqa: E402
from rk_trees import BY_ORDER, gamma, norm2, sigma, trees_upto  # noqa: E402
import sv_gaps as SV  # noqa: E402

mp.mp.dps = 100
LEVELS = [(7, 6), (6, 5), (5, 4), (4, 3), (3, 2), (2, 2), (1, 1)]


def run(name, s=8, pair=((8, 7), (7, 6)), levels=LEVELS, real_stages=3):
    T = load_json(name)
    S = System(s, list(pair))
    x, res, _ = SV.refine(S, S.pack(T))
    A, _ = S.unpack(x, mp.mpf(0))
    ph = S.phis(A, mp.mpf(1), mp.mpf(0), trees_upto(8))
    out = {"refined_resid": mp.nstr(res, 3)}
    for m, q in levels:
        ts = trees_upto(q)
        cols = [("re", i) for i in range(m)] + [("im", i) for i in range(real_stages, m)]
        M = mp.matrix(len(ts), len(cols))
        r = mp.matrix(len(ts), 1)
        for k, t in enumerate(ts):
            for n, (part, i) in enumerate(cols):
                M[k, n] = ph[t][i].re if part == "re" else -ph[t][i].im
            r[k] = mp.mpf(1) / gamma(t)
        U, sv, V = SV.svd(M)
        rank = sum(1 for v in sv if v > SV.CUT * sv[0])
        sol = [mp.mpf(0)] * len(cols)
        for i in range(rank):
            c = mp.fsum(U[j, i] * r[j] for j in range(len(ts))) / sv[i]
            for n in range(len(cols)):
                sol[n] += c * V[i, n]
        resid = max(abs(mp.fsum(M[k, n] * sol[n] for n in range(len(cols))) - r[k]) for k in range(len(ts)))
        b = [mp.mpc(0)] * m
        for n, (part, i) in enumerate(cols):
            b[i] += sol[n] if part == "re" else mp.mpc(0, sol[n])
        e = [(mp.re(mp.fsum(b[i] * mp.mpc(ph[t][i].re, ph[t][i].im) for i in range(m))) - mp.mpf(1) / gamma(t)) / sigma(t)
             for t in BY_ORDER[q + 1]] if q + 1 <= 8 else []
        out[f"({m},{q})"] = {"rows": len(ts), "cols": len(cols), "rank": rank,
                             "sigma_r": mp.nstr(sv[rank - 1] / sv[0], 3),
                             "sigma_r+1": mp.nstr(sv[rank] / sv[0], 3) if rank < len(sv) else "-",
                             "resid": mp.nstr(resid, 3), "E_q+1": mp.nstr(norm2(e), 4) if e else None,
                             "max_b": mp.nstr(max(abs(z) for z in b), 4),
                             "b": [[mp.nstr(mp.re(z), 50), mp.nstr(mp.im(z), 50)] for z in b]}
    return out


def main():
    res = {n: run(n) for n in ["CCK7(6)", "CCK7-s(6)"]}
    L6 = [(5, 5), (4, 4), (3, 3), (2, 2), (1, 1)]
    for n in ["CCK6(5)", "CCK6(5)-s"]:
        res[n] = run(n, 6, ((6, 6), (5, 5)), L6, 1)
    for n, v in res.items():
        print(n, v["refined_resid"])
        for k, x in v.items():
            if k != "refined_resid":
                print("  ", k, {kk: vv for kk, vv in x.items() if kk != "b"})
    json.dump(res, open(os.path.join(ROOT, "data", "verify", "cascade7.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
