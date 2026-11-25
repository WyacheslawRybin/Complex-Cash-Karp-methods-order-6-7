"""Refine CCK7-s(6) (best point of search_cck7s.py) to 100 digits and store it in ../data/tableaux_cck.json.

The imaginary parts of the first three rows of A are kept at zero (real leading stages), the refinement
uses Gauss-Newton steps with an SVD pseudo-inverse in the remaining unknowns, and the inert imaginary
parts of the weights of the real stages are set to zero afterwards.
    python make_cck7s.py
"""
import json
import os
import sys

import mpmath as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "verify"))
sys.path.insert(0, HERE)
from generic_system import System  # noqa: E402
import sv_gaps as SV  # noqa: E402

mp.mp.dps = 110
OUT = os.path.join(HERE, "..", "data", "tableaux_cck.json")


def main():
    import search_cck7s as S
    best = json.load(open(os.path.join(HERE, "..", "data", "cck7s_polished.json")))[0]
    x_old = np.array(best["x"])
    A, W = S.P.unpack(x_old[None])
    A, W = A[0], [w[0] for w in W]
    Sy = System(8, [(8, 7), (7, 6)])
    x = []
    for i in range(1, 8):
        for j in range(i):
            z = complex(A[i, j])
            x += [mp.mpf(z.real), mp.mpf(z.imag) if i >= 3 else mp.mpf(0)]
    for (m, p), w in zip(Sy.levels, W):
        x += [mp.mpf(complex(z).real) for z in w[:m]] + [mp.mpf(complex(z).imag) for z in w[1:m]]
    # unknowns kept fixed: Im a_ij of the real rows 2, 3
    fixed = set()
    k = 0
    for i in range(1, 8):
        for j in range(i):
            if i < 3:
                fixed.add(k + 1)
            k += 2
    free = [n for n in range(len(x)) if n not in fixed]
    for it in range(8):
        F, J = SV.evalJ(Sy, x)
        r = max(abs(f) for f in F)
        print("iter", it, "resid", mp.nstr(r, 3), flush=True)
        if r < mp.mpf(10) ** -100:
            break
        Jf = mp.matrix(J.rows, len(free))
        for i in range(J.rows):
            for n, kk in enumerate(free):
                Jf[i, n] = J[i, kk]
        U, sv, V = SV.svd(Jf)
        kr = sum(1 for v in sv if v > SV.CUT * sv[0])
        dx = [mp.mpf(0)] * len(free)
        for i in range(kr):
            coef = mp.fsum(U[j, i] * F[j] for j in range(len(F))) / sv[i]
            for n in range(len(free)):
                dx[n] += coef * V[i, n]
        for n, kk in enumerate(free):
            x[kk] -= dx[n]
    # inert weights: Im b_2, Im b_3 of both levels (first three rows real)
    k = 2 * Sy.na
    for (m, p) in Sy.levels:
        im0 = k + m          # Im b_2 sits at k + m
        x[im0] = mp.mpf(0)   # Im b_2
        x[im0 + 1] = mp.mpf(0)   # Im b_3
        k += 2 * m - 1
    F, _ = SV.evalJ(Sy, x)
    print("final resid after zeroing inert", mp.nstr(max(abs(f) for f in F), 3))
    Az, bs = Sy.unpack(x, mp.mpf(0))
    ent = {"s": 8, "cost": 8, "projected": True, "levels": [[8, 7], [7, 6]],
           "A": [[[mp.nstr(Az[i][j].re, 60), mp.nstr(Az[i][j].im, 60)] for j in range(i)] for i in range(8)],
           "b": [[[mp.nstr(z.re, 60), mp.nstr(z.im, 60)] for z in b] for b in bs],
           "source": "search_cck7s.py + make_cck7s.py, start " + best["start"]}
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d["CCK7-s(6)"] = ent
    json.dump(d, open(OUT, "w"), indent=1)
    print("written", OUT)


if __name__ == "__main__":
    main()
