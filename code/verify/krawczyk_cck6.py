"""Computer-assisted re-proof of Theorem c6 and of the cascades at CCK6-opt(5) and CCK6-s(5)
(old names CCK6(5), CCK6(5)-s), written independently in Arb ball arithmetic (python-flint).

1. Refine the tableau on the solution set of the 38 equations E (assumption (W) + 32 conditions)
   by minimum-norm Newton iterations in 150-digit arithmetic.
2. Krawczyk test for E with four unknowns fixed (column-pivoted QR), box radius 1e-50.
3. Over the box: lower bound of |z| = |b_6 w_6|, enclosure of c_6, and ||I - Y J|| < 1 for a 37x37
   submatrix of the Jacobian of the 37 conditions (V is a 4-manifold, invariance of domain).
4. Cascade: over the box, the 3x3 matrix of Proposition emb4(c) and the matrices of the levels on
   three, two and one stage are nonsingular (||I - Y M|| < 1).

    python krawczyk_cck6.py      -> ../../data/verify/krawczyk_cck6.json
"""
import json
import os
import sys
import time
from fractions import Fraction

import mpmath as mp
import numpy as np
import scipy.linalg as sla
from flint import arb, arb_mat, ctx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cck6_system as SY  # noqa: E402
from dual import C, D  # noqa: E402
from load import ROOT, load_json  # noqa: E402
from rk_trees import trees_upto  # noqa: E402

DPS = 150
ctx.prec = 600
EPS = "1e-50"


# ---------------------------------------------------------------- helpers
def mpconv(fr):
    return mp.mpf(fr.numerator) / fr.denominator


def arbconv(fr):
    return arb(fr.numerator) / arb(fr.denominator)


def mp_eval(fun, x):
    """values and Jacobian in mpmath via duals"""
    one, zero = mp.mpf(1), mp.mpf(0)
    xs = [D.var(xi, k, one) for k, xi in enumerate(x)]
    eqs = fun(xs, D.const(one), D.const(zero), mpconv)
    F = [e.v for e in eqs]
    J = mp.matrix(len(eqs), len(x))
    for i, e in enumerate(eqs):
        for k, g in e.g.items():
            J[i, k] = g
    return F, J


def newton_minnorm(fun, x, tol, maxit=40):
    for it in range(maxit):
        F, J = mp_eval(fun, x)
        r = max(abs(f) for f in F)
        if r < tol:
            return x, r, it
        Jt = J.T
        dx = Jt * mp.lu_solve(J * Jt, mp.matrix(F))
        x = [x[k] - dx[k] for k in range(len(x))]
    F, _ = mp_eval(fun, x)
    return x, max(abs(f) for f in F), maxit


def to_arb(v):
    return arb(mp.nstr(v, DPS + 5, strip_zeros=False)) if not isinstance(v, arb) else v


def arb_eval(fun, xa, free):
    """values and Jacobian (columns `free`) at the arb vector xa"""
    one, zero = arb(1), arb(0)
    xs = [D.var(xa[k], k, one) if k in free else D.const(xa[k]) for k in range(len(xa))]
    eqs = fun(xs, D.const(one), D.const(zero), arbconv)
    col = {k: n for n, k in enumerate(free)}
    J = arb_mat(len(eqs), len(free))
    for i, e in enumerate(eqs):
        for k, g in e.g.items():
            J[i, col[k]] = g
    return [e.v for e in eqs], J


def mp_inv_to_arb(M):
    Y = mp.inverse(M)
    n = M.rows
    Ya = arb_mat(n, n)
    for i in range(n):
        for j in range(n):
            Ya[i, j] = to_arb(Y[i, j])
    return Ya


def inf_norm_upper(M):
    best = 0.0
    for i in range(M.nrows()):
        s = arb(0)
        for j in range(M.ncols()):
            s += abs(M[i, j])
        best = max(best, float(s.upper()))
    return best


def pivots(J, nfix):
    Jd = np.array([[float(J[i, k]) for k in range(J.cols)] for i in range(J.rows)])
    _, _, piv = sla.qr(Jd, pivoting=True)
    return sorted(piv[: J.cols - nfix].tolist()), sorted(piv[J.cols - nfix:].tolist())


def sel_cols(J, cols):
    M = mp.matrix(J.rows, len(cols))
    for i in range(J.rows):
        for n, k in enumerate(cols):
            M[i, n] = J[i, k]
    return M


# ---------------------------------------------------------------- main proof
def x_from_tableau(T):
    x = []
    for i in range(1, 6):
        for j in range(i):
            x += [mp.re(T.A[i][j]), mp.im(T.A[i][j])]
    b = T.levels[0][2]
    x += [mp.re(z) for z in b]
    x += [mp.im(z) for z in b[1:]]
    return x


def fit_beta(x):
    one, zero = mp.mpf(1), mp.mpf(0)
    w0, *_ = SY.w_vector(x, zero, one, zero)
    w1, *_ = SY.w_vector(x, one, one, zero)
    g = [w1[i] - w0[i] for i in (2, 3, 4)]
    num = den = mp.mpf(0)
    for gi, i in zip(g, (2, 3, 4)):
        for p, q in ((gi.re, w0[i].re), (gi.im, w0[i].im)):
            num += p * q
            den += p * p
    return -num / den


def prove(name):
    t0 = time.time()
    mp.mp.dps = DPS
    T = load_json(name)
    x = x_from_tableau(T)
    xb = x + [fit_beta(x)]
    E = SY.system_E
    xb, rE, it = newton_minnorm(E, xb, mp.mpf(10) ** (-DPS + 15))
    F37, J37 = mp_eval(lambda xs, o, z, cv: SY.conditions(xs[:SY.NX], o, z, conv=cv), xb[:SY.NX])
    r37 = max(abs(f) for f in F37)
    shift = max(abs(a - b) for a, b in zip(xb[:SY.NX], x))
    out = {"name": name, "refine_iters": it, "resid_E": mp.nstr(rE, 3), "resid_37": mp.nstr(r37, 3),
           "shift_from_45digit": mp.nstr(shift, 3), "beta": mp.nstr(xb[SY.NX], 8)}
    # ---- Krawczyk for E with 4 unknowns fixed
    _, JE = mp_eval(E, xb)
    free, fixed = pivots(JE, 4)
    out["fixed_unknowns"] = fixed
    Y = mp_inv_to_arb(sel_cols(JE, free))
    xa_pt = [to_arb(v) for v in xb]
    eps = arb(EPS)
    xa_box = [arb(xa_pt[k].mid(), eps) if k in free else xa_pt[k] for k in range(len(xb))]
    Fpt, _ = arb_eval(E, xa_pt, free)
    _, JX = arb_eval(E, xa_box, free)
    n = len(free)
    Fv = arb_mat(n, 1)
    dX = arb_mat(n, 1)
    for i in range(n):
        Fv[i, 0] = Fpt[i]
        dX[i, 0] = arb(0, eps)
    I = arb_mat(n, n)
    for i in range(n):
        I[i, i] = arb(1)
    Kmx = -(Y * Fv) + (I - Y * JX) * dX          # K(X) - x~
    worst = max(float(abs(Kmx[i, 0]).upper()) for i in range(n))
    out["krawczyk_E"] = {"ok": worst < float(eps.lower()), "K_minus_x_max": f"{worst:.2e}", "eps": EPS}
    # ---- quantities over the box
    one, zero = arb(1), arb(0)
    xs = xa_box
    w, b, c, Ac = SY.w_vector(xs[:SY.NX], xs[SY.NX], one, zero)
    z = b[5] * w[5]
    absz_low = (z.re * z.re + z.im * z.im).sqrt().lower()
    out["abs_z_lower"] = f"{float(absz_low):.3e}"
    out["c6_re"] = c[5].re.str(12, radius=True)
    out["c6_im"] = c[5].im.str(3, radius=True)
    out["Ac6_im"] = Ac[5].im.str(3, radius=True)
    # 37 conditions: 37x37 submatrix over the box, x-unknowns only
    free37, _ = pivots(J37, SY.NX - 37)
    Y37 = mp_inv_to_arb(sel_cols(J37, free37))
    cond = lambda xx, o, zz, cv: SY.conditions(xx[:SY.NX], o, zz, conv=cv)  # noqa: E731
    _, J37X = arb_eval(cond, xs[:SY.NX], free37)
    I37 = arb_mat(37, 37)
    for i in range(37):
        I37[i, i] = arb(1)
    out["V_manifold_norm"] = f"{inf_norm_upper(I37 - Y37 * J37X):.2e}"
    # ---- cascade levels
    out["cascade"] = cascade(xs[:SY.NX])
    out["seconds"] = round(time.time() - t0, 1)
    return out


def cascade(xs):
    one, zero = arb(1), arb(0)
    A, b = SY.unpack(xs, zero)
    e = [C(one, zero) for _ in range(6)]
    c = SY.matvec(A, e, zero)

    def AT(v):
        return [sum((v[i] * A[i][j] for i in range(j + 1, 6)), C(zero, zero)) for j in range(6)]

    d = [x - y for x, y in zip(AT(b), [b[j] * (one - c[j]) for j in range(6)])]
    bc = [b[i] * c[i] for i in range(6)]
    half = one / 2
    delta = [x - y * half for x, y in zip(AT(bc), [b[j] * (one - c[j] * c[j]) for j in range(6)])]
    d2 = [x - y for x, y in zip(AT(d), [d[j] * (one - c[j]) for j in range(6)])]
    vecs = [d, delta, d2]
    # sixth components are b_6 * kappa_k with real kappa (c_6 real on the box up to 1e-50)
    c6 = c[5].re
    kappa = [-(one - c6), -(one - c6 * c6) * half, (one - c6) * (one - c6)]
    M = arb_mat(3, 3)
    for k, v in enumerate(vecs):
        M[0, k] = v[4].re
        M[1, k] = v[4].im
        M[2, k] = kappa[k]
    Mm = mp.matrix(3, 3)
    for i in range(3):
        for k in range(3):
            Mm[i, k] = mp.mpf(M[i, k].mid().str(60, radius=False))
    Y = mp_inv_to_arb(Mm)
    I3 = arb_mat(3, 3)
    for i in range(3):
        I3[i, i] = arb(1)
    res = {"emb4_3x3_norm": f"{inf_norm_upper(I3 - Y * M):.2e}",
           "emb4_cond": mp.nstr(mp.norm(Mm, 1) * mp.norm(mp.inverse(Mm), 1), 4),
           "six_im_max": max(float(abs(v[5].im).upper()) for v in vecs)}
    # levels on q stages of order q, q = 3, 2, 1: rows Re Phi | -Im Phi over trees of order <= q
    ph = SY.phis(A, trees_upto(3), one, zero)
    for q in (3, 2, 1):
        ts = trees_upto(q)
        cols = [("re", i) for i in range(q)] + [("im", i) for i in range(1, q)]
        Mq = arb_mat(len(ts), len(cols))
        for r, t in enumerate(ts):
            for k, (part, i) in enumerate(cols):
                Mq[r, k] = ph[t][i].re if part == "re" else -ph[t][i].im
        Md = mp.matrix(len(ts), len(cols))
        for r in range(len(ts)):
            for k in range(len(cols)):
                Md[r, k] = mp.mpf(Mq[r, k].mid().str(60, radius=False))
        piv = pivots(Md, len(cols) - len(ts))[0]
        Ms = arb_mat(len(ts), len(ts))
        for r in range(len(ts)):
            for k, kk in enumerate(piv):
                Ms[r, k] = Mq[r, kk]
        Y = mp_inv_to_arb(sel_cols(Md, piv))
        Iq = arb_mat(len(ts), len(ts))
        for i in range(len(ts)):
            Iq[i, i] = arb(1)
        res[f"level{q}_norm"] = f"{inf_norm_upper(Iq - Y * Ms):.2e}"
    return res


def main():
    res = {}
    for name in ["CCK6(5)", "CCK6(5)-s"]:
        r = prove(name)
        print(json.dumps(r, indent=1))
        res[name] = r
    json.dump(res, open(os.path.join(ROOT, "data", "verify", "krawczyk_cck6.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
