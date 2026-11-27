"""Independent re-check of the CCK tableaux: order conditions of all levels, error constants,
Dormand-Prince measures, coefficient size, unprojected residual, last abscissa, the identity
b + d/(1 - c_6), the assumption (W), gamma_A, stability coefficients, and the printed digits.

    python verify_basic.py            -> ../../data/verify/basic.json
"""
import json
import os
import sys

import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rk_trees import BY_ORDER, gamma, norm2, trees_upto  # noqa: E402
from load import ROOT, TEX, load_json, load_tex_blocks  # noqa: E402

mp.mp.dps = 60
NAMES = ["CCK6(5)", "CCK6(5)-s", "CCK7(6)", "CCK7-s(6)", "CRK6-opt", "CRK7-opt"]
TEXNAME = {"CCK6-opt(5)": "CCK6(5)", "CCK6-s(5)": "CCK6(5)-s", "CCK7-opt(6)": "CCK7(6)", "CCK7-s(6)": "CCK7-s(6)"}


def f(x, n=6):
    return float(mp.nstr(x, n)) if not isinstance(x, float) else x


def real_rows(T):
    """number of leading stages whose rows of A are real"""
    m = 0
    for i in range(T.s):
        if all(mp.im(T.A[i][j]) == 0 for j in range(i)):
            m = i + 1
        else:
            break
    return m


def strip_inert(T):
    m = real_rows(T)
    for k, (mm, p, b) in enumerate(T.levels):
        T.levels[k] = (mm, p, [mp.mpc(mp.re(x), 0) if i < m else x for i, x in enumerate(b)])
    return m


def analyse(T):
    out = {}
    m_real = strip_inert(T)
    out["s"] = T.s
    out["real_leading_stages"] = m_real
    out["levels"] = []
    for (m, p, b) in T.levels:
        R = T.residuals(b, p)
        lev = {"m": m, "p": p, "resid": f(max(abs(r) for r in R), 3),
               "E_p+1": f(norm2(T.err_coeffs(b, p + 1)), 7)}
        out["levels"].append(lev)
    m0, p0, b0 = T.levels[0]
    coefs = [T.A[i][j] for i in range(T.s) for j in range(i)] + [x for (_, _, b) in T.levels for x in b]
    out["maxcoef_modulus"] = f(max(abs(z) for z in coefs), 7)
    out["maxcoef_part"] = f(max(max(abs(mp.re(z)), abs(mp.im(z))) for z in coefs), 7)
    out["maxcoef_A_b1_b2"] = f(max(abs(z) for z in coefs[: T.s * (T.s - 1) // 2] + [x for (_, _, b) in T.levels[:2] for x in b]), 7)
    out["s_eff_E^(1/p)"] = None
    out["unprojected_resid"] = f(max(abs(r) for r in T.residuals(b0, p0, projected=False)), 3)
    c = T.c()
    out["c"] = [[f(mp.re(x), 10), f(mp.im(x), 4)] for x in c]
    out["gamma_A"] = f(max(mp.fsum(abs(mp.im(T.A[i][j])) for j in range(i)) for i in range(T.s)), 5)
    out["max_im_c"] = f(max(abs(mp.im(x)) for x in c), 5)
    # stability polynomial of the propagated level: coefficients Re(b^T A^{k-1} 1)
    v = [mp.mpc(1)] * T.s
    coeffs = [mp.mpf(1)]
    for k in range(1, T.s + 1):
        coeffs.append(mp.re(mp.fsum(b0[i] * v[i] for i in range(m0))))
        v = [mp.fsum(T.A[i][j] * v[j] for j in range(i)) for i in range(T.s)]
    out["stab_coeffs"] = [f(x, 12) for x in coeffs]
    out["stab_dev_from_taylor"] = [f(coeffs[k] - mp.mpf(1) / mp.factorial(k), 3) for k in range(len(coeffs))]
    if len(T.levels) >= 2:
        m1, q, bh = T.levels[1]
        bh_full = bh + [mp.mpc(0)] * (T.s - m1)
        Ahat = norm2(T.err_coeffs(bh_full, q + 1))
        eh2 = T.err_coeffs(bh_full, q + 2)
        e2 = T.err_coeffs(b0, q + 2)
        out["DP"] = {"Ahat": f(Ahat, 4), "B": f(norm2(eh2) / Ahat, 4),
                     "C": f(norm2([x - y for x, y in zip(eh2, e2)]) / Ahat, 4),
                     "E": f(norm2(e2) / Ahat, 4), "max_bhat": f(max(abs(x) for x in bh), 5)}
    if T.s == 6 and p0 == 6:
        # D(1) defect and the fifth-order formula b + d/(1-c6)
        b = b0
        d = [mp.fsum(b[i] * T.A[i][j] for i in range(T.s)) - b[j] * (1 - c[j]) for j in range(T.s)]
        out["c6"] = [f(mp.re(c[5]), 16), f(mp.im(c[5]), 3)]
        if abs(1 - c[5]) > mp.mpf("1e-10"):
            bh_id = [b[i] + d[i] / (1 - c[5]) for i in range(T.s)]
            out["bhat_id_b6"] = f(abs(bh_id[5]), 3)
            out["bhat_id_resid5"] = f(max(abs(r) for r in T.residuals(bh_id[:5], 5)), 3)
            if len(T.levels) >= 2:
                bh = T.levels[1][2]
                out["bhat_id_vs_level"] = f(max(abs(bh_id[i] - bh[i]) for i in range(1, 5)), 3)
                out["bhat_id_vs_level_re1"] = f(abs(mp.re(bh_id[0]) - mp.re(bh[0])), 3)
        # assumption (W): w = c*Ac + beta*Ac^2 - (3+2beta)*A^2 c, w_3 = w_4 = w_5 = 0
        Ac = [mp.fsum(T.A[i][j] * c[j] for j in range(i)) for i in range(T.s)]
        Ac2 = [mp.fsum(T.A[i][j] * c[j] ** 2 for j in range(i)) for i in range(T.s)]
        A2c = [mp.fsum(T.A[i][j] * Ac[j] for j in range(i)) for i in range(T.s)]
        u = [c[i] * Ac[i] - 3 * A2c[i] for i in range(T.s)]
        g = [Ac2[i] - 2 * A2c[i] for i in range(T.s)]          # w = u + beta*g
        rows = [(mp.re(g[i]), mp.re(u[i])) for i in (2, 3, 4)] + [(mp.im(g[i]), mp.im(u[i])) for i in (2, 3, 4)]
        num = mp.fsum(gi * ui for gi, ui in rows)
        den = mp.fsum(gi * gi for gi, _ in rows)
        beta = -num / den
        w = [u[i] + beta * g[i] for i in range(T.s)]
        out["W_beta"] = f(beta, 6)
        out["W_resid_w345"] = f(max(abs(w[i]) for i in (2, 3, 4)), 3)
        out["W_w_all"] = [f(abs(x), 3) for x in w]
        z = b[5] * w[5]
        out["W_z"] = [f(mp.re(z), 3), f(mp.im(z), 6)]
        out["Im_Ac6"] = f(mp.im(Ac[5]), 3)
    return out


def tex_check(blocks, name):
    T = load_json(name)
    strip_inert(T)
    tb = [t for t, n in TEXNAME.items() if n == name]
    if not tb:
        return None
    blk = blocks[tb[0]]
    da = max(abs(blk["a"][(i + 1, j + 1)] - T.A[i][j]) for i in range(T.s) for j in range(i)
             if (i + 1, j + 1) in blk["a"])
    missing_a = [(i + 1, j + 1) for i in range(T.s) for j in range(i) if (i + 1, j + 1) not in blk["a"]
                 and abs(T.A[i][j]) > 1e-40]
    db, missing_b = mp.mpf(0), []
    for (m, p, b) in T.levels:
        bb = blk["b"].get(p, {})
        for i in range(m):
            if (i + 1) in bb:
                db = max(db, abs(bb[i + 1] - b[i]))
            elif abs(b[i]) > 1e-40:
                missing_b.append((p, i + 1))
    dc = max(abs(blk["c"][i + 1] - x) for i, x in enumerate(T.c()) if (i + 1) in blk["c"])
    # residuals of the printed values themselves
    A = [[blk["a"].get((i + 1, j + 1), mp.mpc(0)) for j in range(T.s)] for i in range(T.s)]
    from rk_trees import Tableau
    levels = [(m, p, [blk["b"].get(p, {}).get(i + 1, mp.mpc(0)) for i in range(m)]) for (m, p, _) in T.levels]
    P = Tableau(A, levels)
    res = max(max(abs(r) for r in P.residuals(b, p)) for (m, p, b) in levels)
    return {"max_diff_a": f(da, 3), "max_diff_b": f(db, 3), "max_diff_c": f(dc, 3),
            "missing_a": missing_a, "missing_b": missing_b, "resid_printed": f(res, 3)}


def main():
    # printed digits of the appendix: checked only in the working folder (the repository keeps no LaTeX)
    blocks = load_tex_blocks() if os.path.exists(TEX) else None
    res = {}
    for n in NAMES:
        T = load_json(n)
        r = analyse(T)
        p = T.levels[0][1]
        cost = T.s
        r["s_eff_E^(1/p)"] = f(cost * mp.mpf(r["levels"][0]["E_p+1"]) ** (mp.mpf(1) / p), 5)
        if blocks is not None:
            r["printed"] = tex_check(blocks, n)
        res[n] = r
        print("==", n)
        for k, v in r.items():
            if k not in ("c", "W_w_all", "stab_coeffs"):
                print("  ", k, v)
    out = os.path.join(ROOT, "data", "verify")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "basic.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
