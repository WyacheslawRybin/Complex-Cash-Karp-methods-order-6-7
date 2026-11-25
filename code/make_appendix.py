"""Appendix with the coefficients of CCK6-opt(5), CCK6-s(5), CCK7-opt(6), CCK7-s(6) and the weights of the
lower levels of their cascades (minimum-norm weights from code/verify/cascade7.py).
Digits: 20 for order six, 30 for order seven (45 in the repository).  Inert imaginary parts are zero.
    python make_appendix.py    -> ../paper/tables/t_coef.tex
"""
import json
import os
import sys

import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "verify"))
from load import load_json  # noqa: E402
from rk_trees import Tableau, norm2  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, ".."))
mp.mp.dps = 60
METHODS = [("CCK6(5)", "CCK6-opt(5)", 20, "the pair with the smallest measured error constants"),
           ("CCK6(5)-s", "CCK6-s(5)", 20, "the pair with small coefficients"),
           ("CCK7(6)", "CCK7-opt(6)", 30, "the pair with the smallest error constant under $\\max|\\text{coef}|\\le5$"),
           ("CCK7-s(6)", "CCK7-s(6)", 30, "the pair with the smallest coefficients")]


def num(z, d):
    def part(x):
        x = mp.mpf(x)
        s = mp.nstr(x, d, min_fixed=-mp.inf, max_fixed=mp.inf)
        return ("+" if x >= 0 else "") + s
    re_, im_ = mp.re(z), mp.im(z)
    tiny = mp.mpf(10) ** -40          # round-off of the refinement (real c_s, real rows)
    re_ = re_ if abs(re_) > tiny else mp.mpf(0)
    im_ = im_ if abs(im_) > tiny else mp.mpf(0)
    out = part(re_) if re_ != 0 or im_ == 0 else ""
    if im_ != 0:
        s = part(im_)
        out += (" " + s[0] + " " + s[1:] if out else s) + "\\,\\mathrm{i}"
    return out


def fmt(x, n=6):
    x = mp.mpf(x)
    e = int(mp.floor(mp.log10(abs(x))))
    if -2 <= e <= 1:
        return mp.nstr(x, n)
    return mp.nstr(x / mp.mpf(10) ** e, n) + "\\cdot10^{" + str(e) + "}"


def rounded(z, d):
    return mp.mpc(mp.mpf(mp.nstr(mp.re(z), d)), mp.mpf(mp.nstr(mp.im(z), d)))


def main():
    casc = json.load(open(os.path.join(ROOT, "data", "verify", "cascade7.json")))
    L = []
    for key, name, d, what in METHODS:
        T = load_json(key)
        s = T.s
        (m0, p, b), (m1, q, bh) = T.levels[0], T.levels[1]
        b = list(b) + [mp.mpc(0)] * (s - len(b))
        bh = list(bh) + [mp.mpc(0)] * (s - len(bh))
        E = norm2(T.err_coeffs(b, p + 1))
        Eh = norm2(T.err_coeffs(bh, q + 1))
        mc = max(abs(T.A[i][j]) for i in range(s) for j in range(i))
        mc = max(mc, max(abs(z) for z in b + bh))
        # residual of the printed (rounded) coefficients
        Ar = [[rounded(T.A[i][j], d) for j in range(s)] for i in range(s)]
        P = Tableau(Ar, [(s, p, [rounded(z, d) for z in b]), (m1, q, [rounded(z, d) for z in bh[:m1]])])
        res = max(max(abs(r) for r in P.residuals(bb, pp)) for (_, pp, bb) in P.levels)
        L.append(f"\\subsection*{{{name}: {what}}}")
        L.append(f"$E_{{{p + 1}}}={fmt(E)}$, $E_{{{q + 1}}}={fmt(Eh)}$, "
                 f"$\\max|\\text{{coef}}|={fmt(mc)}$, largest residual of the order conditions of the printed "
                 f"values ${fmt(res, 2)}$.")
        L.append("{\\small\\allowdisplaybreaks")
        L.append("\\begin{align*}")
        rows = []
        for i in range(1, s):
            for j in range(i):
                if abs(T.A[i][j]) > mp.mpf(10) ** -40:
                    rows.append(f"a_{{{i + 1},{j + 1}}} &= {num(T.A[i][j], d)}")
        rows[-1] += "\\\\[1mm]"
        for lev, (mm, pp, bb) in ((p, (m0, p, b)), (q, (m1, q, bh))):
            r = [f"b^{{({pp})}}_{{{i + 1}}} &= {num(z, d)}" for i, z in enumerate(bb[:mm]) if abs(z) > mp.mpf(10) ** -40]
            r[-1] += "\\\\[1mm]"
            rows += r
        c = [mp.fsum(T.A[i][j] for j in range(i)) for i in range(s)]
        rows += [f"c_{{{i + 1}}} &= {num(c[i], d)}" for i in range(1, s)]
        L.append("\\\\\n".join(rows))
        L.append("\\end{align*}")
        L.append("}")
        # lower levels of the cascade
        cc = casc[key]
        lev_keys = [k for k in cc if k.startswith("(")][1:]       # the first one is the embedded level itself
        L.append(f"Lower levels of the cascade (minimum-norm weights, {min(d, 16)} digits):")
        L.append("{\\small\\allowdisplaybreaks")
        L.append("\\begin{align*}")
        rows = []
        for lk in lev_keys:
            m, qq = (int(x) for x in lk[1:-1].split(","))
            bb = [mp.mpc(mp.mpf(z[0]), mp.mpf(z[1])) for z in cc[lk]["b"]]
            for i, z in enumerate(bb):
                if abs(z) > mp.mpf(10) ** -40:
                    rows.append(f"b^{{({m},{qq})}}_{{{i + 1}}} &= {num(z, min(d, 16))}")
            rows[-1] += "\\\\[1mm]"
        rows[-1] = rows[-1].replace("\\\\[1mm]", "")
        L.append("\\\\\n".join(rows))
        L.append("\\end{align*}")
        L.append("}")
        L.append("")
    out = os.path.join(ROOT, "paper", "tables", "t_coef.tex")
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("written", out)


if __name__ == "__main__":
    main()
