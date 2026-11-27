"""Tables and quoted numbers of the paper (four complex Cash-Karp tableaux: CCK6-opt(5), CCK6-s(5),
CCK7-opt(6), CCK7-s(6)).

Inputs (all produced in this folder, except the stored fixed-step runs of the old papers, read-only):
  data/tableaux_cck.json, data/verify/*.json (invariants, stability, ranks, cascades, adaptive runs, measured
  constants of CCK7-s(6)), data/est_ratio.json, data/kappa_cross*.json, data/large.json, data/bench_*.csv,
  the stored fixed-step runs of the reference methods (inputs/measured_56.json, inputs/measured_78.json).
Outputs: tables t_*.tex (paths.TABLES: paper_v2/tex/tables, paper/tables in the repository) and data/numbers.json.
    python tables.py
"""
import csv
import json
import math
import os
import statistics as st
import sys

import mpmath as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "verify"))
from load import load_json, paths  # noqa: E402
from rk_trees import Tableau, norm2  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
TAB = paths.TABLES
mp.mp.dps = 40

# internal key -> printed name
NAME = {"CCK6(5)": "CCK6-opt(5)", "CCK6(5)-s": "CCK6-s(5)", "CCK7(6)": "CCK7-opt(6)", "CCK7-s(6)": "CCK7-s(6)",
        "CRK6(4)": "CRK6-opt(4)", "CRK7(5)": "CRK7-opt(5)", "CRK6-opt": "CRK6-opt(4)", "CRK7-opt": "CRK7-opt(5)",
        "RK6-opt": "RK6-opt(4)", "Vern7": "Vern7(6)"}
P6 = ["CCK6(5)", "CCK6(5)-s", "CRK6(4)", "RK6-opt(4)", "DP6(5)", "Verner6(5)", "Vern6(5)"]
P7 = ["CCK7(6)", "CCK7-s(6)", "CRK7(5)", "Verner7(6)", "Vern7"]
T6 = ["CCK6(5)", "CCK6(5)-s", "CRK6-opt", "RK6-opt", "DP6(5)", "Verner6(5)", "Vern6(5)"]
T7 = ["CCK7(6)", "CCK7-s(6)", "CRK7-opt", "Verner7(6)", "Vern7"]
EVALS = {"CCK6(5)": 6, "CCK6(5)-s": 6, "CRK6-opt": 6, "RK6-opt": 7, "DP6(5)": 8, "Verner6(5)": 8, "Vern6(5)": 8,
         "CCK7(6)": 8, "CCK7-s(6)": 8, "CRK7-opt": 7, "Verner7(6)": 10, "Vern7": 9}
PAIR_OF = {"CRK6-opt": "CRK6(4)", "RK6-opt": "RK6-opt(4)", "CRK7-opt": "CRK7(5)"}
COMPLEX = {"CCK6(5)", "CCK6(5)-s", "CCK7(6)", "CCK7-s(6)", "CRK6-opt", "CRK7-opt", "CRK6(4)", "CRK7(5)"}
PROBS = ["exponential", "nonautonomous", "VanderPol", "Rossler", "Bouali", "Lorenz5", "Kepler", "RigidBody",
         "Brusselator", "Arenstorf"]
PLAB = {"Dahlquist": "Dahlquist", "pendulum": "linear pendulum", "quadratic": "$y'=-y^{2}$",
        "exponential": "$y'=-e^{y}$", "nonautonomous": "$y'=4y\\sin^{3}t\\cos t$", "VanderPol": "Van der Pol",
        "Rossler": "R\\\"ossler", "Bouali": "Bouali", "Lorenz05": "Lorenz, $T=0.5$", "Lorenz5": "Lorenz, $T=5$",
        "Kepler": "Kepler, $e=0.5$", "RigidBody": "rigid body", "Brusselator": "Brusselator",
        "Arenstorf": "Arenstorf orbit"}
NUM = {}


def nm(k):
    return NAME.get(k, k)


def sci(x, d=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "---"
    x = float(x)
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    s = f"{m:.{d - 1}f}"
    if s.startswith("10"):
        e += 1
        s = f"{m / 10:.{d - 1}f}"
    if -2 <= e <= 2:
        return f"${x:.{max(0, d - 1 - e)}f}$"
    return f"${s}{{\\cdot}}10^{{{e}}}$"


def fx(x, n=3):
    return "---" if x is None or not math.isfinite(x) else f"${x:.{n}f}$"


def best(cells, vals, low=True):
    ok = [v for v in vals if v is not None and math.isfinite(v)]
    if not ok:
        return cells
    b = min(ok) if low else max(ok)
    return [f"\\best{{{c}}}" if v is not None and math.isfinite(v) and abs(v - b) <= 1e-12 * abs(b) else c
            for c, v in zip(cells, vals)]


def write(name, lines):
    os.makedirs(TAB, exist_ok=True)
    open(os.path.join(TAB, f"t_{name}.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")


def gm(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else None


# ------------------------------------------------------------------ tableaux of all methods
def real_rk(key, emb=False):
    d = json.load(open(paths.inp("rk_tableaux.json"), encoding="utf-8"))[key]
    s = d["stages"]
    A = [[mp.mpc(0)] * s for _ in range(s)]
    for i, row in enumerate(d["A"]):
        for j, x in enumerate(row):
            A[i][j] = mp.mpc(mp.mpf(x))
    lev = [(s, d["order"], [mp.mpc(mp.mpf(x)) for x in d["b"]]),
           (s, d["embedded_order"], [mp.mpc(mp.mpf(x)) for x in d["bhat"]])]
    return Tableau(A, lev)


def with_embedded(base, pair):
    """tableau of a CRK pair or of RK6-opt(4) with the embedded weights of the old stores"""
    if pair == "RK6-opt(4)":
        d = json.load(open(paths.inp("rk6opt4.json"), encoding="utf-8"))["RK6-opt(4)"]
        A7 = [[mp.mpf(x) for x in r] for r in d["A"]]
        b7 = [mp.mpf(x) for x in d["b"]]
        A = [[mp.mpc(0)] * 8 for _ in range(8)]
        for i in range(7):
            for j in range(7):
                A[i][j] = mp.mpc(A7[i][j])
        for j in range(7):
            A[7][j] = mp.mpc(b7[j])
        return Tableau(A, [(8, 6, [mp.mpc(x) for x in b7] + [mp.mpc(0)]), (8, 4, [mp.mpc(mp.mpf(x)) for x in d["bh"]])])
    T = load_json(base)
    emb = json.load(open(paths.inp("embedded_56.json") if pair == "CRK6(4)" else paths.inp("embedded_78.json"), encoding="utf-8"))[pair]
    bh = emb["bh"]
    if isinstance(bh, str):
        import ast
        bh = ast.literal_eval(bh)
    bhat = [mp.mpc(mp.mpf(z[0]), mp.mpf(z[1])) for z in bh] + [mp.mpc(0)] * (T.s - len(bh))
    return Tableau(T.A, [T.levels[0], (T.s, int(emb["q"]), bhat)])


def pair_tableau(k):
    if k in ("CRK6(4)", "CRK7(5)", "RK6-opt(4)"):
        return with_embedded({"CRK6(4)": "CRK6-opt", "CRK7(5)": "CRK7-opt", "RK6-opt(4)": "RK6-opt"}[k], k)
    if k == "Verner7(6)":
        return real_rk("Verner7_1978")
    if k == "Vern7":
        return real_rk("VernerEfficient7")
    return load_json(k)


def pad(b, s):
    return list(b) + [mp.mpc(0)] * (s - len(b))


# ------------------------------------------------------------------ 1. invariants
def t_invariants():
    basic = json.load(open(os.path.join(DATA, "verify", "basic.json")))
    sv = json.load(open(os.path.join(DATA, "verify", "sv_gaps.json")))
    rows = []
    for group in (T6, T7):
        for k in group:
            pk = PAIR_OF.get(k, k)
            T = pair_tableau(pk)
            m0, p, b = T.levels[0]
            E = norm2(T.err_coeffs(pad(b, T.s), p + 1))
            Ee = None
            if len(T.levels) > 1:
                _, q, bh = T.levels[1]
                Ee = norm2(T.err_coeffs(pad(bh, T.s), q + 1))
            coefs = [T.A[i][j] for i in range(T.s) for j in range(i)] + [z for (_, _, bb) in T.levels for z in bb]
            mc = max(abs(z) for z in coefs)
            se = EVALS[k]
            eff = se * float(E) ** (1 / p)
            r = dict(k=k, s=T.s, se=se, orders=",".join(str(l[1]) for l in T.levels), E=float(E),
                     Ee=float(Ee) if Ee is not None else None, eff=eff, mc=float(mc))
            if k in basic:
                r["gA"] = basic[k]["gamma_A"]
                r["imc"] = basic[k]["max_im_c"]
                r["unproj"] = basic[k]["unprojected_resid"]
            if k in sv:
                r["dim"] = sv[k]["jacobian"]["dim"]
            rows.append(r)
            NUM.setdefault("invariants", {})[k] = r
    L = ["\\begin{tabular}{lcccccccc}", "\\toprule",
         "tableau & $s$ & $s_{\\mathrm{eff}}$ & orders & $E_{p+1}$ & $E_{q+1}$ & $s_{\\mathrm{eff}}E_{p+1}^{1/p}$ "
         "& $\\max|\\text{coef}|$ & $\\max|\\Imag c_i|$\\\\", "\\midrule"]
    for gi, group in enumerate((T6, T7)):
        rs = [r for r in rows if r["k"] in group]
        effc = best([fx(r["eff"]) for r in rs], [r["eff"] for r in rs])
        mcc = best([fx(r["mc"]) for r in rs], [r["mc"] for r in rs])
        for r, ec, mcs in zip(rs, effc, mcc):
            L.append(f"{nm(PAIR_OF.get(r['k'], r['k']))} & {r['s']} & {r['se']} & {r['orders']} & {sci(r['E'])} & "
                     f"{sci(r['Ee'])} & {ec} & {mcs} & {fx(r['imc'], 3) if 'imc' in r else '---'}\\\\")
        if gi == 0:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("invariants", L)


# ------------------------------------------------------------------ 2. pairs: DP measures + estimate ratio
def t_pairs():
    er = json.load(open(os.path.join(DATA, "est_ratio.json")))["gmean"]
    L = ["\\begin{tabular}{lcccccccc}", "\\toprule",
         "pair & $q$ & $\\hat{\\mathcal A}$ & $\\mathcal B$ & $\\mathcal C$ & $\\mathcal E$ & $\\max|\\hat b|$ "
         "& \\multicolumn{2}{c}{estimate\\,/\\,error}\\\\",
         "& & & & & & & $10^{-4}$ & $10^{-10}$\\\\", "\\midrule"]
    for gi, group in enumerate((P6, P7)):
        for k in group:
            T = pair_tableau(k)
            m0, p, b = T.levels[0]
            _, q, bh = T.levels[1]
            b, bh = pad(b, T.s), pad(bh, T.s)
            Ah = norm2(T.err_coeffs(bh, q + 1))
            eh2, e2 = T.err_coeffs(bh, q + 2), T.err_coeffs(b, q + 2)
            B = norm2(eh2) / Ah
            C = norm2([x - y for x, y in zip(eh2, e2)]) / Ah
            E = norm2(e2) / Ah
            mb = max(abs(z) for z in bh)
            r = er.get(k, {})
            NUM.setdefault("pairs", {})[k] = dict(q=q, Ahat=float(Ah), B=float(B), C=float(C), E=float(E),
                                                  ratio=r)
            L.append(f"{nm(k)} & {q} & {sci(Ah)} & {fx(float(B), 2)} & {fx(float(C), 2)} & {sci(E, 2) if E > 1e-20 else '$0$'} & "
                     f"{fx(float(mb), 3)} & {sci(r.get('0.0001'), 2)} & {sci(r.get('1e-10'), 2)}\\\\")
        if gi == 0:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("pairs", L)


# ------------------------------------------------------------------ 3. cascades
def t_cascade():
    c = json.load(open(os.path.join(DATA, "verify", "cascade7.json")))
    L = ["\\begin{tabular}{lcc@{\\qquad}lcc}", "\\toprule",
         "level & CCK6-opt(5) & CCK6-s(5) & level & CCK7-opt(6) & CCK7-s(6)\\\\", "\\midrule"]
    l6 = ["(5,5)", "(4,4)", "(3,3)", "(2,2)", "(1,1)"]
    l7 = ["(7,6)", "(6,5)", "(5,4)", "(4,3)", "(3,2)", "(2,2)", "(1,1)"]
    for i in range(7):
        a = [l6[i], sci(float(c["CCK6(5)"][f"({l6[i][1:-1]})"]["E_q+1"])),
             sci(float(c["CCK6(5)-s"][f"({l6[i][1:-1]})"]["E_q+1"]))] if i < 5 else ["", "", ""]
        b = [l7[i], sci(float(c["CCK7(6)"][f"({l7[i][1:-1]})"]["E_q+1"])),
             sci(float(c["CCK7-s(6)"][f"({l7[i][1:-1]})"]["E_q+1"]))]
        L.append(" & ".join(a + b) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    NUM["cascade"] = {k: {lv: v["E_q+1"] for lv, v in d.items() if lv.startswith("(")} for k, d in c.items()}
    write("cascade", L)


# ------------------------------------------------------------------ 4. stability
def stab_poly(T):
    m0, p, b = T.levels[0]
    v = [mp.mpc(1)] * T.s
    co = [1.0]
    for _ in range(T.s):
        co.append(float(mp.re(mp.fsum(b[i] * v[i] for i in range(m0)))))
        v = [mp.fsum(T.A[i][j] * v[j] for j in range(i)) for i in range(T.s)]
    while abs(co[-1]) < 1e-30:
        co.pop()
    return co, p


def stab_measures(co, s):
    P = np.polynomial.Polynomial(co)
    x = -np.arange(0, 12, 1e-4)
    bad = np.nonzero(np.abs(P(x)) > 1 + 1e-12)[0]
    xr = float(mp.findroot(lambda t: abs(sum(c * t ** k for k, c in enumerate(co))) - 1, x[bad[0] - 1]))
    # |P(iy)|^2 - 1 as a polynomial in y: exact sign of the leading term decides y_max = 0
    Q = (P(np.polynomial.Polynomial([0, 1j])))
    Qr = np.polynomial.Polynomial(Q.coef.real)
    Qi = np.polynomial.Polynomial(Q.coef.imag)
    G = Qr * Qr + Qi * Qi - 1
    g = [c if abs(c) > 1e-13 else 0.0 for c in G.coef]   # true coefficients are 0 or > 1e-10
    first = next(c for c in g if c != 0)
    if first > 0:
        ymax = 0.0
    else:
        roots = [r.real for r in np.polynomial.Polynomial(g).roots() if abs(r.imag) < 1e-9 and r.real > 1e-6]
        ymax = min(roots) if roots else float("inf")
    h = 0.004
    X, Y = np.meshgrid(np.arange(-8, 0, h) + h / 2, np.arange(-7, 7, h) + h / 2)
    Z = X + 1j * Y
    Pz = P(Z)
    st_ = np.abs(Pz) <= 1
    pref = st_ & (np.abs(np.exp(Z) - Pz) <= np.abs(np.exp(Z)))
    return dict(real=xr, len=-xr / s, ymax=ymax, area=st_.sum() * h * h / s ** 2, pref=pref.sum() * h * h / s ** 2)


def t_stability():
    L = ["\\begin{tabular}{lcccccc}", "\\toprule",
         "method & $s$ & real interval & length$/s$ & $y_{\\max}$ & area$/s^{2}$ & preferred area$/s^{2}$\\\\",
         "\\midrule"]
    for gi, group in enumerate((T6, T7)):
        rows = []
        for k in group:
            if k in ("CCK6(5)-s", "CRK6-opt"):
                continue                      # same polynomial T_6 as CCK6-opt(5) and CRK6-opt
            T = pair_tableau(k)
            co, p = stab_poly(T)
            r = stab_measures(co, EVALS[k])
            r["eta"] = co[p + 1] * math.factorial(p + 1) if len(co) > p + 1 else 0.0
            r["k"] = k
            rows.append(r)
            NUM.setdefault("stability", {})[k] = r
        lab = {"CCK6(5)": "$T_6$: CCK6, CRK6-opt(4)"}
        cols = {c: best([fx(r[c], 3) if r[c] > 0 else "$0$" for r in rows], [r[c] for r in rows], low=False)
                for c in ("len", "ymax", "area", "pref")}
        for i, r in enumerate(rows):
            L.append(f"{lab.get(r['k'], nm(r['k']))} & {EVALS[r['k']]} & $[{r['real']:.4f},\\,0]$ & {cols['len'][i]} & "
                     f"{cols['ymax'][i]} & {cols['area'][i]} & {cols['pref'][i]}\\\\")
        if gi == 0:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("stability", L)


# ------------------------------------------------------------------ 5. variable step
def adaptive():
    return json.load(open(os.path.join(DATA, "verify", "adaptive_check.json")))


def t_adaptive(eps, name):
    ad = adaptive()
    for order, group in ((6, P6), (7, P7)):
        cost = ad[f"order{order}"]["cost"]
        L = ["\\begin{tabular}{l" + "c" * len(group) + "}", "\\toprule",
             "problem & " + " & ".join(f"\\rot{{{nm(k)}}}" for k in group) + "\\\\", "\\midrule"]
        for prob in PROBS:
            v = [cost[prob][str(eps)][k] for k in group]
            cells = best([f"{x:.0f}" if math.isfinite(x) else "---" for x in v], v)
            L.append(f"{PLAB[prob]} & " + " & ".join(cells) + "\\\\")
            NUM.setdefault(f"adaptive_{eps:g}", {}).setdefault(order, {})[prob] = dict(zip(group, v))
        L += ["\\bottomrule", "\\end{tabular}"]
        write(f"{name}_{order}", L)


def t_kappa():
    L = ["\\begin{tabular}{lcccc@{\\qquad}cccc}", "\\toprule",
         "& \\multicolumn{4}{c}{order six} & \\multicolumn{4}{c}{order seven}\\\\",
         "accuracy & real, I & real, PI & CRK6-opt(4) & wins & real, I & real, PI & CRK7-opt(5) & wins\\\\",
         "\\midrule"]
    kI = json.load(open(os.path.join(DATA, "kappa_cross.json")))
    kP = json.load(open(os.path.join(DATA, "kappa_cross_pi.json")))
    for eps in ["0.0001", "1e-05", "1e-06", "1e-07", "1e-08", "1e-09", "1e-10", "1e-11", "1e-12"]:
        cells = []
        for o in ("6", "7"):
            a, b = kI[o][eps], kP[o][eps]
            cells += [fx(a["real"], 2), fx(b["real"], 2), fx(a["crk"], 2), f"{a['real_wins']}/{a['n']}"]
        e = int(round(math.log10(float(eps))))
        L.append(f"$10^{{{e}}}$ & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    NUM["kappa"] = {"I": kI, "PI": kP}
    write("kappa", L)


def t_prop():
    """tolerance proportionality (slope of log err vs log tol for tol <= 1e-5) and rejected/accepted steps"""
    ad = adaptive()
    L = ["\\begin{tabular}{lccc}", "\\toprule", "pair & slope: median (range) & rejected/accepted: median & max\\\\",
         "\\midrule"]
    for gi, (order, group) in enumerate(((6, P6), (7, P7))):
        runs = ad[f"order{order}"]["runs"]
        for k in group:
            sl, rj = [], []
            for prob in PROBS:
                rs = [r for r in runs[k][prob] if r["err"] and r["tol"] <= 1.01e-5 and r["tol"] >= 0.99e-13]
                x = np.log10([r["tol"] for r in rs])
                y = np.log10([r["err"] for r in rs])
                sl.append(float(np.polyfit(x, y, 1)[0]))
                rj += [r["nrej"] / r["nacc"] for r in runs[k][prob] if r["err"]]
            NUM.setdefault("prop", {})[k] = dict(slope_med=st.median(sl), slope_min=min(sl), slope_max=max(sl),
                                                 rej_med=st.median(rj), rej_max=max(rj))
            L.append(f"{nm(k)} & ${st.median(sl):.2f}$ (${min(sl):.2f}$--${max(sl):.2f}$) & "
                     f"${st.median(rj):.3f}$ & ${max(rj):.2f}$\\\\")
        if gi == 0:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("prop", L)


# ------------------------------------------------------------------ 6. larger systems
def t_large():
    d = json.load(open(os.path.join(DATA, "large.json")))["cost"]
    cols = [("BRUSS2D", "1e-06"), ("BRUSS2D", "1e-08"), ("BRUSS2D", "1e-10"), ("Pleiades", "1e-06"),
            ("Pleiades", "1e-08"), ("OuterSolar", "1e-06"), ("Lorenz96", "1e-06"), ("Lorenz96", "1e-08"),
            ("Lorenz96", "1e-10")]
    L = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
         "& \\multicolumn{3}{c}{BRUSS-2D} & \\multicolumn{2}{c}{Pleiades} & outer solar & "
         "\\multicolumn{3}{c}{Lorenz-96}\\\\",
         "pair & " + " & ".join(f"$10^{{{int(e[-2:]) * -1}}}$" for _, e in cols) + "\\\\", "\\midrule"]
    for gi, group in enumerate((P6, P7)):
        vals = {k: [d[p][k][e] for p, e in cols] for k in group}
        colbest = [min(vals[k][j] for k in group) for j in range(len(cols))]
        for k in group:
            cells = [("\\best{%.0f}" % v if v == colbest[j] else "%.0f" % v) if math.isfinite(v) else "---"
                     for j, v in enumerate(vals[k])]
            L.append(f"{nm(k)} & " + " & ".join(cells) + "\\\\")
        if gi == 0:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    NUM["large"] = d
    write("large", L)


# ------------------------------------------------------------------ 7. CPU
def bench():
    rows, fr, fc = {}, {}, {}
    for k in (1, 2, 3):
        for fn in (f"bench_run{k}.csv", f"bench_l96_run{k}.csv"):
            for r in csv.DictReader(open(os.path.join(DATA, fn))):
                rows.setdefault((r["problem"], r["method"]), []).append(float(r["ns_per_step"]))
                fr.setdefault(r["problem"], []).append(float(r["ns_per_f_real"]))
                fc.setdefault(r["problem"], []).append(float(r["ns_per_f_complex"]))
    med = {k: st.median(v) for k, v in rows.items()}
    return med, {p: st.median(v) for p, v in fr.items()}, {p: st.median(v) for p, v in fc.items()}


def t_cpu():
    med, fr, fc = bench()
    probs = ["exponential", "nonautonomous", "VanderPol", "Rossler", "Lorenz", "Bouali", "Kepler", "RigidBody",
             "Brusselator", "Arenstorf", "Lorenz96"]
    lab = dict(PLAB, Lorenz="Lorenz", Lorenz96="Lorenz-96")
    for order, group, cck, ref in ((6, T6, "CCK6(5)", "RK6-opt"), (7, T7, "CCK7(6)", "Vern7")):
        L = ["\\begin{tabular}{l" + "c" * len(group) + "c}", "\\toprule",
             "problem & " + " & ".join(f"\\rot{{{nm(k)}}}" for k in group) + " & $\\kappa_{\\mathrm{CPU}}$\\\\",
             "\\midrule"]
        for p in probs:
            v = [med[(p, k)] for k in group]
            kap = (med[(p, cck)] / EVALS[cck]) / (med[(p, ref)] / EVALS[ref])
            cells = best([f"{x:.0f}" for x in v], v)
            L.append(f"{lab[p]} & " + " & ".join(cells) + f" & ${kap:.2f}$\\\\")
            NUM.setdefault("cpu", {}).setdefault(order, {})[p] = dict(ns=dict(zip(group, v)), kappa=kap,
                                                                      f_ratio=fc[p] / fr[p])
        L += ["\\bottomrule", "\\end{tabular}"]
        write(f"cpu_{order}", L)


# ------------------------------------------------------------------ 8. measured constants
def classify(rows, p):
    ok = [r for r in sorted(rows, key=lambda r: r["N"]) if r["err"] is not None and r["err"] > 0]
    Ch = [r["Ch"] for r in ok]
    R = [2 * Ch[k + 1] - Ch[k] for k in range(len(Ch) - 1)]
    order = math.log2(ok[-2]["err"] / ok[-1]["err"])
    C = R[-1]
    conv = abs(R[-1] - R[-2]) / abs(R[-1]) if R[-1] != 0 else math.inf
    if C <= 0 or order > p + 0.5 or order < p - 0.5:
        cls = "deg"
    elif conv <= 0.01:
        cls = "ok"
    elif conv <= 0.15:
        cls = "approx"
    else:
        cls = "deg"
    return dict(C=C, cls=cls, order=order)


MPROBS = ["Dahlquist", "pendulum", "quadratic", "exponential", "nonautonomous", "VanderPol", "Rossler", "Bouali",
          "Lorenz05", "Lorenz5", "Kepler", "RigidBody", "Brusselator"]


def measured():
    m6 = json.load(open(paths.inp("measured_56.json")))
    m7 = json.load(open(paths.inp("measured_78.json")))
    new = json.load(open(os.path.join(DATA, "verify", "measure_cck7.json")))
    out = {}
    for k in T6:
        out[k] = {p: classify(m6[k][p]["rows"], 6) for p in MPROBS if p in m6[k]}
    for k in T7:
        if k == "CCK7-s(6)":
            out[k] = {}
            for p in MPROBS:
                rows = [dict(N=r[0], err=r[1], Ch=r[2]) for r in new[f"{k}|{p}"]["rows"]]
                out[k][p] = classify(rows, 7)
        else:
            out[k] = {p: classify(m7[k][p]["rows"], 7) for p in MPROBS if p in m7[k]}
    return out


def t_measured():
    M = measured()
    NUM["measured"] = M
    for order, group in ((6, T6), (7, T7)):
        L = ["\\begin{tabular}{ll" + "c" * len(group) + "}", "\\toprule",
             "problem & unit & " + " & ".join(f"\\rot{{{nm(k)}}}" for k in group) + "\\\\", "\\midrule"]
        for p in MPROBS:
            vals = [M[k][p]["C"] if M[k].get(p) and M[k][p]["cls"] != "deg" else None for k in group]
            ok = [v for v in vals if v]
            e = int(math.floor(math.log10(min(ok)))) + 1 if ok else 0
            cells = []
            for k, v in zip(group, vals):
                if v is None:
                    c = M[k].get(p)
                    hi = c is not None and c["order"] > order + 0.5 and abs(c["order"] - order - 1) < 0.5
                    cells.append(f"ord.~{order + 1}" if hi else "deg.")
                    continue
                w = v / 10 ** e
                s = f"{w:.0f}" if w >= 1000 else f"{w:.3g}"
                cells.append(("${\\sim}" + s + "$") if M[k][p]["cls"] == "approx" else f"${s}$")
            cells = best(cells, [v if v else math.inf for v in vals])
            L.append(f"{PLAB[p]} & $10^{{{e}}}$ & " + " & ".join(cells) + "\\\\")
            if p == "pendulum":
                L.append("\\midrule")
        L += ["\\bottomrule", "\\end{tabular}"]
        write(f"measured_{order}", L)


# ------------------------------------------------------------------ 9. singular-value gaps
def t_svgaps():
    sv = json.load(open(os.path.join(DATA, "verify", "sv_gaps.json")))
    L = ["\\begin{tabular}{lcccccc}", "\\toprule",
         "tableau & unknowns & conditions & rank & $\\sigma_r/\\sigma_1$ & $\\sigma_{r+1}/\\sigma_1$ & dimension\\\\",
         "\\midrule"]
    for k in ["CCK6(5)", "CCK6(5)-s", "CCK7(6)", "CCK7-s(6)"]:
        j = sv[k]["jacobian"]
        L.append(f"{nm(k)} & {sv[k]['unknowns']} & {sv[k]['conditions']} & {j['rank']} & {sci(float(j['sigma_r']), 2)} & "
                 f"{sci(float(j['sigma_r+1']), 2)} & {j['dim']}\\\\")
    L += ["\\midrule", "\\multicolumn{7}{l}{real span of $\\Phi_u$, $\\rho(u)\\le p-1$, and $M_5(A)$}\\\\", "\\midrule"]
    for k in ["CCK6(5)", "CCK6(5)-s", "CCK7(6)", "CCK7-s(6)"]:
        j = sv[k]["span_phi_rho<=p-1"]
        L.append(f"{nm(k)}, span & & & {j['rank']} & {sci(float(j['sigma_r']), 2)} & {sci(float(j['sigma_r+1']), 2)} & \\\\")
        if "M5" in sv[k]:
            j = sv[k]["M5"]
            L.append(f"{nm(k)}, $M_5(A)$ & 11 & 17 & {j['rank']} & {sci(float(j['sigma_r']), 2)} & "
                     f"{sci(float(j['sigma_r+1']), 2)} & \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    NUM["svgaps"] = sv
    write("svgaps", L)


def t_latency():
    """latency model of the companion paper: kappa_lat and the cost of the best CCK pair relative to the best
    real pair at 1e-8 for kappa = 1 and kappa = kappa_lat (nu = 1/4 and 1)"""
    d = json.load(open(os.path.join(DATA, "latency.json")))
    lab = dict(PLAB, Lorenz5="Lorenz, $T=5$", BRUSS2D="BRUSS-2D")
    L = ["\\begin{tabular}{lcccccc@{\\qquad}ccccc}", "\\toprule",
         "& & \\multicolumn{5}{c}{order six, $s=6$, $m=1$} & \\multicolumn{5}{c}{order seven, $s=8$, $m=3$}\\\\",
         "\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}",
         "& $D_R\\,/\\,D_C$ & \\multicolumn{2}{c}{$\\kappa_{\\mathrm{lat}}$} & \\multicolumn{3}{c}{cost ratio} & "
         "\\multicolumn{2}{c}{$\\kappa_{\\mathrm{lat}}$} & \\multicolumn{3}{c}{cost ratio}\\\\",
         "problem & $(n_m,n_a)$ & $\\nu=\\tfrac14$ & $\\nu=1$ & $\\kappa=1$ & $\\nu=\\tfrac14$ & $\\nu=1$ & "
         "$\\nu=\\tfrac14$ & $\\nu=1$ & $\\kappa=1$ & $\\nu=\\tfrac14$ & $\\nu=1$\\\\", "\\midrule"]

    def cell(x):
        return f"\\best{{${x:.2f}$}}" if x < 1 else f"${x:.2f}$"

    for prob in d["6"]:
        p = d["6"][prob]
        row = [lab.get(prob, prob), "$({},{})\\,/\\,({},{})$".format(*p["DR"], *p["DC"])]
        for o in ("6", "7"):
            r = d[o][prob]
            row += [f"${r['kappa_lat_nu0.25']:.2f}$", f"${r['kappa_lat_nu1']:.2f}$", cell(r["ratio_kappa1"]),
                    cell(r["ratio_nu0.25"]), cell(r["ratio_nu1"])]
        L.append(" & ".join(row) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    NUM["latency"] = d
    write("latency", L)


def t_branch():
    """largest |Im Q|/|Re Q| of the stage positions over the accepted steps, all tolerances and tol <= 1e-6"""
    d = json.load(open(os.path.join(DATA, "branch.json")))
    probs = ["Kepler", "Arenstorf", "Pleiades", "OuterSolar"]
    plab = {"Kepler": "Kepler", "Arenstorf": "Arenstorf", "Pleiades": "Pleiades", "OuterSolar": "outer solar"}
    L = ["\\begin{tabular}{l" + "cc" * len(probs) + "}", "\\toprule",
         "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{plab[p]}}}" for p in probs) + "\\\\",
         "pair & " + " & ".join("all & $\\le10^{-6}$" for _ in probs) + "\\\\", "\\midrule"]
    out = {}
    for k in ["CCK6(5)", "CCK6(5)-s", "CRK6(4)", "CCK7(6)", "CCK7-s(6)", "CRK7(5)"]:
        cells = []
        for p in probs:
            rows = d[k][p]
            a = max(r["eta"] for r in rows)
            b = max([r["eta"] for r in rows if r["tol"] <= 1.01e-6] or [float("nan")])
            out.setdefault(k, {})[p] = dict(all=a, tol6=b)
            cells += [f"${a:.2f}$", f"${b:.3f}$"]
        L.append(f"{nm(k)} & " + " & ".join(cells) + "\\\\")
        if k == "CRK6(4)":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    NUM["branch"] = out
    write("branch", L)


def main():
    t_invariants()
    t_pairs()
    t_cascade()
    t_stability()
    t_adaptive(1e-08, "adaptive8")
    t_adaptive(1e-06, "adaptive6")
    t_adaptive(1e-10, "adaptive10")
    t_kappa()
    t_prop()
    t_large()
    t_cpu()
    t_measured()
    t_svgaps()
    t_latency()
    if os.path.exists(os.path.join(DATA, "branch.json")):
        t_branch()
    NUM["krawczyk"] = json.load(open(os.path.join(DATA, "verify", "krawczyk_cck6.json")))
    NUM["basic"] = json.load(open(os.path.join(DATA, "verify", "basic.json")))
    json.dump(NUM, open(os.path.join(DATA, "numbers.json"), "w"), indent=1, default=str)
    print("tables:", sorted(f for f in os.listdir(TAB) if f.startswith("t_")))


if __name__ == "__main__":
    main()
