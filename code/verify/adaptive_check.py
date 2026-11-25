"""Independent re-run of the variable-step experiments (Tables adaptive8_6 / adaptive8_7).

Own integrator written from the description in the paper (standard controller of HNW I, II.4,
Atol = Rtol = tol, rms norm, facmax = 5 and 1 after a rejection, local extrapolation, starting step
of HNW, k_1 reused after a rejection, FSAL for real pairs, real projection of both solutions).
Problems and reference solutions are those of the old papers (read-only).
Costs at a given accuracy: log-log interpolation along the lower envelope of (evaluations, error).

    python adaptive_check.py            -> ../../data/verify/adaptive_check.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from load import ROOT, load_json, paths  # noqa: E402

LEGACY = os.path.join(paths.CODE, "legacy")
TOLS = [10.0 ** (-k / 2) for k in range(6, 31)]          # 1e-3 ... 1e-15
HAVE_S = os.path.exists(os.path.join(ROOT, "data", "tableaux_cck.json"))
ORDER6 = ["CCK6(5)", "CCK6(5)-s", "CRK6(4)", "RK6-opt(4)", "DP6(5)", "Verner6(5)", "Vern6(5)"]
ORDER7 = ["CCK7(6)"] + (["CCK7-s(6)"] if HAVE_S else []) + ["CRK7(5)", "Verner7(6)", "Vern7"]


def cplx(v):
    if isinstance(v, (list, tuple)):
        return complex(float(v[0]), float(v[1]))
    return complex(float(v))


def from_tableau(name):
    T = load_json(name)
    s = T.s
    A = np.array([[complex(T.A[i][j]) for j in range(s)] for i in range(s)])
    b = np.zeros(s, complex)
    b[: T.levels[0][0]] = [complex(z) for z in T.levels[0][2]]
    bh = np.zeros(s, complex)
    bh[: T.levels[1][0]] = [complex(z) for z in T.levels[1][2]]
    return A, b, bh, T.levels[0][1], T.levels[1][1]


def real_from_rk(key):
    d = json.load(open(paths.inp("rk_tableaux.json"), encoding="utf-8"))[key]
    s = d["stages"]
    A = np.zeros((s, s))
    for i, row in enumerate(d["A"]):
        A[i, : len(row)] = [float(x) for x in row]
    return A, np.array([float(x) for x in d["b"]]), np.array([float(x) for x in d["bhat"]]), d["order"], d["embedded_order"]


def pairs():
    P = {}
    for n in ["CCK6(5)", "CCK6(5)-s", "CCK7(6)"] + (["CCK7-s(6)"] if HAVE_S else []):
        A, b, bh, p, q = from_tableau(n)
        P[n] = dict(A=A, b=b, bh=bh, p=p, q=q, proj=True)
    for n in ["DP6(5)", "Verner6(5)", "Vern6(5)"]:
        T = load_json(n)
        s = T.s
        A = np.array([[float(T.A[i][j].real) for j in range(s)] for i in range(s)])
        b = np.zeros(s)
        b[: T.levels[0][0]] = [float(z.real) for z in T.levels[0][2]]
        bh = np.zeros(s)
        bh[: T.levels[1][0]] = [float(z.real) for z in T.levels[1][2]]
        P[n] = dict(A=A, b=b, bh=bh, p=T.levels[0][1], q=T.levels[1][1], proj=False)
    emb56 = json.load(open(paths.inp("embedded_56.json"), encoding="utf-8"))
    emb78 = json.load(open(paths.inp("embedded_78.json"), encoding="utf-8"))
    for n, base, emb in [("CRK6(4)", "CRK6-opt", emb56), ("CRK7(5)", "CRK7-opt", emb78)]:
        T = load_json(base)
        s = T.s
        A = np.array([[complex(T.A[i][j]) for j in range(s)] for i in range(s)])
        b = np.array([complex(z) for z in T.levels[0][2]])
        bh_raw = emb[n]["bh"]
        if isinstance(bh_raw, str):
            import ast
            bh_raw = ast.literal_eval(bh_raw)
        bh = np.zeros(s, complex)
        bh[: len(bh_raw)] = [cplx(z) for z in bh_raw]
        P[n] = dict(A=A, b=b, bh=bh, p=T.levels[0][1], q=int(emb[n]["q"]), proj=True)
    d = json.load(open(paths.inp("rk6opt4.json"), encoding="utf-8"))["RK6-opt(4)"]
    A7 = np.array([[float(x) for x in r] for r in d["A"]])
    b7 = np.array([float(x) for x in d["b"]])
    A = np.zeros((8, 8))
    A[:7, :7] = A7
    A[7, :7] = b7
    P["RK6-opt(4)"] = dict(A=A, b=np.append(b7, 0.0), bh=np.array([float(x) for x in d["bh"]]), p=6, q=4, proj=False)
    for n, key in [("Verner7(6)", "Verner7_1978"), ("Vern7", "VernerEfficient7")]:
        A, b, bh, p, q = real_from_rk(key)
        P[n] = dict(A=A, b=b, bh=bh, p=p, q=q, proj=False)
    for n, pr in P.items():
        A, b = pr["A"], pr["b"]
        pr["fsal"] = (not pr["proj"]) and abs(b[-1]) < 1e-15 and np.allclose(A[-1, :-1], b[:-1], atol=1e-14)
    return P


def integrate(pr, f, y0, T, tol, max_steps=3_000_000, pi=False, record=None):
    """pi: PI controller of Gustafsson (HNW I, IV.2), exponents 0.7/(q+1) and 0.4/(q+1);
    record: list that receives (t_n, y_n, h, y_{n+1}, yhat_{n+1}) of every accepted step"""
    A, b, bh, q, proj, fsal = pr["A"], pr["b"], pr["bh"], pr["q"], pr["proj"], pr["fsal"]
    s = len(b)
    c = A.sum(axis=1)
    y = np.asarray(y0, float).copy()
    t = 0.0
    nfev = 0

    def scale(u, v):
        return tol * (1.0 + np.maximum(np.abs(u), np.abs(v)))

    def rms(v):
        return float(np.sqrt(np.mean(v * v)))

    f0 = np.real(np.asarray(f(t, y), dtype=complex))
    nfev += 1
    sc0 = scale(y, y)
    d0, d1 = rms(y / sc0), rms(f0 / sc0)
    h0 = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1
    f1 = np.real(np.asarray(f(t + h0, y + h0 * f0), dtype=complex))
    nfev += 1
    d2 = rms((f1 - f0) / sc0) / h0
    dm = max(d1, d2)
    h1 = max(1e-6, h0 * 1e-3) if dm <= 1e-15 else (0.01 / dm) ** (1.0 / (pr["p"] + 1))
    h = min(100 * h0, h1, T)
    k1 = f0
    nacc = nrej = 0
    facmax = 5.0
    err_prev = 1.0
    dt = complex if proj else float
    while t < T * (1 - 1e-14):
        h = min(h, T - t)
        K = np.zeros((s, y.size), dt)
        K[0] = k1
        for i in range(1, s):
            K[i] = f(t + c[i] * h, y + h * (A[i, :i] @ K[:i]))
            nfev += 1
        y1 = y + h * (b @ K)
        y2 = y + h * (bh @ K)
        if proj:
            y1, y2 = y1.real, y2.real
        err = rms((y1 - y2) / scale(y, y1))
        if not np.isfinite(err):
            return None
        if err <= 1.0:
            if record is not None:
                record.append((t, y.copy(), h, y1.copy(), y2.copy()))
            t += h
            y = y1
            nacc += 1
            if fsal:
                k1 = K[-1].real
            else:
                k1 = np.real(np.asarray(f(t, y), dtype=complex))
                nfev += 1
            if err <= 0:
                fac = facmax
            elif pi:
                fac = min(facmax, max(0.2, 0.9 * err ** (-0.7 / (q + 1)) * err_prev ** (0.4 / (q + 1))))
            else:
                fac = min(facmax, max(0.2, 0.9 * err ** (-1.0 / (q + 1))))
            h *= fac
            err_prev = err if err > 0 else err_prev
            facmax = 5.0
        else:
            nrej += 1
            h *= max(0.2, 0.9 * err ** (-1.0 / (q + 1)))
            facmax = 1.0
        if nacc + nrej > max_steps or h < 1e-14 * T:
            return None
    if not fsal:
        nfev -= 1
    return y, nfev, nacc, nrej


def cost_at(cost, err, eps):
    o = np.argsort(cost)
    c, e = np.asarray(cost)[o], np.minimum.accumulate(np.asarray(err)[o])
    if eps < e[-1]:
        return float("inf")
    if eps >= e[0]:
        return float(c[0])
    k = int(np.argmax(e <= eps))
    y0, y1 = np.log(e[k - 1]), np.log(e[k])
    if y1 == y0:
        return float(c[k])
    x0, x1 = np.log(c[k - 1]), np.log(c[k])
    return float(np.exp(x0 + (np.log(eps) - y0) * (x1 - x0) / (y1 - y0)))


_G = {}


def _init(order, pi=False):
    _G["PI"] = pi
    import importlib.util
    import mpmath  # noqa: F401
    path = LEGACY
    sys.path.insert(0, path)
    spec = importlib.util.spec_from_file_location("problems_old", os.path.join(path, "problems.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    _G["P"] = m.P
    _G["ADAPTIVE"] = m.ADAPTIVE
    _G["REF"] = {k: np.array([float(v) for v in vals]) for k, vals in m.references().items()}
    _G["PAIRS"] = pairs()


def task(args):
    name, prob = args
    pr = _G["P"][prob]
    T = float(pr["T"])
    y0 = [float(v) for v in pr["y0"]]
    rows = []
    for tol in TOLS:
        out = integrate(_G["PAIRS"][name], pr["f_np"], y0, T, tol, pi=_G["PI"])
        if out is None:
            rows.append(dict(tol=tol, err=None))
            continue
        y, nf, na, nr = out
        rows.append(dict(tol=tol, err=float(np.linalg.norm(y - _G["REF"][prob])), nfev=nf, nacc=na, nrej=nr))
    return name, prob, rows


def run(order, names, nproc, pi=False):
    _init(order, pi)
    probs = list(_G["ADAPTIVE"])
    res = {}
    with Pool(nproc, initializer=_init, initargs=(order, pi)) as pool:
        for name, prob, rows in pool.imap_unordered(task, [(n, p) for n in names for p in probs]):
            res.setdefault(name, {})[prob] = rows
    return res, probs


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    pi = len(sys.argv) > 2 and sys.argv[2] == "pi"
    out = {"controller": "PI" if pi else "I"}
    t0 = time.time()
    for order, names in [(6, ORDER6), (7, ORDER7)]:
        res, probs = run(order, names, nproc, pi)
        tab = {}
        for prob in probs:
            tab[prob] = {}
            for n in names:
                ok = [r for r in res[n][prob] if r["err"]]
                for eps in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12):
                    tab[prob].setdefault(str(eps), {})[n] = cost_at([r["nfev"] for r in ok], [r["err"] for r in ok], eps)
        out[f"order{order}"] = {"runs": res, "cost": tab}
        print(f"order {order} done in {time.time() - t0:.0f}s", flush=True)
        for prob in probs:
            print(f"  {prob:14s}", "  ".join(f"{n}={tab[prob]['1e-08'][n]:.0f}" for n in names), flush=True)
    fn = "adaptive_pi.json" if pi else "adaptive_check.json"
    json.dump(out, open(os.path.join(ROOT, "data", "verify", fn), "w"), indent=1)


if __name__ == "__main__":
    main()
