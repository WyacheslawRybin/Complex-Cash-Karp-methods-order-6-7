"""Numbers of the fronts E_min(B) quoted in Section "Optimization" (Figure fig_pareto).

Order six: E_7 of the constrained minimum at B = 0.6 and B = 5, the flat end of the front, and the measured error
constants of the two front tableaux (B = 5 and max|coef| = 19.1, stored fixed-step runs of the order 5-6 paper)
relative to CCK6-opt(5), geometric mean over the nonlinear problems where both constants converged.
Order seven: the smallest E_8 of the descents from the 22 searched pairs, E_8 at B = 5 and the interior minimum.
    python front_numbers.py      -> ../../data/front.json
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import tables as TB  # noqa: E402

OUT = os.path.join(TB.DATA, "front.json")


def emin(pts, B):
    v = [E for mc, E in pts if mc <= B + 1e-9]
    return min(v) if v else None


def argmin(pts):
    mc, E = min(pts, key=lambda p: p[1])
    return dict(E=E, maxcoef=mc)


def gm(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


def main():
    out = {}
    # ---- order six
    d6 = json.load(open(TB.paths.inp("front_E_CCK6.json")))
    p6 = [(p["maxcoef"], p["E"]) for ch in d6 if ch["family"] == "CCK65" for p in ch["points"] if p["E"]]
    out["6"] = dict(E_B06=emin(p6, 0.6), E_B5=emin(p6, 5.0), flat=argmin(p6), n_points=len(p6))
    fr = json.load(open(TB.paths.inp("measured_cck_front.json")))
    ref = TB.measured()["CCK6(5)"]
    probs = [p for p in TB.MPROBS if p not in ("Dahlquist", "pendulum")]
    for key, name in (("CCK6(5)-B5", "B5"), ("CCK6(5)-L19", "L19")):
        r = []
        for p in probs:
            if p not in fr["mp"][key] or p not in ref:
                continue
            a = TB.classify(fr["mp"][key][p]["rows"], 6)
            b = ref[p]
            if a["cls"] != "deg" and b["cls"] != "deg":
                r.append(a["C"] / b["C"])
        info = fr["info"][key]
        info = info if isinstance(info, dict) else eval(info)      # stored as the repr of a dict
        out["6"]["meas_" + name] = dict(ratio_gm=gm(r), n=len(r), E=info["E"], maxcoef=info["maxcoef"])
    # ---- order seven
    d7 = json.load(open(TB.paths.inp("front_E_CCK7.json")))
    p7 = [(p["maxcoef"], p["E"]) for ch in d7 for p in ch["points"] if p["E"] and p["resid"] < 1e-12]
    s = json.load(open(os.path.join(TB.DATA, "cck7s_search.json")))
    p7s = p7 + [(r["maxcoef"], r["E"]) for r in s]
    # the pairs themselves are end points of descents as well
    inv = json.load(open(os.path.join(TB.DATA, "numbers.json")))["invariants"]
    pairs7 = [(inv[k]["mc"], inv[k]["E"]) for k in ("CCK7(6)", "CCK7-s(6)")]
    # descents from the 22 searched pairs under B = 5 (log of the order 7-8 paper, last line "best: ... E = ...")
    best22 = None
    for line in open(TB.paths.inp("Emin_87_76_5.log"), encoding="utf-8", errors="replace"):
        if line.startswith("best:"):
            best22 = float(line.split("E =")[1].split(",")[0])
    out["7"] = dict(E_B5_descents=emin(p7s, 5.0), E_B5=emin(p7s + pairs7, 5.0), best22_B5=best22,
                    flat=argmin(p7s), flat_rel_opt=1 - argmin(p7s)["E"] / inv["CCK7(6)"]["E"], n_points=len(p7s),
                    chains={ch["chain"]: dict(n=len(ch["points"]),
                                              Emin=min((p["E"] for p in ch["points"] if p["E"]), default=None))
                            for ch in d7})
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
