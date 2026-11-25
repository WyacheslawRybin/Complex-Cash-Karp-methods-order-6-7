"""Break-even ratio kappa* over the accuracies 1e-4 ... 1e-12 with step-size control
(as Table kappacross of the CRK paper, item R3-5 of its review).

kappa* = (evaluations of the best real pair) / (evaluations of the best complex Cash-Karp pair) at the
accuracy eps, both at kappa = 1; geometric mean over the problems that reach eps, the number of
problems with kappa* > 1, and the same against the projected pair CRK6(4) / CRK7(5).
Input: data/verify/adaptive_check.json (or adaptive_pi.json with the argument "pi").
    python kappa_cross.py [pi]   -> ../../data/kappa_cross[_pi].json
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
GROUPS = {6: (["CCK6(5)", "CCK6(5)-s"], ["DP6(5)", "Verner6(5)", "Vern6(5)", "RK6-opt(4)"], "CRK6(4)"),
          7: (["CCK7(6)", "CCK7-s(6)"], ["Verner7(6)", "Vern7"], "CRK7(5)")}
EPS = [str(x) for x in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12)]


def gm(v):
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else None


def main():
    pi = len(sys.argv) > 1 and sys.argv[1] == "pi"
    d = json.load(open(os.path.join(DATA, "verify", "adaptive_pi.json" if pi else "adaptive_check.json")))
    out = {}
    for order, (cck, real, crk) in GROUPS.items():
        cost = d[f"order{order}"]["cost"]
        out[order] = {}
        for eps in EPS:
            kr, kc, kbest = [], [], []
            for prob, c in cost.items():
                ce = c[eps]
                cc = min(ce[m] for m in cck if m in ce)
                cr = min(ce[m] for m in real if m in ce)
                if math.isfinite(cc) and math.isfinite(cr):
                    kr.append(cr / cc)
                if math.isfinite(cc) and math.isfinite(ce[crk]):
                    kc.append(ce[crk] / cc)
                if all(m in ce for m in cck):
                    kbest.append(min(cck, key=lambda m: ce[m]))
            out[order][eps] = dict(real=gm(kr), real_wins=sum(k > 1 for k in kr), n=len(kr),
                                   crk=gm(kc), crk_wins=sum(k > 1 for k in kc), n_crk=len(kc),
                                   best_cck={m: kbest.count(m) for m in cck})
            r = out[order][eps]
            print(f"order {order} eps {eps}: kappa* vs real {r['real']:.3f} ({r['real_wins']}/{r['n']}), "
                  f"vs {crk} {r['crk']:.3f} ({r['crk_wins']}/{r['n_crk']}) best {r['best_cck']}")
    json.dump(out, open(os.path.join(DATA, "kappa_cross_pi.json" if pi else "kappa_cross.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
