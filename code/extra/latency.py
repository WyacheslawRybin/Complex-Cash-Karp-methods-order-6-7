"""Latency model of the companion paper (eq. latency there) for the complex Cash-Karp pairs.

A real multiplication takes L_m = 1 and an addition L_a = nu; a complex addition takes L_a, a real-by-complex
product L_m and a complex product L_m + L_a.  D_R and D_C are the critical paths of the real and the complex
evaluation of f (Table latency of the companion paper).  A real stage takes l_R = D_R + L_m + L_a, and a
projected step with s stages, the first m of them real,
    T_C = D_R + (m-1) l_R + (L_m + L_a + D_C) + (s-m-1)(L_m + 2 L_a + D_C) + L_m + 2 L_a,
so that kappa_lat = T_C / (s l_R).  The cost of a complex pair at the latency kappa_lat is kappa_lat times its
number of evaluations (data/verify/adaptive_check.json, data/large.json).
    python latency.py        -> ../../data/latency.json
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")

# critical paths as (multiplications, additions) on the longest path, from the companion paper
PATHS = {"VanderPol": ((2, 2), (2, 4)), "Rossler": ((1, 2), (1, 3)), "Bouali": ((2, 1), (2, 3)),
         "Lorenz5": ((1, 2), (1, 3)), "RigidBody": ((2, 0), (2, 1)), "Brusselator": ((2, 1), (2, 3)),
         "BRUSS2D": ((2, 1), (2, 3))}
GROUPS = {6: (["CCK6(5)", "CCK6(5)-s"], ["RK6-opt(4)", "DP6(5)", "Verner6(5)", "Vern6(5)"], 6, 1),
          7: (["CCK7(6)", "CCK7-s(6)"], ["Verner7(6)", "Vern7"], 8, 3)}


def kappa_lat(dr, dc, s, m, nu):
    Lm, La = 1.0, nu
    DR = dr[0] * Lm + dr[1] * La
    DC = dc[0] * Lm + dc[1] * La
    lR = DR + Lm + La
    T = DR + (m - 1) * lR + (Lm + La + DC) + (s - m - 1) * (Lm + 2 * La + DC) + Lm + 2 * La
    return T / (s * lR)


def main():
    ad = json.load(open(os.path.join(DATA, "verify", "adaptive_check.json")))
    lg = json.load(open(os.path.join(DATA, "large.json")))["cost"]
    out = {}
    for order, (cck, real, s, m) in GROUPS.items():
        out[order] = {}
        for prob, (dr, dc) in PATHS.items():
            c = lg[prob] if prob == "BRUSS2D" else ad[f"order{order}"]["cost"][prob]
            if prob == "BRUSS2D":
                cc = min(c[k]["1e-08"] for k in cck)
                cr = min(c[k]["1e-08"] for k in real)
            else:
                cc = min(c["1e-08"][k] for k in cck)
                cr = min(c["1e-08"][k] for k in real)
            # critical paths as (multiplications, additions)
            r = {"ratio_kappa1": cc / cr, "DR": list(dr), "DC": list(dc)}
            for nu in (0.25, 1.0):
                k = kappa_lat(dr, dc, s, m, nu)
                r[f"kappa_lat_nu{nu:g}"] = k
                r[f"ratio_nu{nu:g}"] = k * cc / cr
            out[order][prob] = r
            print(f"order {order} {prob:12s} kappa_lat {r['kappa_lat_nu0.25']:.3f}/{r['kappa_lat_nu1']:.3f}  "
                  f"ratio k=1 {r['ratio_kappa1']:.3f}  nu=1/4 {r['ratio_nu0.25']:.3f}  nu=1 {r['ratio_nu1']:.3f}")
    json.dump(out, open(os.path.join(DATA, "latency.json"), "w"), indent=1)
    # check against the companion paper for six stages: 1.13-1.18 at nu=1/4, 1.33-1.50 at nu=1
    k6 = [kappa_lat(dr, dc, 6, 1, 0.25) for dr, dc in PATHS.values()]
    assert abs(min(k6) - 1.13) < 0.006 and abs(max(k6) - 1.18) < 0.006, k6
    assert math.isfinite(sum(k6))


if __name__ == "__main__":
    main()
