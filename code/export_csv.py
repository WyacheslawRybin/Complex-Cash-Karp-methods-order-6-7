"""CSV inputs of the MATLAB figures (paper_v2/matlab/plot_figures.m; formats are described in its header).

    python export_csv.py      -> matlab/csv/*.csv (paths.MATLAB)

pareto_<p>_points.csv   maxcoef, E               end points of the descents (order p = 6, 7)
pareto_<p>_pairs.csv    name, complex, maxcoef, E  the pairs of Table tab:tableaux
measured_<p>.csv        problem, then one column per pair: C / C_opt (NaN if one of the constants did not converge)
wp_<p>_<problem>.csv    name, complex, tol, err, nfev   variable-step runs (one row per tolerance, err > 0)
"""
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tables as TB  # noqa: E402

OUT = os.path.join(TB.paths.MATLAB, "csv")
WP_PROBS = ["VanderPol", "Kepler", "Lorenz5", "Arenstorf"]


def w(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(header)
        c.writerows(rows)


def front_points(order):
    if order == 6:
        d = json.load(open(TB.paths.inp("front_E_CCK6.json")))
        return [(p["maxcoef"], p["E"]) for ch in d if ch["family"] == "CCK65" for p in ch["points"] if p["E"]]
    d = json.load(open(TB.paths.inp("front_E_CCK7.json")))
    pts = [(p["maxcoef"], p["E"]) for ch in d for p in ch["points"] if p["E"] and p["resid"] < 1e-12]
    s = json.load(open(os.path.join(TB.DATA, "cck7s_search.json")))
    return pts + [(r["maxcoef"], r["E"]) for r in s]


def main():
    os.makedirs(OUT, exist_ok=True)
    inv = json.load(open(os.path.join(TB.DATA, "numbers.json")))["invariants"]
    for order, keys in ((6, TB.T6), (7, TB.T7)):
        w(f"pareto_{order}_points.csv", ["maxcoef", "E"], [(f"{a:.6g}", f"{b:.6g}") for a, b in front_points(order)])
        w(f"pareto_{order}_pairs.csv", ["name", "complex", "maxcoef", "E"],
          [(TB.nm(TB.PAIR_OF.get(k, k)), int(k in TB.COMPLEX), f"{inv[k]['mc']:.6g}", f"{inv[k]['E']:.6g}")
           for k in keys])
    M = TB.measured()
    probs = [p for p in TB.MPROBS if p not in ("Dahlquist", "pendulum")]
    for order, keys, ref in ((6, TB.T6, "CCK6(5)"), (7, TB.T7, "CCK7(6)")):
        others = [k for k in keys if k != ref]
        rows = []
        for p in probs:
            row = [p]
            for k in others:
                a, b = M[k].get(p), M[ref].get(p)
                ok = a and b and a["cls"] != "deg" and b["cls"] != "deg"
                row.append(f"{a['C'] / b['C']:.6g}" if ok else "NaN")
            rows.append(row)
        w(f"measured_{order}.csv", ["problem"] + [TB.nm(k) + ("|c" if k in TB.COMPLEX else "|r") for k in others], rows)
    ad = TB.adaptive()
    for order, keys in ((6, TB.P6), (7, TB.P7)):
        runs = ad[f"order{order}"]["runs"]
        for p in WP_PROBS:
            rows = []
            for k in keys:
                for r in runs[k][p]:
                    if r["err"] and r["err"] > 0 and math.isfinite(r["err"]):
                        rows.append((TB.nm(k), int(k in TB.COMPLEX), f"{r['tol']:.3g}", f"{r['err']:.6g}", r["nfev"]))
            w(f"wp_{order}_{p}.csv", ["name", "complex", "tol", "err", "nfev"], rows)
    print("written", len(os.listdir(OUT)), "files to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
