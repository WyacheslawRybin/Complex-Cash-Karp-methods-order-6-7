"""Figures of the paper: fronts E_min(B) (fig_pareto), measured error constants relative to the -opt
tableau (fig_measured), work-precision diagrams with step-size control (fig_wp).
Colors: fixed categorical order of the reference palette, one color per method in both orders;
complex methods solid lines and filled markers, real methods dashed lines and open markers.
    python figures.py      -> ../paper/figures/fig_*.pdf
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tables as TB  # noqa: E402

FIG = os.path.join(HERE, "..", "paper", "figures")
COL = {"CCK6(5)": "#2a78d6", "CCK7(6)": "#2a78d6", "CCK6(5)-s": "#eb6834", "CCK7-s(6)": "#eb6834",
       "CRK6-opt": "#1baf7a", "CRK7-opt": "#1baf7a", "CRK6(4)": "#1baf7a", "CRK7(5)": "#1baf7a",
       "RK6-opt": "#eda100", "RK6-opt(4)": "#eda100", "DP6(5)": "#e87ba4",
       "Verner6(5)": "#008300", "Verner7(6)": "#008300", "Vern6(5)": "#6250d6", "Vern7": "#6250d6"}
MARK = {"CCK6(5)": "o", "CCK7(6)": "o", "CCK6(5)-s": "s", "CCK7-s(6)": "s", "CRK6-opt": "D", "CRK7-opt": "D",
        "CRK6(4)": "D", "CRK7(5)": "D", "RK6-opt": "v", "RK6-opt(4)": "v", "DP6(5)": "^",
        "Verner6(5)": "<", "Verner7(6)": "<", "Vern6(5)": ">", "Vern7": ">"}
INK, MUTED = "#0b0b0b", "#52514e"
# line styles of the work-precision diagrams: complex methods solid or dash-dot, real methods dashed or dotted
LS = {"CCK6(5)": "-", "CCK7(6)": "-", "CCK6(5)-s": "-", "CCK7-s(6)": "-", "CRK6(4)": "-.", "CRK7(5)": "-.",
      "RK6-opt(4)": (0, (5, 2)), "DP6(5)": (0, (2, 1.5)), "Verner6(5)": (0, (6, 2, 1, 2)), "Verner7(6)": (0, (6, 2, 1, 2)),
      "Vern6(5)": (0, (1, 1.2)), "Vern7": (0, (1, 1.2))}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.linewidth": 0.6, "lines.linewidth": 1.4, "legend.frameon": False,
                     "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42})


def style(k):
    cplx = k in TB.COMPLEX
    return dict(color=COL[k], marker=MARK[k], ls="-" if cplx else "--",
                mfc=COL[k] if cplx else "white", mec=COL[k], ms=4.5, mew=1.0)


def grid(ax):
    ax.grid(True, which="major", color="#e4e3df", lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ------------------------------------------------------------------ fronts
def front_points(order):
    if order == 6:
        d = json.load(open(TB.paths.inp("front_E_CCK6.json")))
        pts = [(p["maxcoef"], p["E"]) for ch in d if ch["family"] == "CCK65" for p in ch["points"] if p["E"]]
    else:
        d = json.load(open(TB.paths.inp("front_E_CCK7.json")))
        pts = [(p["maxcoef"], p["E"]) for ch in d for p in ch["points"] if p["E"] and p["resid"] < 1e-12]
        s = json.load(open(os.path.join(TB.DATA, "cck7s_search.json")))
        pts += [(r["maxcoef"], r["E"]) for r in s]
    return pts


def fig_pareto():
    inv = json.load(open(os.path.join(TB.DATA, "numbers.json")))["invariants"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, order, keys, tag in ((axs[0], 6, TB.T6, "(a) order six"), (axs[1], 7, TB.T7, "(b) order seven")):
        pts = front_points(order)
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        ax.scatter(x, y, s=5, color="#bdbcb7", lw=0, label="descent end points", zorder=1)
        B = np.geomspace(0.4, 400, 400)
        Emin = [y[x <= b + 1e-9].min() if np.any(x <= b + 1e-9) else np.nan for b in B]
        ax.step(B, Emin, where="post", color=INK, lw=1.0, label=r"$E_{\min}(B)$", zorder=2)
        for k in keys:
            r = inv[k]
            st = style(k)
            ax.plot([r["mc"]], [r["E"]], ls="none", marker=st["marker"], mfc=st["mfc"], mec=st["mec"], ms=5.5,
                    mew=1.0, label=TB.nm(TB.PAIR_OF.get(k, k)), zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\max|\mathrm{coef}|$")
        ax.set_ylabel(rf"$E_{{{order + 1}}}$")
        ax.set_title(tag, fontsize=8, loc="left", color=INK)
        grid(ax)
        leg = ax.legend(fontsize=6, loc="lower left" if order == 6 else "upper right", ncol=1, handletextpad=0.3,
                        frameon=True, framealpha=0.9, edgecolor="none")
        leg.get_frame().set_facecolor("white")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_pareto.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ measured constants
def fig_measured():
    M = TB.measured()
    probs = [p for p in TB.MPROBS if p not in ("Dahlquist", "pendulum")]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    for ax, keys, ref, tag in ((axs[0], TB.T6, "CCK6(5)", "(a) order six, relative to CCK6-opt(5)"),
                               (axs[1], TB.T7, "CCK7(6)", "(b) order seven, relative to CCK7-opt(6)")):
        xs = np.arange(len(probs))
        others = [k for k in keys if k != ref]
        n = len(others)
        w = 0.82 / n
        for i, k in enumerate(others):
            vals = []
            for p in probs:
                a, b = M[k].get(p), M[ref].get(p)
                ok = a and b and a["cls"] != "deg" and b["cls"] != "deg"
                vals.append(a["C"] / b["C"] if ok else np.nan)
            vals = np.array(vals)
            cplx = k in TB.COMPLEX
            ax.bar(xs + (i - (n - 1) / 2) * w, vals - 1, bottom=1, width=w * 0.86, color=COL[k] if cplx else "white",
                   edgecolor=COL[k], linewidth=0.8, label=TB.nm(k))
        ax.axhline(1, color=INK, lw=0.8)
        ax.set_yscale("log")
        ax.set_xlim(-0.6, len(probs) - 0.4)
        ax.set_xticks(xs)
        short = {"nonautonomous": "non-aut.", "Rossler": "Rössler"}
        ax.set_xticklabels([short.get(p, TB.PLAB[p]) for p in probs],
                           rotation=40, ha="right", rotation_mode="anchor", fontsize=6.5)
        ax.set_title(tag, fontsize=8, loc="left", color=INK)
        grid(ax)
        ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.5), handletextpad=0.2,
                  columnspacing=0.8)
    axs[0].set_ylabel(r"$C\,/\,C_{\mathrm{opt}}$ (log scale)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_measured.pdf"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ work-precision
def fig_wp():
    ad = TB.adaptive()
    probs = ["VanderPol", "Kepler", "Lorenz5", "Arenstorf"]
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.0))
    for row, (order, keys) in enumerate(((6, TB.P6), (7, TB.P7))):
        runs = ad[f"order{order}"]["runs"]
        for col, p in enumerate(probs):
            ax = axs[row, col]
            for k in keys:
                rs = [r for r in runs[k][p] if r["err"]]
                st = style(k)
                ax.plot([r["err"] for r in rs], [r["nfev"] for r in rs], color=st["color"], ls=LS[k],
                        lw=1.6 if k in ("CCK6(5)", "CCK7(6)") else 1.0, label=TB.nm(k))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.invert_xaxis()
            ax.axvline(1e-8, color=MUTED, lw=0.5, ls=":")
            grid(ax)
            ax.set_title(("order six: " if col == 0 else "") * 0 + TB.PLAB[p], fontsize=7.5, color=INK)
            if row == 1:
                ax.set_xlabel("error at $T$")
            if col == 0:
                ax.set_ylabel(f"evaluations (order {'six' if order == 6 else 'seven'})")
        axs[row, 0].legend(fontsize=5.5, loc="upper left", handletextpad=0.3, labelspacing=0.2, handlelength=2.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_wp.pdf"))
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    fig_pareto()
    fig_measured()
    fig_wp()
    print("written fig_pareto.pdf, fig_measured.pdf, fig_wp.pdf")


if __name__ == "__main__":
    main()
