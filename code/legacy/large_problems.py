"""Larger test systems: BRUSS-2D (882 equations), Pleiades (28), outer solar system (36), Lorenz-96 (1000).
Right-hand sides as in the order 5-6 and 7-8 papers; references from inputs/ (BRUSS-2D, Lorenz-96) and
from DOP853 with rtol = 1e-14 cached in data/ref_<name>.json (N-body).
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402

# ---------------------------------------------------------------- BRUSS-2D [HNW, Sect. II.10]
NG = 21
ALPHA = 2e-3


def _lap(w):
    """five-point Laplacian with reflecting (Neumann) boundaries; w has shape (NG, NG), axis 0 = x"""
    p = np.empty((NG + 2, NG + 2), w.dtype)
    p[1:-1, 1:-1] = w
    p[0, 1:-1] = w[1]
    p[-1, 1:-1] = w[-2]
    p[1:-1, 0] = w[:, 1]
    p[1:-1, -1] = w[:, -2]
    return (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * w) * (NG - 1) ** 2


def bruss2d(t, y):
    u = y[:NG * NG].reshape(NG, NG)
    v = y[NG * NG:].reshape(NG, NG)
    uuv = u * u * v
    du = 1.0 + uuv - 4.4 * u + ALPHA * _lap(u)
    dv = 3.4 * u - uuv + ALPHA * _lap(v)
    return np.concatenate([du.ravel(), dv.ravel()])


def bruss2d_y0():
    x = np.linspace(0.0, 1.0, NG)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.concatenate([(0.5 + Y).ravel(), (1.0 + 5.0 * X).ravel()])


# ---------------------------------------------------------------- Pleiades [HNW, Sect. II.10]
PL_M = np.arange(1.0, 8.0)
PL_Y0 = np.array([3, 3, -1, -3, 2, -2, 2, 3, -3, 2, 0, 0, -4, 4,
                  0, 0, 0, 0, 0, 1.75, -1.5, 0, 0, 0, -1.25, 1, 0, 0], float)


def pleiades(t, y):
    x, yy = y[0:7], y[7:14]
    dx = x[None, :] - x[:, None]
    dy = yy[None, :] - yy[:, None]
    r2 = dx * dx + dy * dy
    np.fill_diagonal(r2, 1.0)
    w = PL_M[None, :] * r2 ** (-1.5)
    np.fill_diagonal(w, 0.0)
    return np.concatenate([y[14:21], y[21:28], (w * dx).sum(1), (w * dy).sum(1)])


# ---------------------------------------------------------------- outer solar system [HLW, Sect. I.2.3]
SS_G = 2.95912208286e-4
SS_M = np.array([1.00000597682, 0.000954786104043, 0.000285583733151, 0.0000437273164546,
                 0.0000517759138449, 1.0 / 1.3e8])
SS_Q = np.array([[0, 0, 0],
                 [-3.5023653, -3.8169847, -1.5507963],
                 [9.0755314, -3.0458353, -1.6483708],
                 [8.3101420, -16.2901086, -7.2521278],
                 [11.4707666, -25.7294829, -10.8169456],
                 [-15.5387357, -25.2225594, -3.1902382]])
SS_V = np.array([[0, 0, 0],
                 [0.00565429, -0.00412490, -0.00190589],
                 [0.00168318, 0.00483525, 0.00192462],
                 [0.00354178, 0.00137102, 0.00055029],
                 [0.00288930, 0.00114527, 0.00039677],
                 [0.00276725, -0.00170702, -0.00136504]])
SS_Y0 = np.concatenate([SS_Q.ravel(), SS_V.ravel()])


def solar(t, y):
    q = y[:18].reshape(6, 3)
    d = q[None, :, :] - q[:, None, :]
    r2 = (d * d).sum(2)
    np.fill_diagonal(r2, 1.0)
    w = SS_G * SS_M[None, :] * r2 ** (-1.5)
    np.fill_diagonal(w, 0.0)
    return np.concatenate([y[18:], (w[:, :, None] * d).sum(1).ravel()])


# ---------------------------------------------------------------- Lorenz-96, d = 1000, F = 8
def lorenz96(t, y):
    return (np.roll(y, -1) - np.roll(y, 2)) * np.roll(y, 1) - y + 8.0


def rms(e):
    return float(np.sqrt(np.mean(e * e)))


def _nbody_ref(name, f, y0, T):
    fn = os.path.join(paths.DATA, f"ref_{name}.json")
    if os.path.exists(fn):
        return np.array(json.load(open(fn)))
    from scipy.integrate import solve_ivp
    sol = solve_ivp(f, (0.0, T), y0, method="DOP853", rtol=1e-14, atol=1e-16)
    json.dump(sol.y[:, -1].tolist(), open(fn, "w"))
    return sol.y[:, -1]


def problem(name):
    """(f, y0, T, reference, norm)"""
    if name == "BRUSS2D":
        ref = np.array(json.load(open(paths.inp("bruss2d_ref.json")))["y"])
        return bruss2d, bruss2d_y0(), 11.5, ref, rms
    if name == "Pleiades":
        return pleiades, PL_Y0, 3.0, _nbody_ref(name, pleiades, PL_Y0, 3.0), np.linalg.norm
    if name == "OuterSolar":
        return solar, SS_Y0, 2e5, _nbody_ref(name, solar, SS_Y0, 2e5), np.linalg.norm
    if name == "Lorenz96":
        ref = np.array([float(v) for v in json.load(open(paths.inp("l96_reference.json")))["ref"]])
        return lorenz96, 8.0 + np.sin(np.arange(1, 1001, dtype=float)), 1.0, ref, rms
    raise ValueError(name)


assert math.isfinite(ALPHA)
