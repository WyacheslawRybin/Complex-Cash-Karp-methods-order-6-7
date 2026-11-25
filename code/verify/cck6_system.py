"""Equations of a six-stage sixth-order projected tableau in the 41 free real unknowns
x = (Re a_ij, Im a_ij for i > j; Re b_1..b_6; Im b_2..b_6), and of the assumption (W) with beta = x[41].

All functions take a list of scalars or duals (mpmath or arb) and return lists of the same kind.
"""
from fractions import Fraction

from dual import C
from rk_trees import BY_ORDER, gamma, trees_upto, _ALL

S = 6
NA = S * (S - 1) // 2
NX = 2 * NA + S + (S - 1)     # 41
TREES6 = trees_upto(6)


def canon(children):
    return tuple(sorted(children, key=_ALL.index))


LEAF = ()


def add_leaf(t):
    return canon(t + (LEAF,))


def wrap(t):            # A Phi_t
    return (t,)


def merge(t, u):        # Phi_t o Phi_u
    return canon(t + u)


def omitted_trees():
    """trees t1 with stage weights P(c o Ac) for P = A, CA, AC, A^2, C^2 (Proposition w)"""
    t1 = canon((LEAF, wrap(LEAF)))           # c o Ac
    return {"A": wrap(t1), "CA": add_leaf(wrap(t1)), "AC": wrap(add_leaf(t1)),
            "A2": wrap(wrap(t1)), "C2": add_leaf(add_leaf(t1))}


def unpack(x, zero):
    A = [[C(zero, zero) for _ in range(S)] for _ in range(S)]
    k = 0
    for i in range(1, S):
        for j in range(i):
            A[i][j] = C(x[k], x[k + 1])
            k += 2
    b = [C(x[2 * NA + i], zero) for i in range(S)]
    for i in range(1, S):
        b[i] = C(b[i].re, x[2 * NA + S + i - 1])
    return A, b


def matvec(A, v, zero):
    return [sum((A[i][j] * v[j] for j in range(i)), C(zero, zero)) for i in range(S)]


def phis(A, trees, one, zero):
    cache = {}
    Acache = {}

    def phi(t):
        if t in cache:
            return cache[t]
        v = [C(one, zero) for _ in range(S)]
        for u in t:
            if u not in Acache:
                Acache[u] = matvec(A, phi(u), zero)
            Au = Acache[u]
            v = [v[i] * Au[i] for i in range(S)]
        cache[t] = v
        return v

    return {t: phi(t) for t in trees}


def conditions(x, one, zero, trees=TREES6, conv=None):
    """Re(b^T Phi_t) - 1/gamma(t); conv(Fraction) converts the exact constants"""
    A, b = unpack(x, zero)
    ph = phis(A, trees, one, zero)
    out = []
    for t in trees:
        v = sum((b[i] * ph[t][i] for i in range(S)), C(zero, zero))
        out.append(v.re - conv(Fraction(1, gamma(t))))
    return out


def w_vector(x, beta, one, zero):
    A, b = unpack(x, zero)
    e = [C(one, zero) for _ in range(S)]
    c = matvec(A, e, zero)
    Ac = matvec(A, c, zero)
    c2 = [ci * ci for ci in c]
    Ac2 = matvec(A, c2, zero)
    A2c = matvec(A, Ac, zero)
    w = [c[i] * Ac[i] + Ac2[i] * beta - A2c[i] * (beta * 2 + 3) for i in range(S)]
    return w, b, c, Ac


def system_E(xb, one, zero, conv):
    """38 equations of Theorem c6: Re/Im w_3, w_4, w_5 and the 32 conditions without the omitted trees"""
    x, beta = xb[:NX], xb[NX]
    w, _, _, _ = w_vector(x, beta, one, zero)
    om = set(omitted_trees().values())
    keep = [t for t in TREES6 if t not in om]
    assert len(keep) == 32, len(keep)
    eqs = []
    for i in (2, 3, 4):
        eqs += [w[i].re, w[i].im]
    return eqs + conditions(x, one, zero, keep, conv)
