"""Rooted trees, elementary weights and projected order conditions, written from scratch.

Independent of the code of the order 5-6 and 7-8 papers: it is used to re-check their results.
A tree is a sorted tuple of its subtrees; the tree with one vertex is ().
"""
import math
from functools import lru_cache

import mpmath as mp

_ALL = [()]           # all trees, ordered by order
_ORD = {(): 1}


def _forests(rem, max_idx):
    if rem == 0:
        yield ()
        return
    for idx in range(max_idx, -1, -1):
        t = _ALL[idx]
        if _ORD[t] <= rem:
            for rest in _forests(rem - _ORD[t], idx):
                yield (t,) + rest


def _build(nmax):
    by = {1: [()]}
    for n in range(2, nmax + 1):
        new = []
        nprev = len(_ALL)
        for f in _forests(n - 1, nprev - 1):
            t = tuple(sorted(f, key=lambda u: _ALL.index(u)))
            new.append(t)
        for t in new:
            _ORD[t] = n
        _ALL.extend(new)
        by[n] = new
    return by


BY_ORDER = _build(9)


def order(t):
    return _ORD[t]


def trees_upto(p):
    return [t for n in range(1, p + 1) for t in BY_ORDER[n]]


@lru_cache(maxsize=None)
def gamma(t):
    g = order(t)
    for u in t:
        g *= gamma(u)
    return g


@lru_cache(maxsize=None)
def sigma(t):
    s = 1
    for u in set(t):
        k = t.count(u)
        s *= sigma(u) ** k * math.factorial(k)
    return s


class Tableau:
    """Explicit complex tableau A (s x s, strictly lower) with weight vectors of several levels."""

    def __init__(self, A, levels):
        self.A = A                    # list of lists of mpc
        self.s = len(A)
        self.levels = levels          # list of (m, p, b) with len(b) == m
        self._phi = {}

    def c(self):
        return [mp.fsum(self.A[i]) for i in range(self.s)]

    def phi(self, t):
        if t in self._phi:
            return self._phi[t]
        v = [mp.mpc(1)] * self.s
        for u in t:
            pu = self.phi(u)
            Au = [mp.fsum(self.A[i][j] * pu[j] for j in range(i)) for i in range(self.s)]
            v = [v[i] * Au[i] for i in range(self.s)]
        self._phi[t] = v
        return v

    def bphi(self, b, t):
        ph = self.phi(t)
        return mp.fsum(b[i] * ph[i] for i in range(len(b)))

    def residuals(self, b, p, projected=True):
        out = []
        for t in trees_upto(p):
            v = self.bphi(b, t)
            out.append((mp.re(v) if projected else v) - mp.mpf(1) / gamma(t))
        return out

    def err_coeffs(self, b, k):
        """e(t) = (Re(b^T Phi_t) - 1/gamma(t)) / sigma(t) over the trees of order k."""
        return [(mp.re(self.bphi(b, t)) - mp.mpf(1) / gamma(t)) / sigma(t) for t in BY_ORDER[k]]


def norm2(v):
    return mp.sqrt(mp.fsum(abs(x) ** 2 for x in v))


assert [len(BY_ORDER[n]) for n in range(1, 10)] == [1, 1, 2, 4, 9, 20, 48, 115, 286]
