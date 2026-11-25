"""Projected order conditions of an explicit tableau with several levels, in the real unknowns
x = (Re a_ij, Im a_ij, i > j; for every level: Re b_1..b_m, Im b_2..b_m).
Works with scalars or duals (see dual.py)."""
from fractions import Fraction

from dual import C
from rk_trees import gamma, trees_upto


class System:
    def __init__(self, s, levels):
        self.s = s
        self.levels = levels                      # [(m, p)]
        self.na = s * (s - 1) // 2
        self.nx = 2 * self.na + sum(2 * m - 1 for m, _ in levels)
        self.pmax = max(p for _, p in levels)
        self.trees = trees_upto(self.pmax)

    def pack(self, T):
        import mpmath as mp
        x = []
        for i in range(1, self.s):
            for j in range(i):
                x += [mp.re(T.A[i][j]), mp.im(T.A[i][j])]
        for (m, p, b) in T.levels:
            x += [mp.re(z) for z in b] + [mp.im(z) for z in b[1:]]
        return x

    def unpack(self, x, zero):
        s = self.s
        A = [[C(zero, zero) for _ in range(s)] for _ in range(s)]
        k = 0
        for i in range(1, s):
            for j in range(i):
                A[i][j] = C(x[k], x[k + 1])
                k += 2
        bs = []
        for m, p in self.levels:
            re = x[k:k + m]
            im = [zero] + list(x[k + m:k + 2 * m - 1])
            k += 2 * m - 1
            bs.append([C(re[i], im[i]) for i in range(m)])
        return A, bs

    def phis(self, A, one, zero, trees=None):
        s = self.s
        cache, Acache = {}, {}

        def mv(v):
            return [sum((A[i][j] * v[j] for j in range(i)), C(zero, zero)) for i in range(s)]

        def phi(t):
            if t in cache:
                return cache[t]
            v = [C(one, zero) for _ in range(s)]
            for u in t:
                if u not in Acache:
                    Acache[u] = mv(phi(u))
                v = [v[i] * Acache[u][i] for i in range(s)]
            cache[t] = v
            return v

        return {t: phi(t) for t in (trees or self.trees)}

    def equations(self, x, one, zero, conv):
        A, bs = self.unpack(x, zero)
        ph = self.phis(A, one, zero)
        out = []
        for (m, p), b in zip(self.levels, bs):
            for t in trees_upto(p):
                v = sum((b[i] * ph[t][i] for i in range(m)), C(zero, zero))
                out.append(v.re - conv(Fraction(1, gamma(t))))
        return out
