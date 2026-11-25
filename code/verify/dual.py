"""Forward-mode dual numbers over a generic scalar type (mpmath mpf or flint arb), and complex duals.

Used both for Newton refinement in mpmath and for interval Jacobians in Arb.
"""


class D:
    __slots__ = ("v", "g")

    def __init__(self, v, g):
        self.v = v
        self.g = g            # dict {index: derivative}, sparse

    @staticmethod
    def const(v):
        return D(v, {})

    @staticmethod
    def var(v, i, one):
        return D(v, {i: one})

    def __add__(self, o):
        if not isinstance(o, D):
            return D(self.v + o, self.g)
        g = dict(self.g)
        for k, x in o.g.items():
            g[k] = g[k] + x if k in g else x
        return D(self.v + o.v, g)

    __radd__ = __add__

    def __neg__(self):
        return D(-self.v, {k: -x for k, x in self.g.items()})

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if not isinstance(o, D):
            return D(self.v * o, {k: x * o for k, x in self.g.items()})
        g = {k: x * o.v for k, x in self.g.items()}
        for k, x in o.g.items():
            g[k] = g[k] + self.v * x if k in g else self.v * x
        return D(self.v * o.v, g)

    __rmul__ = __mul__


class C:
    """complex number re + i*im with dual (or scalar) parts"""
    __slots__ = ("re", "im")

    def __init__(self, re, im):
        self.re = re
        self.im = im

    def __add__(self, o):
        if isinstance(o, C):
            return C(self.re + o.re, self.im + o.im)
        return C(self.re + o, self.im)

    __radd__ = __add__

    def __neg__(self):
        return C(-self.re, -self.im)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, C):
            return C(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
        return C(self.re * o, self.im * o)

    __rmul__ = __mul__
