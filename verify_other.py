"""Second check of the same count, by different methods (needs NumPy and SciPy).  It shares no code with verify.py.

usage:  python verify_other.py [data_4.json ...]

Upper bound: the mixed volume from ordinary volumes of convex hulls (inclusion-exclusion over Minkowski sums).
             This is floating point: strong evidence, not a proof.  The exact proof is in verify.py.
Lower bound: Krawczyk's test in interval arithmetic.  Every rounded operation is widened by one unit in the last
             place on both sides, so the enclosures are rigorous.  Boxes here are squares in the complex plane,
             and the equations are used in product form, not term by term.
"""
import itertools
import json
import os
import sys
from fractions import Fraction
from math import comb, factorial

import numpy as np
from scipy.spatial import ConvexHull

INF = np.inf


# ------------------------------------------------------------------ intervals: real [lo, hi], complex (re, im)

def low(x):
    return np.nextafter(x, -INF)


def high(x):
    return np.nextafter(x, INF)


def add(a, b):
    return low(a[0] + b[0]), high(a[1] + b[1])


def sub(a, b):
    return low(a[0] - b[1]), high(a[1] - b[0])


def mul(a, b):
    p = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return low(np.minimum(np.minimum(p[0], p[1]), np.minimum(p[2], p[3]))), high(np.maximum(np.maximum(p[0], p[1]), np.maximum(p[2], p[3])))


def cadd(a, b):
    return add(a[0], b[0]), add(a[1], b[1])


def cmul(a, b):
    return sub(mul(a[0], b[0]), mul(a[1], b[1])), add(mul(a[0], b[1]), mul(a[1], b[0]))


def number(x):
    """Interval around an exact decimal (as a real number)."""
    x = float(Fraction(x))
    return (low(x), high(x)), (0.0, 0.0)


def biggest(a):
    return np.maximum(np.abs(a[0]), np.abs(a[1]))


ONE, ZERO = ((1.0, 1.0), (0.0, 0.0)), ((0.0, 0.0), (0.0, 0.0))


# ------------------------------------------------------------------ the binding equations in product form

def symmetric(v):
    """Elementary symmetric functions e_0 .. e_k of k complex intervals."""
    e = [ONE] + [ZERO] * len(v)
    for x in v:
        for i in range(len(v), 0, -1):
            e[i] = cadd(e[i], cmul(x, e[i - 1]))
    return e


def equations(w, g, h, a, derivative):
    """w[p][q]: complex intervals.  Values of P's coefficients minus a, or the derivatives by all w_pq."""
    n = len(g)
    values = [[ZERO] * 3 for _ in range(n)]
    slopes = {}
    for k in (1, 2, 3):
        for J in itertools.combinations(range(3), k):
            hJ = ONE
            for q in J:
                hJ = cmul(hJ, h[q])
            v = []
            for p in range(n):
                x = g[p]
                for q in J:
                    x = cmul(x, w[p][q])
                v.append(x)
            if not derivative:
                e = symmetric(v)
                for i in range(1, n + 1):
                    values[i - 1][k - 1] = cadd(values[i - 1][k - 1], cmul(hJ, e[i]))
                continue
            for p in range(n):
                e = symmetric(v[:p] + v[p + 1:])
                for q in J:
                    x = cmul(g[p], hJ)
                    for s in J:
                        if s != q:
                            x = cmul(x, w[p][s])
                    for i in range(1, n + 1):
                        key = (i - 1, k - 1, p, q)
                        slopes[key] = cadd(slopes.get(key, ZERO), cmul(x, e[i - 1]))
    if derivative:
        return slopes
    minus = lambda x: ((-x[0][1], -x[0][0]), (0.0, 0.0))
    return [cadd(values[i][j], minus(a[i][j])) for j in range(3) for i in range(n)]


def krawczyk(W, d, relative):
    """For every row of W (complex, B x n x 3): is there exactly one, nonsingular solution in the box of this relative size?"""
    n, B = d['n'], len(W)
    N = 3 * n
    g, h = [number(x) for x in d['g']], [number(x) for x in d['h']]
    a = [[number(x) for x in row] for row in d['a']]
    c = W.reshape(B, N)
    rho = np.abs(c) * relative
    point = [[((W[:, p, q].real,) * 2, (W[:, p, q].imag,) * 2) for q in range(3)] for p in range(n)]
    R = rho.reshape(B, n, 3)
    box = [[((low(W[:, p, q].real - R[:, p, q]), high(W[:, p, q].real + R[:, p, q])),
             (low(W[:, p, q].imag - R[:, p, q]), high(W[:, p, q].imag + R[:, p, q]))) for q in range(3)] for p in range(n)]
    F = equations(point, g, h, a, False)
    J = np.zeros((4, B, N, N))                               # re lo, re hi, im lo, im hi
    for (i, j, p, q), x in equations(box, g, h, a, True).items():
        for s, part in enumerate((x[0][0], x[0][1], x[1][0], x[1][1])):
            J[s][:, j * n + i, 3 * p + q] = part
    middle = (J[0] + J[1]) / 2 + 1j * (J[2] + J[3]) / 2
    scale = np.abs(middle * np.abs(c)[:, None, :]).max(2)[:, :, None]
    Y = np.linalg.inv(middle * np.abs(c)[:, None, :] / scale) * np.abs(c)[:, :, None] / scale.transpose(0, 2, 1)
    yr, yi = Y.real, Y.imag
    # A = 1 - Y J(box) and s = Y F(centre), with intervals
    A = ((np.tile(np.eye(N), (B, 1, 1)),) * 2, (np.zeros((B, N, N)),) * 2)
    s = ZERO
    for t in range(N):
        y = ((yr[:, :, t, None],) * 2, (yi[:, :, t, None],) * 2)
        jt = ((J[0][:, t, None, :], J[1][:, t, None, :]), (J[2][:, t, None, :], J[3][:, t, None, :]))
        x = cmul(y, jt)
        A = (sub(A[0], x[0]), sub(A[1], x[1]))
        f = tuple(tuple(np.broadcast_to(z, (B,))[:, None] for z in part) for part in F[t])
        s = cadd(s, cmul(((yr[:, :, t],) * 2, (yi[:, :, t],) * 2), f))
    reach = np.zeros((B, N))
    for l in range(N):                                       # |entry| times |re| + |im| of the box, rounded up
        reach = high(reach + high(high(biggest((A[0][0][:, :, l], A[0][1][:, :, l])) + biggest((A[1][0][:, :, l], A[1][1][:, :, l]))) * rho[:, [l]]))
    ok = (high(biggest(s[0]) + reach) < low(rho)) & (high(biggest(s[1]) + reach) < low(rho))
    return ok.all(1) & np.isfinite(reach).all(1) & (rho > 0).all(1), rho


def newton(W, d, steps=3):
    """Ordinary Newton steps on the guesses (no proof needed here)."""
    n, B = d['n'], len(W)
    g, h = np.array([float(x) for x in d['g']]), np.array([float(x) for x in d['h']])
    a = np.array([[float(x) for x in r] for r in d['a']])
    for _ in range(steps):
        F, D = np.zeros((B, 3 * n), complex), np.zeros((B, 3 * n, 3 * n), complex)
        for k in (1, 2, 3):
            for J in itertools.combinations(range(3), k):
                v, hJ = g * np.prod(W[:, :, list(J)], 2), np.prod(h[list(J)])
                for p in range(n):
                    e = np.zeros((B, n), complex)
                    e[:, 0] = 1
                    for r in range(n):
                        if r != p:
                            e[:, 1:] = e[:, 1:] + v[:, [r]] * e[:, :-1]
                    for q in J:
                        D[:, (k - 1) * n:k * n, 3 * p + q] += hJ * v[:, [p]] * e
                full = np.zeros((B, n + 1), complex)
                full[:, 0] = 1
                for r in range(n):
                    full[:, 1:] = full[:, 1:] + v[:, [r]] * full[:, :-1]
                F[:, (k - 1) * n:k * n] += hJ * full[:, 1:]
        F -= a.T.reshape(-1)
        size = np.abs(D).max(2)
        W = W * (1 - np.linalg.solve(D / size[:, :, None], (F / size)[:, :, None])[:, :, 0].reshape(B, n, 3))
    return W


def separate(c, rho):
    """Are all boxes pairwise disjoint?  Sorted by the left end of the first coordinate, so only boxes that overlap there are compared further."""
    left, right = c[:, 0].real - 1.01 * rho[:, 0], c[:, 0].real + 1.01 * rho[:, 0]
    o = np.argsort(left)
    c, rho, left, right = c[o], rho[o], left[o], right[o]
    i, shift = np.arange(len(c)), 1
    while True:
        i = i[i + shift < len(c)]
        i = i[left[i + shift] <= right[i]]                   # the left ends increase, so a box that has no such neighbour is finished
        if not len(i):
            return True
        k = i + shift
        apart = np.maximum(np.abs(c[i].real - c[k].real), np.abs(c[i].imag - c[k].imag)) > 1.01 * (rho[i] + rho[k])
        if not apart.any(1).all():
            return False
        shift += 1


# ------------------------------------------------------------------ the mixed volume from convex hulls

def mixed_volume(n):
    supports = []
    for j in (1, 2):
        for i in range(1, n):
            pts = {(0,) * (2 * n - 2)}
            for I in itertools.combinations(range(n), i):
                for J in itertools.combinations(range(3), j):
                    pts.add(tuple(((p in I) - (n - 1 in I)) * ((q in J) - (2 in J)) for p in range(n - 1) for q in range(2)))
            supports.append(sorted(pts))
    kinds = [(np.array(S), supports.count(S)) for k, S in enumerate(supports) if S not in supports[:k]]
    total = 0.0
    for times in itertools.product(*[range(m + 1) for _, m in kinds]):
        if not any(times):
            continue
        X = np.zeros((1, 2 * n - 2), int)
        for t, (S, _) in zip(times, kinds):
            if t:
                X = np.unique((X[:, None, :] + t * S[None, :, :]).reshape(-1, X.shape[1]), axis=0)
                X = X[ConvexHull(X).vertices]
        sign = (-1) ** (sum(m for _, m in kinds) - sum(times))
        weight = np.prod([comb(m, t) for t, (_, m) in zip(times, kinds)])
        total += sign * weight * ConvexHull(X).volume
    return total


def prove(W, d, batch=4096):
    """Proves as many rows of W as it can, trying three box sizes; returns the centres, the radii and which are proved."""
    W = np.concatenate([newton(W[i:i + batch], d) for i in range(0, len(W), batch)])
    done, rho = np.zeros(len(W), bool), np.zeros((len(W), 3 * d['n']))
    for relative in (1e-7, 1e-6, 1e-8):
        left = np.where(~done)[0]
        for i in range(0, len(left), batch):
            part = left[i:i + batch]
            ok, r = krawczyk(W[part], d, relative)
            done[part[ok]] = True
            rho[part[ok]] = r[ok]
    return W.reshape(len(W), -1), rho, done


def main(paths):
    here = os.path.dirname(os.path.abspath(__file__))
    good = True
    for path in paths or [os.path.join(here, f'data_{n}.json') for n in (2, 3, 4)]:
        with open(path) as f:
            d = json.load(f)
        n = d['n']
        x = np.array(d['solutions'])
        c, rho, done = prove((x[:, 0::2] + 1j * x[:, 1::2]).reshape(-1, n, 3), d)
        apart = separate(c, rho)
        volume = mixed_volume(n)
        print(f'{n} + 3 sites: {done.sum()} of {len(c)} boxes proved by interval arithmetic, pairwise disjoint: {apart}; '
              f'mixed volume from convex hulls: {volume:.6f}')
        ok = done.all() and apart and abs(volume - len(c)) < 1e-3
        print(f'  {"CONFIRMED" if ok else "NOT CONFIRMED"}: {n}! * 3! * {len(c)} = {factorial(n) * 6 * len(c)}')
        good &= bool(ok)
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
