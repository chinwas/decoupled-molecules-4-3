"""How many decoupled molecules share one binding polynomial?  Exact check for n + 3 binding sites.

usage:  python verify.py [data_4.json ...]        (no arguments: data_2.json, data_3.json, data_4.json)

Standard library only.  Everything that decides the answer is done with whole numbers; floating point is
used only to make guesses, which are then proved.  README.md explains the mathematics:

  number of decoupled molecules  =  n! * 3! * (number of solutions of a reduced system with 2(n-1) unknowns)

upper_bound():  the reduced system has at most MV solutions, MV = mixed volume (Bernstein's theorem).
lower_bound():  it has at least as many solutions as there are proved, separate boxes in the data file.
"""
import itertools, json, os, sys
from fractions import Fraction
from math import factorial, isqrt, lcm, prod


class Rejected(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Rejected(why)


def whole(x):
    need(type(x) is int, 'a whole number was expected')
    return x


def subsets(k, size):
    return list(itertools.combinations(range(k), size))


# ---------------------------------------------------------------- upper bound: exact mixed volume

def solve(E, R):
    """Solve E x = R in whole numbers (several right-hand sides): returns D > 0 and D*x, with D = |det E|."""
    k = len(E)
    M = [list(E[i]) + list(R[i]) for i in range(k)]
    width, last = len(M[0]), 1
    for c in range(k):
        s = next((i for i in range(c, k) if M[i][c]), None)
        if s is None:
            return 0, None
        M[c], M[s] = M[s], M[c]
        pivot, top = M[c][c], M[c]
        for i in range(k):
            if i != c:
                f, row = M[i][c], M[i]
                M[i] = [(row[j] * pivot - f * top[j]) // last for j in range(width)]
        last = pivot
    sign = 1 if last > 0 else -1
    return sign * last, [[sign * v for v in M[i][k:]] for i in range(k)]


def upper_bound(d):
    """Mixed volume of the reduced system.  Rejected unless the list of mixed cells is provably complete."""
    n = whole(d['n'])
    m = 2 * (n - 1)
    # Coordinates on the reduced torus: m exchange matrices (+1 at (p,q),(r,s); -1 at (p,s),(r,q)) forming a lattice basis.
    basis = [tuple(map(whole, b)) for b in d['basis']]
    need(len(basis) == m and all(len(b) == 4 and 0 <= b[0] < n and 0 <= b[1] < n and 0 <= b[2] < 3 and 0 <= b[3] < 3
                                 for b in basis), 'bad basis')
    in_standard = [[((p == b[0]) - (p == b[1])) * ((q == b[2]) - (q == b[3])) for p in range(n - 1) for q in range(2)]
                   for b in basis]
    need(solve(in_standard, [[0]] * m)[0] == 1, 'the exchange matrices are not a lattice basis')
    # Exponents of the terms I x J of equation (i, j), and the constant term.
    supports = []
    for j in (1, 2):
        for i in range(1, n):
            points = {(0,) * m}
            for I in subsets(n, i):
                for J in subsets(3, j):
                    points.add(tuple(((p in I) - (r in I)) * ((q in J) - (s in J)) for p, r, q, s in basis))
            supports.append(sorted(points))
    # Every support lies in a multiple size[t] of one standard simplex; its corners are added, lifted "infinitely" high.
    P, L0, L1, own, size = [], [], [], [], []
    need(len(d['lift']) == m and len(d['corner_lift']) == m, 'bad lifts')
    for t, S in enumerate(supports):
        low = [min(a[c] for a in S) for c in range(m)]
        s = max(sum(a) for a in S) - sum(low)
        corners = [tuple(low)] + [tuple(low[c] + (s if c == e else 0) for c in range(m)) for e in range(m)]
        need(len(d['lift'][t]) == len(S) and len(d['corner_lift'][t]) == m + 1, 'bad lifts')
        P.append(S + corners)
        L0.append([whole(x) for x in d['lift'][t]] + [whole(x) for x in d['corner_lift'][t]])
        L1.append([0] * len(S) + [1] * (m + 1))              # the lift is L0 + T * L1 with T larger than anything
        own.append(len(S))
        size.append(s)
    total = mv = 0
    seen = set()
    for cell in d['cells']:
        need(len(cell) == m, 'bad cell')
        cell = tuple((whole(a), whole(b)) for a, b in cell)
        need(all(0 <= a < b < len(P[t]) for t, (a, b) in enumerate(cell)) and cell not in seen, 'bad or repeated cell')
        seen.add(cell)
        E = [[y - x for x, y in zip(P[t][a], P[t][b])] for t, (a, b) in enumerate(cell)]
        D, X = solve(E, [[L0[t][a] - L0[t][b], L1[t][a] - L1[t][b]] for t, (a, b) in enumerate(cell)])
        need(D > 0, 'a cell without volume')
        for t, (a, b) in enumerate(cell):                    # both ends lie strictly below every other lifted point
            A = P[t][a]
            for c, point in enumerate(P[t]):
                if c != a and c != b:
                    v0 = (L0[t][c] - L0[t][a]) * D + sum((y - x) * s[0] for x, y, s in zip(A, point, X))
                    v1 = (L1[t][c] - L1[t][a]) * D + sum((y - x) * s[1] for x, y, s in zip(A, point, X))
                    need(v1 > 0 or (v1 == 0 and v0 > 0), 'a listed cell is not a mixed cell')
        total += D
        if all(b < own[t] for t, (a, b) in enumerate(cell)):
            mv += D
    # The volumes of ALL mixed cells add up to the mixed volume of the simplices, prod(size).  So nothing is missing:
    need(total == prod(size), 'the cell volumes do not add up: some cell is missing')
    return mv, len(seen), total


# ---------------------------------------------------------------- lower bound: boxes with exactly one solution

class Equations:
    """F_ij(w) = sum over |I|=i, |J|=j of g^I h^J prod w_pq (p in I, q in J) - a_ij = 0,  i = 1..n, j = 1..3."""

    def __init__(self, d):
        self.n = n = whole(d['n'])
        exact = lambda x: Fraction(x) if type(x) is str else need(False, 'exact numbers must be written in quotes')
        self.g, self.h = [exact(x) for x in d['g']], [exact(x) for x in d['h']]
        need(len(self.g) == n and len(self.h) == 3 and all(self.g) and all(self.h), 'bad g or h')
        need(len(set(self.g)) == n and len(set(self.h)) == 3, 'g and h must be distinct')
        self.eq = []                                          # (common denominator, whole right side, [(whole coeff, factors)])
        for j in (1, 2, 3):
            for i in range(1, n + 1):
                terms = [(prod(self.g[p] for p in I) * prod(self.h[q] for q in J), [3 * p + q for p in I for q in J])
                         for I in subsets(n, i) for J in subsets(3, j)]
                a = exact(d['a'][i - 1][j - 1])
                L = lcm(a.denominator, *[c.denominator for c, _ in terms])
                self.eq.append((L, int(a * L), [(int(c * L), M) for c, M in terms]))

    def derivative(self, w):
        """Floating point: values and derivatives in the relative variables x_k (w_k -> w_k (1 + x_k))."""
        N = 3 * self.n
        F, D = [], []
        for L, a, terms in self.eq:
            f, row = complex(-a / L), [0j] * N
            for c, M in terms:
                T = complex(c / L)
                for k in M:
                    T *= w[k]
                f += T
                for k in M:
                    row[k] += T
            F.append(f)
            D.append(row)
        return F, D

    def improve(self, w):
        """Three Newton steps from the guess; returns the improved guess and an approximate inverse of the derivative."""
        for step in range(4):
            F, D = self.derivative(w)
            Y = inverse(D)
            if step < 3:
                w = [z * (1 - sum(y * f for y, f in zip(Y[k], F))) for k, z in enumerate(w)]
        return w, Y

    def prove(self, w, Y):
        """Finds r = 2^-e and proves: EXACTLY ONE solution w' has |w'_k - w_k| <= r |w_k| for all k, and it is nonsingular.

        With terms T_M at the centre, D the derivative there, and m = number of factors in the terms of an equation, test
            |Y F| + r * sum |1 - Y D| + 1.01 r^2 * sum |Y| m (m-1) sum |T_M|  <  r      in every row.
        Then x -> x - Y F(w (1 + x)) maps the box into itself and shrinks distances.  All numbers below are exact."""
        N = 3 * self.n
        centre, power = [], []                               # w_k = (whole + i whole) / 2^power, exactly
        for z in w:
            (a, b), (c, e) = z.real.as_integer_ratio(), z.imag.as_integer_ratio()
            q = max(b, e)
            centre.append((a * (q // b), c * (q // e)))
            power.append(q.bit_length() - 1)
        need(all(c != (0, 0) for c in centre), 'a coordinate is 0')
        F, D, curve, shift = [], [], [], []
        for L, a, terms in self.eq:                          # each equation is multiplied by L * 2^top
            T = []
            for c, M in terms:
                x, y, e = c, 0, 0
                for k in M:
                    u, v = centre[k]
                    x, y, e = x * u - y * v, x * v + y * u, e + power[k]
                T.append((x, y, e, M))
            top = max(e for _, _, e, _ in T)
            f, row, magnitude = [-a << top, 0], [[0, 0] for _ in range(N)], 0
            for x, y, e, M in T:
                x, y = x << (top - e), y << (top - e)
                f[0] += x
                f[1] += y
                magnitude += isqrt(x * x + y * y) + 1
                for k in M:
                    row[k][0] += x
                    row[k][1] += y
            F.append(f)
            D.append(row)
            m = len(T[0][3])
            curve.append(m * (m - 1) * magnitude)
            shift.append(top)
        common = lcm(*[L for L, _, _ in self.eq])
        rows, worst = [], Fraction(0)
        for k in range(N):
            entries = []
            for t in range(N):
                (a, b), (c, e) = Y[k][t].real.as_integer_ratio(), Y[k][t].imag.as_integer_ratio()
                q = max(b, e)
                entries.append((a * (q // b), c * (q // e), q.bit_length() - 1 + shift[t]))
            top = max(e for _, _, e in entries)
            unit = common << top                             # every quantity of this row is a whole number / unit
            f0 = f1 = bend = 0
            Z = [[0, 0] for _ in range(N)]
            for t, (y0, y1, e) in enumerate(entries):
                scale = (common // self.eq[t][0]) << (top - e)
                y0, y1 = y0 * scale, y1 * scale
                f0 += y0 * F[t][0] - y1 * F[t][1]
                f1 += y0 * F[t][1] + y1 * F[t][0]
                bend += (isqrt(y0 * y0 + y1 * y1) + 1) * curve[t]
                for z, (u, v) in zip(Z, D[t]):
                    z[0] -= y0 * u - y1 * v
                    z[1] -= y0 * v + y1 * u
            Z[k][0] += unit
            rows.append((isqrt(f0 * f0 + f1 * f1) + 1, sum(isqrt(x * x + y * y) + 1 for x, y in Z), bend, unit))
            worst = max(worst, Fraction(bend, unit))
        e = 20                                               # r <= 2^-20 justifies the factor 1.01
        while 2 ** e < 4 * worst:
            e += 1
        r = 2 ** e
        for f, z, bend, unit in rows:                        # the test, multiplied by 100 * unit * r^2
            need(100 * f * r * r + 100 * z * r + 101 * bend < 100 * unit * r, 'a guess could not be proved')
        return Fraction(1, r)


def inverse(D):
    N = len(D)
    big = [max(abs(x) for x in row) for row in D]
    need(all(big), 'the derivative is singular')
    M = [[x / big[i] for x in D[i]] + [(1 if i == j else 0) / big[i] + 0j for j in range(N)] for i in range(N)]
    for k in range(N):
        s = max(range(k, N), key=lambda i: abs(M[i][k]))
        M[k], M[s] = M[s], M[k]
        need(M[k][k] != 0, 'the derivative is singular')
        inv = 1 / M[k][k]
        M[k] = [x * inv for x in M[k]]
        for i in range(N):
            if i != k and M[i][k] != 0:
                f = M[i][k]
                M[i] = [x - f * y for x, y in zip(M[i], M[k])]
    return [row[N:] for row in M]


def lower_bound(d):
    """Number of solutions of the full equations that are proved, separate, and share the order of their row and column values."""
    E = Equations(d)
    n, N = E.n, 3 * E.n
    boxes, reference = [], None
    for row in d['solutions']:
        need(len(row) == 2 * N and all(type(x) is float and abs(x) < 1e30 for x in row), 'bad solution')
        w, Y = E.improve([complex(row[2 * k], row[2 * k + 1]) for k in range(N)])
        r = E.prove(w, Y)
        boxes.append((w, r))
        # Row values u_p = g_p prod_q w_pq and column values v_q = h_q prod_p w_pq, as exact fractions at the centre.
        exact = [(Fraction(z.real), Fraction(z.imag)) for z in w]
        values = [times([exact[3 * p + q] for q in range(3)], E.g[p]) for p in range(n)]
        values += [times([exact[3 * p + q] for p in range(n)], E.h[q]) for q in range(3)]
        if reference is None:
            reference = values
            for group in (values[:n], values[n:]):           # discs of relative radius 1/1000 around them are disjoint
                for (a, b), (c, e) in itertools.combinations(group, 2):
                    gap = (a - c) ** 2 + (b - e) ** 2
                    need(gap * 1000 ** 2 > 4 * max(a * a + b * b, c * c + e * e), 'row or column values too close')
        for (a, b), (c, e) in zip(reference, values):        # inside the box a value moves by less than 1 part in 100000
            need(((a - c) ** 2 + (b - e) ** 2) * 2100 ** 2 < a * a + b * b, 'a solution has another order of its values')
    # Separate boxes: sort by the size of the first entry; two boxes can meet only if these sizes nearly agree.
    order = sorted(range(len(boxes)), key=lambda i: abs(boxes[i][0][0]))
    for x, i in enumerate(order):
        for j in order[x + 1:]:
            v, w = boxes[i][0], boxes[j][0]
            if abs(w[0]) > abs(v[0]) * (1 + 1e-5):
                break
            need(any(abs(a - b) > 1e-5 * (abs(a) + abs(b)) for a, b in zip(v, w)), 'two boxes may overlap')
    return len(boxes)


def times(factors, start):
    x, y = Fraction(start), Fraction(0)
    for u, v in factors:
        x, y = x * u - y * v, x * v + y * u
    return x, y


# ---------------------------------------------------------------- both together

def refuse(_):
    raise Rejected('NaN and Infinity are not allowed')


def check(path):
    try:
        with open(path, encoding='ascii') as f:
            d = json.load(f, parse_constant=refuse)
        most, cells, total = upper_bound(d)
        least = lower_bound(d)
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError, OverflowError) as problem:
        raise Rejected(f'the file is not valid: {type(problem).__name__}: {problem}')
    n = d['n']
    need(least <= most, 'more solutions than the upper bound allows')
    return n, most, least, cells, total


def main(paths):
    here = os.path.dirname(os.path.abspath(__file__))
    paths = paths or [os.path.join(here, f'data_{n}.json') for n in (2, 3, 4)]
    good = True
    for path in paths:
        try:
            n, most, least, cells, total = check(path)
        except Rejected as why:
            print(f'{os.path.basename(path)}: REJECTED: {why}')
            good = False
            continue
        factor = factorial(n) * 6
        print(f'{n} + 3 sites')
        print(f'  reduced system: at most  {most} solutions  (exact mixed volume; {cells} cells, volumes add up to {total})')
        print(f'  reduced system: at least {least} solutions  ({least} separate boxes, each proved to hold exactly one)')
        if most == least:
            print(f'  PROVED: {n}! * 3! * {most} = {factor * most} decoupled molecules for a generic binding polynomial')
        else:
            print(f'  between {factor * least} and {factor * most} decoupled molecules')
            good = False
    return 0 if good else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
