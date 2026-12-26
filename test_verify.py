"""Tests for verify.py (standard library only, about 10 seconds):  python test_verify.py

1. The three data files give the known counts 72 and 1944 and the new one, 162432.
2. The equations agree with the binding polynomial written out from its definition, molecule by molecule.
3. Damaged data files are refused.
"""
import copy
import itertools
import json
import math
import os
import random
import sys
import tempfile
from fractions import Fraction

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify  # noqa: E402

failures = 0


def report(ok, text):
    global failures
    failures += not ok
    print(('ok    ' if ok else 'FAIL  ') + text, flush=True)


def load(n):
    with open(os.path.join(HERE, f'data_{n}.json')) as f:
        return json.load(f)


def result(d, raw=None):
    """(at most, at least) for the reduced system, or the reason why the data are refused."""
    handle, path = tempfile.mkstemp(suffix='.json')
    try:
        with os.fdopen(handle, 'w') as f:
            f.write(json.dumps(d) if raw is None else raw)
        n, most, least, _, _ = verify.check(path)
        return most, least
    except verify.Rejected as why:
        return str(why)
    finally:
        os.remove(path)


def binding_polynomial(g, h, w):
    """Coefficients a_ij summed over all states: which sites of the first and of the second ligand are filled."""
    n, a = len(g), {}
    for T in itertools.product((0, 1), repeat=n):
        for S in itertools.product((0, 1), repeat=3):
            weight = math.prod(g[p] for p in range(n) if T[p]) * math.prod(h[q] for q in range(3) if S[q])
            for p in range(n):
                for q in range(3):
                    if T[p] and S[q]:
                        weight = weight * w[p][q]
            a[sum(T), sum(S)] = a.get((sum(T), sum(S)), 0) + weight
    return a


# ---------------------------------------------------------------- 1. the counts
for n, reduced, total in ((2, 6, 72), (3, 54, 1944), (4, 1128, 162432)):
    r = result(load(n))
    report(r == (reduced, reduced) and math.factorial(n) * 6 * reduced == total, f'{n} + 3 sites: {r} -> {total}')

# ---------------------------------------------------------------- 2. the definition
rng = random.Random(1)
for n in (2, 3, 4):
    d = load(n)
    E = verify.Equations(d)
    w = [[Fraction(rng.randint(-9, 9) or 5, rng.randint(1, 5)) for _ in range(3)] for _ in range(n)]
    a = binding_polynomial(E.g, E.h, w)
    flat = [x for r in w for x in r]
    mine = []
    for t, (L, rhs, terms) in enumerate(E.eq):
        i, j = t % n + 1, t // n + 1
        mine.append((sum(c * math.prod(flat[k] for k in M) for c, M in terms) / Fraction(L), a[i, j]))
    report(all(x == y for x, y in mine), f'{n} + 3 sites: the {3 * n} equations equal the binding polynomial at a random exact molecule')
    worst = 0
    for row in rng.sample(d['solutions'], min(6, len(d['solutions']))):
        z, _ = E.improve([complex(row[2 * k], row[2 * k + 1]) for k in range(3 * n)])
        a = binding_polynomial([float(x) for x in E.g], [float(x) for x in E.h], [z[3 * p:3 * p + 3] for p in range(n)])
        size = max(abs(x) for x in z) ** 3
        worst = max(worst, max(abs(a[i, j] - float(d['a'][i - 1][j - 1])) / size for i in range(1, n + 1) for j in (1, 2, 3)))
    report(worst < 1e-9, f'{n} + 3 sites: listed molecules have the prescribed binding polynomial (largest relative error {worst:.0e})')
for _ in range(200):                                         # the exact linear solver
    k = rng.randint(1, 6)
    M = [[rng.randint(-4, 4) for _ in range(k)] for _ in range(k)]
    x = [rng.randint(-9, 9) for _ in range(k)]
    D, X = verify.solve(M, [[sum(a * b for a, b in zip(r, x))] for r in M])
    det = sum((-1) ** sum(p[i] > p[j] for i in range(k) for j in range(i + 1, k)) * math.prod(M[i][p[i]] for i in range(k))
              for p in itertools.permutations(range(k)))
    if D != abs(det) or (D and [r[0] for r in X] != [D * v for v in x]):
        report(False, 'exact linear solver')
        break
else:
    report(True, 'exact linear solver: 200 random systems')

# ---------------------------------------------------------------- 3. damaged files (3 + 3 sites)
good = load(3)
ANOTHER_ORDER = [-0.2307293936, 0.1344035862, 1.407720492, -0.7296505139, -1.009705705, -1.592277597, 2.890923498, -1.790749716,
                 0.2809289142, -0.1598482037, -0.2057080116, -0.3775381058, -0.8401209125, -1.579848894, -0.326911728, -0.50414045,
                 0.5024208816, 0.9050637515]


def damaged(text, change, reason):
    d = copy.deepcopy(good)
    change(d)
    r = result(d)
    report(isinstance(r, str) and reason in r, f'{text}: {r}')


def put(key, value, *where):
    def change(d):
        x = d[key]
        for i in where[:-1]:
            x = x[i]
        x[where[-1]] = value
    return change


own = next(i for i, c in enumerate(good['cells']) if all(b < len(good['lift'][t]) for t, (a, b) in enumerate(c)))
damaged('a mixed cell is missing', lambda d: d['cells'].pop(own), 'do not add up')
damaged('a mixed cell is listed twice', lambda d: d['cells'].append(d['cells'][own]), 'repeated')
damaged('a wrong cell is added', lambda d: d['cells'].append([[0, 1], [0, 1], [0, 2], [0, 3]]), 'cell')
damaged('a lift is lowered', lambda d: d['lift'][0].__setitem__(4, -10 ** 9), 'not a mixed cell')
damaged('a corner lift is far below', lambda d: d['corner_lift'][1].__setitem__(3, -10 ** 9), 'not a mixed cell')
damaged('the basis repeats a matrix', lambda d: d['basis'].__setitem__(0, d['basis'][1]), 'not a lattice basis')
damaged('a cell index is out of range', put('cells', 99, own, 0, 1), 'bad or repeated')
damaged('a cell index is true instead of a number', put('cells', True, own, 0, 1), 'whole number')
damaged('a solution is listed twice', lambda d: d['solutions'].__setitem__(5, d['solutions'][6]), 'overlap')
damaged('a true solution with another order', lambda d: d['solutions'].__setitem__(5, ANOTHER_ORDER), 'another order')
damaged('nonsense instead of a solution', lambda d: d['solutions'].__setitem__(5, [1.5 + 0.1 * k for k in range(18)]), '')
damaged('a coordinate is 0', put('solutions', 0.0, 5, 0) if good['solutions'][5][1] == 0 else
        lambda d: (put('solutions', 0.0, 5, 0)(d), put('solutions', 0.0, 5, 1)(d)), '')
damaged('g is a rounded number, not an exact one', put('g', -0.8, 0), 'quotes')
damaged('two equal values in g', lambda d: d['g'].__setitem__(1, d['g'][0]), 'distinct')
damaged('g contains 1/0', put('g', '1/0', 0), 'not valid')
damaged('g contains a word', put('g', 'abc', 0), 'not valid')
damaged('a coefficient is null', put('a', None, 0, 0), 'quotes')
damaged('the list of cells is missing', lambda d: d.pop('cells'), 'not valid')
damaged('n is wrong', lambda d: d.__setitem__('n', 4), '')
text = json.dumps(good)
for name, raw in (('NaN in a solution', text.replace(str(good['solutions'][5][0]), 'NaN', 1)), ('not JSON', text[:-5]), ('empty file', '')):
    r = result(None, raw)
    report(isinstance(r, str) and ('not valid' in r or 'not allowed' in r), f'{name}: {r[:90]}')
short = copy.deepcopy(good)
short['solutions'].pop()
report(result(short) == (54, 53), 'one solution missing: only "at least 53, at most 54" is claimed')
print('ALL PASS' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
