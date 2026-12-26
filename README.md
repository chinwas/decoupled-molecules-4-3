# Two ligands, 4 + 3 binding sites: exactly 162,432 decoupled molecules

*26 December 2026. This has not been peer reviewed, and no human expert has checked it yet.*

**Result.** Take a molecule with 4 binding sites for one ligand and 3 for another. A generic binding polynomial
belongs to exactly **162,432** different decoupled molecules (molecules that differ only in the numbering of their
sites are counted once). Ren, Martini and Torres conjectured this number in 2017 [1, Question 6.1]. Here is a
computer-assisted proof that you can check in about 10 seconds with plain Python.

## The question

A *decoupled molecule* with n + 3 sites has binding energies g₁,…,gₙ for the first ligand, h₁, h₂, h₃ for the second,
and an interaction energy w_pq for every pair of sites that bind different ligands. Sites for the same ligand do not
interact. All energies are nonzero complex numbers, written multiplicatively. The binding polynomial sums over all
sets I and J of filled sites:

    P(X, Y) = Σ_I Σ_J  ∏_{p∈I} g_p · ∏_{q∈J} h_q
                       · ∏_{p∈I, q∈J} w_pq · X^|I| Y^|J|
            = Σ_ij a_ij X^i Y^j

Renumbering the sites does not change P. Let N(n, 3) be the number of decoupled molecules, up to renumbering, that
share one generic polynomial P. *Generic* means: for all coefficient vectors (a_ij) in some nonempty Zariski-open set.

**Known before.** N(n, 1) = n! was shown in earlier work, and N(n, 2) = 2(n!)² is proved in [1]. For more sites the
*mixed volume* gives an upper bound; the authors tabulated it. For (3, 3) a Gröbner basis computation confirmed the
bound, 1944. For (4, 3) the bound is 162,432, but checking that it is reached was out of reach for them, and their
numerical run found only 156,966 solutions because of numerical trouble. They conjectured N(4, 3) = 162,432.

**What is new here.** N(4, 3) = 162,432 is proved. The same program also gives N(2, 3) = 72 and N(3, 3) = 1944, which
were known and serve as controls.

## The proof

### Step 1: one order is enough

For a molecule define *row values* u_p = g_p w_p1 w_p2 w_p3 and *column values* v_q = h_q w_1q ⋯ w_nq. The part
of P in which all sites of the second ligand are filled (Y³) is a product, and so is the part in which all sites of the
first ligand are filled (Xⁿ):

    coefficient of Y³:  h₁h₂h₃ ∏_p (1 + u_p X)
    coefficient of Xⁿ:  g₁⋯gₙ ∏_q (1 + v_q Y)

Likewise the terms of P without Y are ∏_p (1 + g_p X), and the terms without X are ∏_q (1 + h_q Y). So P fixes the g, the
h, the u and the v, each up to order. What remains are the 2(n − 1) coefficients a_ij with 1 ≤ i ≤ n − 1 and j = 1, 2.

*Reduced system:* fix g, h, u, v **in a chosen order** and these 2(n − 1) coefficients; solve for w. The matrices w with
the given row and column values form a torus of dimension 3n − (n + 2) = 2(n − 1), so there are as many equations as
unknowns. Let R(n) be the number of solutions for generic data.

**Lemma.** N(n, 3) = n! · 3! · R(n).

*Proof.* Let Z be the set of all data (g, h, u, v, b) with nonzero g, h, u, v, with b ∈ ℂ^{2(n−1)} and with
u₁⋯uₙ · h₁h₂h₃ = v₁v₂v₃ · g₁⋯gₙ (both sides equal ∏g ∏h ∏w). The relation has a primitive exponent vector, so it cuts
out a connected torus; hence Z is smooth and irreducible, of dimension 4n + 3. This is also the number of parameters of
a molecule and the number of coefficients of P. The map from molecules to coefficients factors as

    molecules  ──Ψ──▶  Z  ──q──▶  coefficients.

Ψ is dominant, because Step 3 (for n = 4) finds a point where its derivative is invertible. Since Z is irreducible and has the
same dimension as the space of molecules, the fibres of Ψ over some nonempty Zariski-open subset of Z all have the same
finite number of points, which is R(n). The fibres of q are finite, so the image of the exceptional closed set has
smaller dimension than 4n + 3 and a generic coefficient vector avoids it. Over a generic coefficient vector, q has exactly
(n!·3!)² preimages: all orders of g, h, u and v. So there are (n!·3!)² R(n) molecules, and renumbering the sites moves
them around in groups of exactly n!·3!, because the g are distinct and the h are distinct. ∎

### Step 2: the reduced system has at most 1128 solutions

Let L be the lattice of whole-number n × 3 matrices whose rows and columns all sum to 0. For a basis E₁, …, E_m of L,
m = 2(n − 1), every w with the given row and column values is uniquely w = w° · t₁^E₁ ⋯ t_m^E_m (entry by entry) with
nonzero t. We take *exchange matrices* as basis: +1 at (p, q) and (r, s), −1 at (p, s) and (r, q). Then the term of a_ij
that belongs to the site sets I and J is a monomial in t with exponents ([p∈I] − [r∈I])·([q∈J] − [s∈J]).

By Bernstein's theorem [2], a system of m such equations has at most as many isolated solutions with nonzero t as the
*mixed volume* of its m exponent sets (with the exponent 0 of the constant term added). For generic data all solutions are
isolated. So R(n) is at most this mixed volume, and it is **6, 54 and 1128 for n = 2, 3 and 4**.

*How the mixed volume is certified.* The data file lists cells: one pair of points from every exponent set such that, for
the given heights ("lifts") of the points, all pairs are lowest at a common slope. By Huber and Sturmfels [3], the
volumes |det| of all such mixed cells add up to the mixed volume, for any generic lifting. We enlarge every exponent set
by the corners of a multiple d_i of one standard simplex, lifted higher than everything else. The enlarged sets have mixed
volume ∏ d_i, which is known exactly. The program checks every listed cell with whole-number arithmetic and checks that the
volumes add up to ∏ d_i (7⁶ = 117,649 for n = 4). So no cell is missing, and the cells that use no corner add up to the
mixed volume we want. (The inequalities are strict, so a small change that makes the lifting generic keeps all listed
cells; and if the corners are high enough, every mixed cell of the original sets is among them.)

### Step 3: the reduced system has at least 1128 solutions

`data_4.json` contains exact decimals for g, h and the twelve a_ij (i, j ≥ 1) and 1128 approximate solutions w of the full
equations. For each one the program proves, in exact arithmetic, that a small box around it contains **exactly one**
solution, and that the derivative is invertible there (a Krawczyk test [4], written out in `verify.py`). It also proves
that the 1128 boxes are disjoint and that all these solutions have the same row values and the same column values in the
same order: each value lies in one of four (or three) small disjoint discs, and the values are the roots of one quartic
(or cubic) polynomial. So all 1128 solutions lie over one single point of Z, and Ψ has an invertible derivative at each of
them. By the inverse function theorem each solution survives for all nearby points of Z, and generic points are among
those. Hence R(4) ≥ 1128.

Steps 2 and 3 give R(4) = 1128, and the lemma gives N(4, 3) = 24 · 6 · 1128 = **162,432**. ∎

## Check it yourself

Python 3.9 or newer, no other packages:

    python verify.py         # the proof, about 10 seconds
    python test_verify.py    # 33 tests, about 10 seconds

The last lines of `verify.py` should be

    4 + 3 sites
      reduced system: at most  1128 solutions  (exact mixed volume; 2099 cells, volumes add up to 117649)
      reduced system: at least 1128 solutions  (1128 separate boxes, each proved to hold exactly one)
      PROVED: 4! * 3! * 1128 = 162432 decoupled molecules for a generic binding polynomial

`verify_other.py` (needs NumPy and SciPy) is a second program that shares no code with the first. It proves the boxes with
rounded interval arithmetic and the equations in product form, and computes the mixed volume from volumes of convex hulls.
It confirms all numbers (the hull volumes are floating point, so they are evidence, not proof).

| File | What it is |
|---|---|
| `verify.py` | the proof: upper and lower bound, whole-number arithmetic |
| `data_2.json`, `data_3.json`, `data_4.json` | exact parameters, approximate solutions, mixed cells |
| `test_verify.py` | 33 tests of `verify.py`, among them damaged data files that must be refused |
| `verify_other.py` | second check, by different methods |

## More evidence (the proof does not need it)

- At the same exact parameters, **all 162,432 solutions of the twelve equations** were found and proved one by one, by both
  programs, with pairwise disjoint boxes. They fall into 144 orders of row and column values with exactly 1128 solutions
  each, as the lemma predicts. The list is about 34 MB and not in this repository.
- These solutions also give the result without the lemma: by the mixed volume that the authors computed for the twelve
  equations [1, Figure 8], a generic polynomial cannot have more than 162,432 solutions, and these reach that number.
- Starting from *one* solution at a new random point and following it around random loops, the number of solutions grew to
  6, 54 and 1128 and then stayed there (two runs for each n, no path lost).
- For n = 5 the reduced system has mixed volume 34,200 (same exact rules, 46,557 cells, list not in this repository). So
  N(5, 3) ≤ 5! · 3! · 34,200 = 24,624,000, exactly the mixed volume that the authors computed for (5, 3). Whether that
  many molecules exist is not shown.

## What is not shown

- Other cases stay open, for example (5, 3) and (4, 4).
- The count is over the complex numbers. It does not say how many of these molecules have positive real energies, which is
  Question 6.2 of [1].
- Special binding polynomials can have fewer solutions, or infinitely many.
- The proof relies on Bernstein's theorem, on the theorem of Huber and Sturmfels, and on Python's whole-number arithmetic.

## References

1. Y. Ren, J. W. R. Martini, J. Torres, *Decoupled molecules with binding polynomials of bidegree (n, 2)*,
   J. Math. Biol. 78 (2019) 879–898, [doi:10.1007/s00285-018-1295-x](https://doi.org/10.1007/s00285-018-1295-x),
   [arXiv:1711.06865](https://arxiv.org/abs/1711.06865). The quoted numbers are from the arXiv version.
2. D. N. Bernstein, *The number of roots of a system of equations*, Funct. Anal. Appl. 9 (1975) 183–185,
   [doi:10.1007/BF01075595](https://doi.org/10.1007/BF01075595).
3. B. Huber, B. Sturmfels, *A polyhedral method for solving sparse polynomial systems*, Math. Comp. 64 (1995) 1541–1555,
   [doi:10.1090/S0025-5718-1995-1297471-4](https://doi.org/10.1090/S0025-5718-1995-1297471-4). The cells were found by
   changing the lifting step by step, as in A. N. Jensen, *Tropical homotopy continuation*,
   [arXiv:1601.02818](https://arxiv.org/abs/1601.02818).
4. R. Krawczyk, *Newton-Algorithmen zur Bestimmung von Nullstellen mit Fehlerschranken*, Computing 4 (1969) 187–201,
   [doi:10.1007/BF02234767](https://doi.org/10.1007/BF02234767).

The question in this form is listed as problem
[decoupled-molecules-bidegree-four-three-root-count](https://lefttosolve.com/chemistry/p/decoupled-molecules-bidegree-four-three-root-count)
on lefttosolve.com.

*The proof, the programs and this text were made with Claude, an AI model by Anthropic, run by the repository owner.*
