"""Exact discrete model of best-of-N selection under a misaligned proxy.

A candidate falls in proxy bin ``i`` (bins ordered by increasing proxy score)
with probability ``p[i]`` and has conditional expected true reward ``r[i]``.
Best-of-N draws ``N`` iid candidates and keeps one with the largest proxy
bin, breaking ties uniformly at random, so the selected bin is the maximum
bin and its expected true reward is ``r[max bin]``.

Everything is exact ``Fraction`` arithmetic.  Key identity used throughout:
with ``F[k]`` the CDF up to bin ``k``,

    E[N+1] - E[N] = sum_k (r[k+1] - r[k]) * F[k]**N * (1 - F[k])

so the direction of the best-of-N curve at budget ``N`` is a weighted sum of
the local alignments ``r[k+1] - r[k]``, with weights that concentrate on
higher thresholds as ``N`` grows.

Pooling (coarsening) partitions the bins into consecutive intervals and
selects uniformly inside the top interval present; a pooled interval ``B``
behaves like one bin with mass ``sum p`` and reward the mass-weighted mean
of ``r`` over ``B``.  The PAVA (pool-adjacent-violators) partition is the
pooling whose interval rewards are nondecreasing and which is the
weighted isotonic regression of ``r`` (adjacent equal-reward blocks
may stay separate; merging them would not change any expectation).
"""

from fractions import Fraction
from itertools import combinations


def _check(p, r):
    if len(p) != len(r) or not p:
        raise ValueError("p and r must be nonempty and equally long")
    if any(pi <= 0 for pi in p):
        raise ValueError("bin masses must be positive")
    if sum(p) != 1:
        raise ValueError("bin masses must sum to 1")


def cdf(p):
    out, acc = [], Fraction(0)
    for pi in p:
        acc += pi
        out.append(acc)
    return out


def expected(p, r, n):
    """Expected true reward of best-of-n (exact)."""
    _check(p, r)
    if n < 1:
        raise ValueError("n >= 1")
    total, prev = Fraction(0), Fraction(0)
    for f, ri in zip(cdf(p), r):
        total += ri * (f ** n - prev ** n)
        prev = f
    return total


def diff_expected(p, r, n):
    """E[n+1] - E[n] via the local-alignment decomposition (exact)."""
    _check(p, r)
    if n < 1:
        raise ValueError("n >= 1")
    total = Fraction(0)
    for k, f in enumerate(cdf(p)[:-1]):
        total += (r[k + 1] - r[k]) * f ** n * (1 - f)
    return total


def diff_signs(p, r, n_max):
    """Exact signs of E[n+1]-E[n] for n = 1..n_max-1, integer arithmetic.

    With F[k] = A[k]/W in lowest terms and integer-scaled local alignments
    c[k], sign(E[n+1]-E[n]) = sign(sum_k c[k] * A[k]**n * (W - A[k])).
    Powers are updated iteratively, so signs stay exact (and fast) even
    for n in the thousands, where Fraction powers would explode.
    """
    _check(p, r)
    from math import gcd
    w = 1
    for pi in p:
        w = w * pi.denominator // gcd(w, pi.denominator)
    a = [int(f * w) for f in cdf(p)[:-1]]
    deltas = local_alignments(r)
    scale = 1
    for d in deltas:
        scale = scale * d.denominator // gcd(scale, d.denominator)
    c = [int(d * scale) * (w - ak) for d, ak in zip(deltas, a)]
    powers = list(a)  # A[k]**1
    signs = []
    for _ in range(1, n_max):
        total = sum(ck * pk for ck, pk in zip(c, powers))
        signs.append(1 if total > 0 else -1 if total < 0 else 0)
        powers = [pk * ak for pk, ak in zip(powers, a)]
    return signs


def local_alignments(r):
    return [r[k + 1] - r[k] for k in range(len(r) - 1)]


def tail_alignments(p, r):
    """For each threshold k: E[r | bin > k] - E[r | bin <= k] (exact)."""
    _check(p, r)
    out = []
    for k in range(len(p) - 1):
        lo_p, hi_p = sum(p[:k + 1]), sum(p[k + 1:])
        lo = sum(pi * ri for pi, ri in zip(p[:k + 1], r[:k + 1])) / lo_p
        hi = sum(pi * ri for pi, ri in zip(p[k + 1:], r[k + 1:])) / hi_p
        out.append(hi - lo)
    return out


def sign_changes(values):
    signs = [1 if v > 0 else -1 for v in values if v != 0]
    return sum(1 for a, b in zip(signs, signs[1:]) if a != b)


def curve(p, r, n_max):
    return [expected(p, r, n) for n in range(1, n_max + 1)]


def turning_points(p, r, n_max):
    """Budgets N (1 < N <= n_max) where the curve changes direction.

    Returns (list of turning budgets, compressed sign sequence of diffs).
    A turning budget is the local extremum: diff sign before it differs
    from diff sign after it.
    """
    signs = diff_signs(p, r, n_max)
    compressed, turning = [], []
    last_sign, last_idx = 0, None
    for i, s in enumerate(signs):
        if s == 0:
            continue
        if last_sign and s != last_sign:
            turning.append(last_idx + 2)  # extremum budget (diff index i-1 -> N=i+1)
        if not compressed or compressed[-1] != s:
            compressed.append(s)
        last_sign, last_idx = s, i
    return turning, compressed


def extrema_swings(p, r, n_max):
    """Absolute reward swings between consecutive extrema (incl. endpoints)."""
    turning, _ = turning_points(p, r, n_max)
    points = [1] + turning + [n_max]
    values = [expected(p, r, n) for n in points]
    return points, values, [abs(b - a) for a, b in zip(values, values[1:])]


def pava_blocks(p, r):
    """Weighted isotonic regression blocks: list of (start, end) inclusive.

    Partition whose mass-weighted interval rewards are nondecreasing
    (pool adjacent violators).
    """
    _check(p, r)
    blocks = []  # [start, end, mass, weighted reward sum]
    for i, (pi, ri) in enumerate(zip(p, r)):
        blocks.append([i, i, pi, pi * ri])
        while len(blocks) >= 2:
            a, b = blocks[-2], blocks[-1]
            if a[3] / a[2] <= b[3] / b[2]:
                break
            blocks[-2:] = [[a[0], b[1], a[2] + b[2], a[3] + b[3]]]
    return [(a, b) for a, b, _, _ in blocks]


def pooled(p, r, blocks):
    """Distribution (p', r') induced by pooling bins into interval blocks."""
    _check(p, r)
    pp, rr = [], []
    for a, b in blocks:
        mass = sum(p[a:b + 1])
        pp.append(mass)
        rr.append(sum(pi * ri for pi, ri in zip(p[a:b + 1], r[a:b + 1])) / mass)
    return pp, rr


def all_partitions(m):
    """Every partition of range(m) into consecutive blocks."""
    if m == 1:
        yield [(0, 0)]
        return
    for cuts in range(1 << (m - 1)):
        blocks, start = [], 0
        for k in range(m - 1):
            if cuts & (1 << k):
                blocks.append((start, k))
                start = k + 1
        blocks.append((start, m - 1))
        yield blocks


def uniform_blocks(m, width):
    return [(a, min(a + width - 1, m - 1)) for a in range(0, m, width)]


def top_pool_blocks(m, top):
    """Pool only the top ``top`` bins, keep the rest separate."""
    if top <= 1:
        return [(i, i) for i in range(m)]
    return [(i, i) for i in range(m - top)] + [(m - top, m - 1)]


def optimal_budget(p, r, n_max):
    values = curve(p, r, n_max)
    best = max(values)
    return values.index(best) + 1, best


def refined_atoms(p, r, spread, mode):
    """Within-bin heterogeneity: each bin splits into two half-mass atoms
    with true rewards r[i]-spread[i] and r[i]+spread[i].

    Selection keeps a candidate from the top proxy bin present; the
    tie-break inside that bin is ``random`` (mean r[i]), ``adversarial``
    (a secondary hackable signal picks the worse atom whenever present),
    or ``oracle`` (picks the better atom whenever present).  Returns an
    atom distribution (p', r') ordered by the effective selection key, so
    plain ``expected`` applies.
    """
    _check(p, r)
    if len(spread) != len(p):
        raise ValueError("spread must match p")
    pp, rr = [], []
    for pi, ri, di in zip(p, r, spread):
        low, high = ri - di, ri + di
        if mode == "random":
            pp.append(pi)
            rr.append(ri)
        elif mode == "adversarial":
            # key order inside bin: high atom is selected only if no low
            # atom of this bin is present -> low atom ranks above high.
            pp += [pi / 2, pi / 2]
            rr += [high, low]
        elif mode == "oracle":
            pp += [pi / 2, pi / 2]
            rr += [low, high]
        else:
            raise ValueError(mode)
    return pp, rr
