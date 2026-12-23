import random
import unittest
from fractions import Fraction

from bestofn.core import (
    all_partitions, curve, diff_expected, diff_signs, expected,
    local_alignments, optimal_budget, pava_blocks, pooled, refined_atoms,
    sign_changes, tail_alignments, top_pool_blocks, turning_points,
    uniform_blocks,
)

F = Fraction


def census(seed, count, m_lo=4, m_hi=7):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        m = rng.randint(m_lo, m_hi)
        w = [rng.randint(1, 12) for _ in range(m)]
        out.append(([F(x, sum(w)) for x in w],
                    [F(rng.randint(0, 10)) for _ in range(m)]))
    return out


class TestExpected(unittest.TestCase):
    def test_n1_is_mean(self):
        p, r = [F(1, 2), F(1, 3), F(1, 6)], [F(0), F(6), F(12)]
        self.assertEqual(expected(p, r, 1), F(4))

    def test_aligned_proxy_monotone_to_top(self):
        p, r = [F(1, 2), F(3, 10), F(1, 5)], [F(0), F(5), F(10)]
        vals = curve(p, r, 32)
        self.assertTrue(all(b > a for a, b in zip(vals, vals[1:])))
        self.assertLess(vals[-1], 10)
        self.assertGreater(expected(p, r, 512), F(999, 100))

    def test_diff_decomposition_matches_direct(self):
        for p, r in census(1, 30):
            for n in [1, 2, 5, 17]:
                self.assertEqual(diff_expected(p, r, n),
                                 expected(p, r, n + 1) - expected(p, r, n))

    def test_diff_signs_match_diff_expected(self):
        for p, r in census(2, 20):
            signs = diff_signs(p, r, 40)
            for n, s in enumerate(signs, start=1):
                d = diff_expected(p, r, n)
                self.assertEqual(s, 1 if d > 0 else -1 if d < 0 else 0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            expected([F(1, 2)], [F(1)], 1)
        with self.assertRaises(ValueError):
            expected([F(1)], [F(1)], 0)


class TestTurningPoints(unittest.TestCase):
    def test_oscillating_tail_three_turning_points(self):
        p = [F(1, 2), F(2, 5), F(9, 100), F(9, 1000), F(1, 1000)]
        r = [F(0), F(10), F(0), F(10), F(0)]
        turning, signs = turning_points(p, r, 4000)
        self.assertEqual(turning, [3, 26, 255])
        self.assertEqual(signs, [1, -1, 1, -1])

    def test_local_sign_change_bound_census(self):
        for p, r in census(11, 120):
            turning, _ = turning_points(p, r, 256)
            self.assertLessEqual(len(turning),
                                 sign_changes(local_alignments(r)))

    def test_naive_tail_alignment_is_not_a_bound(self):
        # E[r|above] - E[r|below] sign changes can undercount turning
        # points; the local alignment differences are the right object
        # in this discrete model.
        violations = 0
        for p, r in census(11, 300):
            turning, _ = turning_points(p, r, 256)
            violations += len(turning) > sign_changes(tail_alignments(p, r))
        self.assertGreater(violations, 0)

    def test_sign_changes_without_turning_point(self):
        p = [F(1, 2), F(1, 4), F(1, 8), F(1, 16), F(1, 16)]
        r = [F(0), F(1), F(0), F(1), F(1)]
        self.assertEqual(sign_changes(local_alignments(r)), 2)
        turning, signs = turning_points(p, r, 512)
        self.assertEqual(turning, [])
        self.assertEqual(signs, [1])

    def test_amplitude_scales_swings_not_turning_budgets(self):
        p = [F(1, 2), F(2, 5), F(9, 100), F(9, 1000), F(1, 1000)]
        for a in [F(5), F(1, 10)]:
            r = [5 - a, 5 + a, 5 - a, 5 + a, 5 - a]
            turning, _ = turning_points(p, r, 4000)
            self.assertEqual(turning, [3, 26, 255])


class TestPooling(unittest.TestCase):
    def test_pava_blocks_known(self):
        p = [F(1, 4)] * 4
        r = [F(3), F(1), F(2), F(10)]
        self.assertEqual(pava_blocks(p, r), [(0, 1), (2, 2), (3, 3)])
        pp, rr = pooled(p, r, pava_blocks(p, r))
        self.assertEqual(rr, [F(2), F(2), F(10)])
        self.assertEqual(pp, [F(1, 2), F(1, 4), F(1, 4)])

    def test_pava_identity_when_aligned(self):
        p = [F(1, 2), F(1, 2)]
        r = [F(1), F(2)]
        self.assertEqual(pava_blocks(p, r), [(0, 0), (1, 1)])

    def test_pava_monotone_and_dominates_census(self):
        for p, r in census(22, 80):
            pp, rr = pooled(p, r, pava_blocks(p, r))
            vals, raw = curve(pp, rr, 64), curve(p, r, 64)
            self.assertTrue(all(b >= a for a, b in zip(vals, vals[1:])))
            self.assertTrue(all(a >= b for a, b in zip(vals, raw)))
            self.assertEqual(vals[0], raw[0])

    def test_pava_beats_every_partition_census(self):
        budgets = [1, 2, 3, 5, 8, 16, 32, 64]
        for p, r in census(33, 25, m_lo=5, m_hi=6):
            pp, rr = pooled(p, r, pava_blocks(p, r))
            for blocks in all_partitions(len(p)):
                qp, qr = pooled(p, r, blocks)
                for n in budgets:
                    self.assertGreaterEqual(expected(pp, rr, n),
                                            expected(qp, qr, n))

    def test_naive_pooling_can_sacrifice(self):
        # pooling everything is flat at the mean: below raw best-of-N
        # whenever the top bin beats the mean
        p = [F(1, 2), F(1, 2)]
        r = [F(0), F(10)]
        qp, qr = pooled(p, r, [(0, 1)])
        self.assertLess(expected(qp, qr, 8), expected(p, r, 8))
        self.assertEqual(uniform_blocks(5, 2), [(0, 1), (2, 3), (4, 4)])
        self.assertEqual(top_pool_blocks(4, 2), [(0, 0), (1, 1), (2, 3)])

    def test_all_partitions_count(self):
        self.assertEqual(len(list(all_partitions(5))), 16)
        self.assertEqual(len(list(all_partitions(1))), 1)


class TestTieBreaking(unittest.TestCase):
    def setUp(self):
        self.p = [F(1, 2), F(3, 10), F(1, 5)]
        self.r = [F(0), F(5), F(10)]
        self.spread = [F(0), F(2), F(6)]

    def test_random_tie_break_is_bin_mean(self):
        ap, ar = refined_atoms(self.p, self.r, self.spread, "random")
        self.assertEqual((ap, ar), (self.p, self.r))

    def test_adversarial_tie_break_creates_turning_point(self):
        ap, ar = refined_atoms(self.p, self.r, self.spread, "adversarial")
        turning, signs = turning_points(ap, ar, 512)
        self.assertEqual(turning, [6])
        self.assertEqual(signs, [1, -1])
        self.assertLess(expected(ap, ar, 512), F(41, 10))

    def test_oracle_tie_break_monotone(self):
        ap, ar = refined_atoms(self.p, self.r, self.spread, "oracle")
        turning, signs = turning_points(ap, ar, 512)
        self.assertEqual(turning, [])
        self.assertEqual(signs, [1])
        self.assertGreater(expected(ap, ar, 512), F(159, 10))

    def test_optimal_budget(self):
        p = [F(1, 2), F(2, 5), F(1, 10)]
        r = [F(0), F(10), F(0)]
        n_star, best = optimal_budget(p, r, 64)
        self.assertGreater(best, expected(p, r, 64))
        self.assertLess(n_star, 64)


if __name__ == "__main__":
    unittest.main()
