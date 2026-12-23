"""Eight exact tables for bestofn-lab.  Run: python3 -m benchmarks.bench"""

import random
from collections import Counter
from fractions import Fraction

from bestofn.core import (
    all_partitions, curve, diff_expected, expected, extrema_swings,
    local_alignments, optimal_budget, pava_blocks, pooled, refined_atoms,
    sign_changes, tail_alignments, top_pool_blocks, turning_points,
    uniform_blocks,
)

F = Fraction
BUDGETS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]


def census(seed, count, m_lo=4, m_hi=7):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        m = rng.randint(m_lo, m_hi)
        w = [rng.randint(1, 12) for _ in range(m)]
        p = [F(x, sum(w)) for x in w]
        r = [F(rng.randint(0, 10)) for _ in range(m)]
        out.append((p, r))
    return out


def table1():
    print("== 1. Oscillating tail: turning points live at geometric budgets ==")
    p = [F(1, 2), F(2, 5), F(9, 100), F(9, 1000), F(1, 1000)]
    r = [F(0), F(10), F(0), F(10), F(0)]
    turning, signs = turning_points(p, r, 4000)
    print("p =", [str(x) for x in p], " r =", [str(x) for x in r])
    print("local alignment signs:", [1 if d > 0 else -1 for d in local_alignments(r)],
          " sign changes:", sign_changes(local_alignments(r)))
    for n in [1, 2, 3, 4, 6, 10, 20, 30, 50, 100, 200, 400, 1000, 4000]:
        print(f"  N={n:5d}  E={float(expected(p, r, n)):.4f}")
    print("turning budgets (N<=4000):", turning, " diff sign sequence:", signs)
    pts, vals, swings = extrema_swings(p, r, 4000)
    print("extrema budgets:", pts, " values:", [round(float(v), 4) for v in vals],
          " swings:", [round(float(s), 4) for s in swings])


def table2():
    print("\n== 2. Census: turning points vs alignment sign changes ==")
    data = census(11, 300)
    tp_counts, violations_local, violations_tail = Counter(), 0, 0
    tight_local = gap_local = gap_tail = 0
    for p, r in data:
        turning, _ = turning_points(p, r, 256)
        tp = len(turning)
        tp_counts[tp] += 1
        sc_local = sign_changes(local_alignments(r))
        sc_tail = sign_changes(tail_alignments(p, r))
        violations_local += tp > sc_local
        violations_tail += tp > sc_tail
        tight_local += tp == sc_local
        gap_local += sc_local - tp
        gap_tail += sc_tail - tp
    print("instances:", len(data), " turning-point histogram:", dict(sorted(tp_counts.items())))
    print(f"bound violations: local-alignment {violations_local}, tail-alignment {violations_tail}")
    print(f"local bound tight in {tight_local}/{len(data)}; mean slack local "
          f"{gap_local/len(data):.3f}, tail {gap_tail/len(data):.3f}")


def table3():
    print("\n== 3. PAVA pooling: monotone and dominates raw best-of-N ==")
    data = census(22, 200)
    nonmono = dominated = equal_n1 = 0
    min_gain_by_n = {}
    gain_sum = {n: F(0) for n in [2, 4, 8, 16, 64, 128]}
    gain_pos = {n: 0 for n in gain_sum}
    pooled_better_somewhere = 0
    for p, r in data:
        pp, rr = pooled(p, r, pava_blocks(p, r))
        vals = curve(pp, rr, 128)
        nonmono += any(b < a for a, b in zip(vals, vals[1:]))
        raw = curve(p, r, 128)
        dominated += any(a < b for a, b in zip(vals, raw))
        equal_n1 += vals[0] == raw[0]
        pooled_better_somewhere += any(a > b for a, b in zip(vals, raw))
        for n in [2, 4, 8, 16, 64, 128]:
            gain = vals[n - 1] - raw[n - 1]
            if n not in min_gain_by_n or gain < min_gain_by_n[n]:
                min_gain_by_n[n] = gain
            gain_sum[n] += gain
            gain_pos[n] += gain > 0
    print(f"instances {len(data)}: pooled curve nonmonotone {nonmono}, "
          f"pooled below raw at some N<=128: {dominated}, "
          f"E[1] equal {equal_n1}/{len(data)}, strictly better somewhere "
          f"{pooled_better_somewhere}/{len(data)}")
    print("minimum pooled-minus-raw gain by N:",
          {n: round(float(g), 6) for n, g in min_gain_by_n.items()})
    print("mean gain by N:", {n: round(float(g / len(data)), 4) for n, g in gain_sum.items()},
          " strictly positive count:", gain_pos)


def table4():
    print("\n== 4. Oracle: PAVA vs every interval pooling, all budgets at once ==")
    data = census(33, 80, m_lo=5, m_hi=6)
    beaten = ties = 0
    worst_margin = None
    best_single_budget_gap = F(0)
    for p, r in data:
        pp, rr = pooled(p, r, pava_blocks(p, r))
        pava_vals = {n: expected(pp, rr, n) for n in BUDGETS}
        for blocks in all_partitions(len(p)):
            qp, qr = pooled(p, r, blocks)
            for n in BUDGETS:
                margin = pava_vals[n] - expected(qp, qr, n)
                if margin < 0:
                    beaten += 1
                if worst_margin is None or margin < worst_margin:
                    worst_margin = margin
            # oracle tuned per budget: how much could the best partition
            # for that single N beat PAVA? (tracked over all partitions)
        for n in BUDGETS:
            best = max(expected(*pooled(p, r, b), n) for b in all_partitions(len(p)))
            best_single_budget_gap = max(best_single_budget_gap, best - pava_vals[n])
    print(f"instances {len(data)}, budgets {BUDGETS}")
    print(f"(partition, budget) pairs where some pooling beats PAVA: {beaten}; "
          f"worst PAVA margin {float(worst_margin):.6f}")
    print(f"max over instances/budgets of (best per-budget pooling - PAVA): "
          f"{float(best_single_budget_gap):.6f}")


def table5():
    print("\n== 5. Naive pooling sacrifices performance; PAVA does not ==")
    data = census(44, 200)
    schemes = {
        "pairs (width 2)": lambda m: uniform_blocks(m, 2),
        "width 3": lambda m: uniform_blocks(m, 3),
        "pool top half": lambda m: top_pool_blocks(m, max(2, m // 2)),
        "pool everything": lambda m: [(0, m - 1)],
        "PAVA": None,
    }
    for name, fn in schemes.items():
        below_raw = nonmono = 0
        worst_loss = F(0)
        total_loss_16 = F(0)
        for p, r in data:
            blocks = pava_blocks(p, r) if fn is None else fn(len(p))
            qp, qr = pooled(p, r, blocks)
            vals = curve(qp, qr, 64)
            raw = curve(p, r, 64)
            below_raw += any(a < b for a, b in zip(vals, raw))
            nonmono += any(b < a for a, b in zip(vals, vals[1:]))
            worst_loss = max(worst_loss, max(b - a for a, b in zip(vals, raw)))
            total_loss_16 += vals[15] - raw[15]
        print(f"{name:18s} below raw somewhere {below_raw:3d}/{len(data)}  "
              f"nonmonotone {nonmono:3d}  worst loss vs raw {float(worst_loss):.4f}  "
              f"mean gain at N=16 {float(total_loss_16/len(data)):+.4f}")


def table6():
    print("\n== 6. Sign changes are not significance: amplitude and delay ==")
    print("-- shrinking oscillation amplitude (table 1 family, r = 5 +/- a) --")
    p = [F(1, 2), F(2, 5), F(9, 100), F(9, 1000), F(1, 1000)]
    for a in [F(5), F(1), F(1, 10), F(1, 100)]:
        r = [5 - a, 5 + a, 5 - a, 5 + a, 5 - a]
        turning, signs = turning_points(p, r, 4000)
        _, _, swings = extrema_swings(p, r, 4000)
        print(f"  a={float(a):.2f} turning={turning} signs={signs} "
              f"swings={[round(float(s), 6) for s in swings]}")
    print("-- sign changes without any turning point (r = 0, 1, 1-eps, 1, 1) --")
    p = [F(1, 2), F(1, 4), F(1, 8), F(1, 16), F(1, 16)]
    for eps in [F(1), F(1, 10)]:
        r = [F(0), F(1), 1 - eps, F(1), F(1)]
        turning, signs = turning_points(p, r, 512)
        print(f"  eps={float(eps):.2f} local sign changes="
              f"{sign_changes(local_alignments(r))} turning={turning} signs={signs}")
    print("-- shrinking the bad top bin (r = 0, 5, 10, 0), top mass delta --")
    for delta in [F(1, 10), F(1, 100), F(1, 1000), F(1, 10000)]:
        p = [F(1, 2), F(3, 10), F(1, 5) - delta, delta]
        r = [F(0), F(5), F(10), F(0)]
        # float scan for the peak budget (exact turning search is O(N) big ints)
        pf = [float(x) for x in p]
        rf = [float(x) for x in r]
        def ef(n):
            total, prev, acc = 0.0, 0.0, 0.0
            for pi, ri in zip(pf, rf):
                acc += pi
                total += ri * (acc ** n - prev ** n)
                prev = acc
            return total
        peak_n = max(range(1, 200001), key=ef)
        print(f"  delta={float(delta):.4f} peak near N={peak_n} E_peak={ef(peak_n):.4f} "
              f"E[16]={ef(16):.4f} E[10^6]={ef(10**6):.4f}")


def table7():
    print("\n== 7. Pooling from estimated rewards: estimation error breaks it ==")
    rng = random.Random(55)
    for noise in [F(1, 4), F(1, 2), F(1), F(2)]:
        nonmono_true = below_raw = below_true_pava = trials = 0
        for p, r in census(66, 150):
            r_hat = [ri + F(rng.randint(-4, 4), 4) * noise for ri in r]
            blocks = pava_blocks(p, r_hat)
            qp, qr_true = pooled(p, r, blocks)
            vals = curve(qp, qr_true, 64)
            raw = curve(p, r, 64)
            tp, tr = pooled(p, r, pava_blocks(p, r))
            true_vals = curve(tp, tr, 64)
            trials += 1
            nonmono_true += any(b < a for a, b in zip(vals, vals[1:]))
            below_raw += any(a < b for a, b in zip(vals, raw))
            below_true_pava += any(a < b for a, b in zip(vals, true_vals))
        print(f"noise scale {float(noise):.2f}: pooled-on-estimate curve nonmonotone "
              f"{nonmono_true}/{trials}, below raw somewhere {below_raw}/{trials}, "
              f"below true-PAVA somewhere {below_true_pava}/{trials}")


def table8():
    print("\n== 8. Finite optimum, huge-N regret, and within-bin tie-breaking ==")
    data = census(77, 200)
    opt_hist = Counter()
    regret = []
    interior = top_not_max = 0
    for p, r in data:
        # float scan for the census optimum/regret (exact tables above);
        # values are O(10) so float error is far below printed precision
        pf = [float(x) for x in p]
        rf = [float(x) for x in r]
        def ef(n, pf=pf, rf=rf):
            total, prev, acc = 0.0, 0.0, 0.0
            for pi, ri in zip(pf, rf):
                acc += pi
                total += ri * (acc ** n - prev ** n)
                prev = acc
            return total
        # optimum over exact turning peaks + endpoints (float plateau
        # would otherwise report a spurious early argmax)
        turning, _ = turning_points(p, r, 512)
        cand = [1] + turning + [512]
        n_star = max(cand, key=ef)
        vals = [ef(n_star)]
        opt_hist["1" if n_star == 1 else "2-8" if n_star <= 8 else
                 "9-64" if n_star <= 64 else "65-512"] += 1
        interior += n_star < 512
        top_not_max += r[-1] < max(r)
        regret.append(max(vals) - ef(4096))
    regret.sort()
    print("optimal budget histogram (N<=512, float scan):", dict(opt_hist),
          f" optimum before N=512 {interior}/{len(data)}, "
          f"top bin not the best bin {top_not_max}/{len(data)}")
    print(f"regret of N=4096 vs best N<=512: median {regret[len(regret)//2]:.4f}, "
          f"p90 {regret[int(len(regret)*0.9)]:.4f}, max {regret[-1]:.4f}; "
          f"regret > 0.5 in {sum(1 for x in regret if x > 0.5)}/{len(regret)}, "
          f"regret <= 0 (still improving) in {sum(1 for x in regret if x <= 0)}/{len(regret)}")
    # within-bin heterogeneity on an already-aligned proxy
    p = [F(1, 2), F(3, 10), F(1, 5)]
    r = [F(0), F(5), F(10)]
    spread = [F(0), F(2), F(6)]
    for mode in ["random", "adversarial", "oracle"]:
        ap, ar = refined_atoms(p, r, spread, mode)
        vals = [expected(ap, ar, n) for n in [1, 2, 4, 8, 16, 64, 512]]
        turning, signs = turning_points(ap, ar, 512)
        print(f"tie-break {mode:12s} E at N=1,2,4,8,16,64,512: "
              f"{[round(float(v), 4) for v in vals]} turning={turning} signs={signs}")


if __name__ == "__main__":
    table1(); table2(); table3(); table4()
    table5(); table6(); table7(); table8()
