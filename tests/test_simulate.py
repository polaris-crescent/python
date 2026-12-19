"""自检：模拟器与统计量的正确性。"""
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulate import (chi2_sf, draw_round, gammq, p_at_least_one_in_first_k, p_max_equals,
                      p_min_equals, p_none_in_first_k, Simulation, total_subsets)
from strategy import (evaluate_strategies, simulate_deferred, simulate_retry_allowed,
                      theory_retry_allowed)


class TestDraw(unittest.TestCase):
    def test_round_returns_prizes_distinct_positions(self):
        rng = random.Random(1)
        for _ in range(200):
            positions = draw_round(rng)
            self.assertEqual(len(positions), 5)
            self.assertEqual(len(set(positions)), 5)
            self.assertTrue(all(1 <= p <= 50 for p in positions))
            self.assertEqual(positions, sorted(positions))

    def test_same_seed_reproducible(self):
        a = Simulation(rounds=50, seed=7).run()
        b = Simulation(rounds=50, seed=7).run()
        self.assertEqual(a.positions, b.positions)

    def test_different_seed_differs(self):
        a = Simulation(rounds=50, seed=1).run()
        b = Simulation(rounds=50, seed=2).run()
        self.assertNotEqual(a.positions, b.positions)


class TestStatistics(unittest.TestCase):
    def test_chi2_sf_known_values(self):
        self.assertAlmostEqual(chi2_sf(3.841459, 1), 0.05, places=4)
        self.assertAlmostEqual(chi2_sf(0.0, 5), 1.0, places=6)
        self.assertAlmostEqual(gammq(1.0, 1.0), math.exp(-1.0), places=6)

    def test_theory_distributions_sum_to_one(self):
        total_min = sum(p_min_equals(m) for m in range(1, 47))
        total_max = sum(p_max_equals(m) for m in range(5, 51))
        self.assertAlmostEqual(total_min, 1.0, places=9)
        self.assertAlmostEqual(total_max, 1.0, places=9)

    def test_p_none_in_first_k(self):
        self.assertAlmostEqual(p_none_in_first_k(0), 1.0, places=12)
        self.assertGreater(p_at_least_one_in_first_k(45), 0.999999)
        self.assertGreater(p_at_least_one_in_first_k(1), 0.09)
        self.assertLess(p_at_least_one_in_first_k(1), 0.11)

    def test_total_subsets(self):
        self.assertEqual(total_subsets(50, 5), 2118760)


class TestEmpirical(unittest.TestCase):
    def test_seat_win_rate_close_to_ten_percent(self):
        sim = Simulation(rounds=4000, seed=99).run()
        counts = sim.seat_counts()
        self.assertEqual(len(counts), 50)
        for count in counts:
            self.assertGreater(count / 4000, 0.06)
            self.assertLess(count / 4000, 0.14)
        mean_rate = sum(counts) / (50 * 4000)
        self.assertAlmostEqual(mean_rate, 0.1, places=2)

    def test_positions_cover_whole_class(self):
        sim = Simulation(rounds=100, seed=5).run()
        self.assertEqual(len(sim.first_positions()), 100)
        self.assertEqual(len(sim.last_positions()), 100)
        self.assertTrue(all(1 <= p <= 50 for p in sim.last_positions()))


class TestStrategies(unittest.TestCase):
    def test_deferred_immediate_is_ten_percent(self):
        rng = random.Random(3)
        wins = sum(1 for _ in range(20000) if simulate_deferred(rng, lambda s: True))
        self.assertAlmostEqual(wins / 20000, 0.1, places=2)

    def test_wait_strategy_still_ten_percent(self):
        rng = random.Random(4)
        wins = sum(1 for _ in range(20000)
                   if simulate_deferred(rng, lambda s: s.blanks_seen >= 3))
        self.assertAlmostEqual(wins / 20000, 0.1, places=2)

    def test_retry_allowed_first_position_always_wins(self):
        rng = random.Random(6)
        self.assertTrue(all(simulate_retry_allowed(rng, 1) for _ in range(50)))

    def test_retry_allowed_matches_theory(self):
        rng = random.Random(8)
        rounds = 20000
        for position in (1, 10, 30, 50):
            wins = sum(1 for _ in range(rounds) if simulate_retry_allowed(rng, position))
            rate = wins / rounds
            theory = theory_retry_allowed(position)
            se = math.sqrt(max(rate * (1 - rate), 1e-9) / rounds)
            self.assertLess(abs(rate - theory), 3.5 * se + 1e-9,
                            "位置 %d：模拟 %.4f vs 理论 %.4f" % (position, rate, theory))


if __name__ == "__main__":
    unittest.main()
