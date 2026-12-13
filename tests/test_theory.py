"""Small exact checks use raw edge comparisons, independently of degree formulas."""

import unittest
from itertools import combinations, permutations, product

import numpy as np

from conflicts.theory import Graph, sample_counts


def count(window):
    return sum(u == x or i == y for (u, i), (x, y) in combinations(window, 2))


def retained(window):
    return len({u for u, _ in window}) + len({i for _, i in window})


class TheoryTests(unittest.TestCase):
    def setUp(self):
        self.edges = [(0, 0), (0, 0), (0, 1), (2, 1), (4, 3)]
        self.g = Graph.from_edges(np.array(self.edges))

    def test_matching(self):
        g = Graph.from_edges(np.array([(1, 1), (7, 5), (9, 2)]))
        self.assertAlmostEqual(g.pair, 1 / 3)
        self.assertAlmostEqual(g.distinct_pair, 0)
        self.assertAlmostEqual(g.retention(3), 1)
        self.assertEqual(g.moments(1), (0, 0))

    def test_star(self):
        g = Graph.from_edges(np.array([(0, 0), (0, 1), (0, 2)]))
        self.assertEqual(g.moments(4), (6, 0))
        self.assertEqual(g.distinct_pair, 1)
        self.assertAlmostEqual(g.retention(3), 4 / 6)

    def test_singleton(self):
        g = Graph.from_edges(np.array([(0, 1)]))
        self.assertEqual(g.pair, 1)
        self.assertEqual(g.retention(6), 1)
        self.assertEqual(g.occupied(8, replace=True), 2)
        with self.assertRaises(ValueError):
            _ = g.distinct_pair

    def test_duplicate_edges(self):
        self.assertAlmostEqual(self.g.joint_h, 7 / 25)
        self.assertAlmostEqual(
            self.g.pair, np.mean([count(w) for w in product(self.edges, repeat=2)])
        )
        self.assertAlmostEqual(
            self.g.distinct_pair, np.mean([count(w) for w in permutations(self.edges, 2)])
        )

    def test_count_variance_includes_shared_draws(self):
        values = [count(w) for w in product(self.edges, repeat=4)]
        self.assertGreater(self.g.shared_cov, 0)
        np.testing.assert_allclose(self.g.moments(4), [np.mean(values), np.var(values)])

    def test_product_model_with_repeated_observations(self):
        # Three iid uniform draws from a 2 by 2 table, with all collisions allowed.
        universe = list(product(range(2), repeat=2))
        ps = [Graph.from_edges(np.array(w)).pair for w in product(universe, repeat=3)]
        self.assertAlmostEqual(np.mean(ps), 1 / 3 + 2 / 3 * (1 / 2 + 1 / 2 - 1 / 4))

    def test_change_one_row(self):
        base = Graph.from_edges(np.array(self.edges)).pair
        for j, new_edge in product(range(5), product(range(5), repeat=2)):
            other = self.edges.copy()
            other[j] = new_edge
            self.assertLessEqual(abs(base - Graph.from_edges(np.array(other)).pair), 8 / 25 + 1e-14)

    def test_both_occupancy_laws(self):
        for size in range(1, 6):
            wr = [retained(w) for w in product(self.edges, repeat=size)]
            wor = [retained(w) for w in permutations(self.edges, size)]
            self.assertAlmostEqual(self.g.occupied(size, replace=True), np.mean(wr))
            self.assertAlmostEqual(self.g.occupied(size), np.mean(wor))

    def test_tail_weighting(self):
        ratios = [(retained(w[:3]) + retained(w[3:])) / 10 for w in permutations(self.edges)]
        self.assertAlmostEqual(self.g.retention(3), np.mean(ratios))
        self.assertAlmostEqual(self.g.retention(10), 6 / 10)

    def test_simulation(self):
        counts = sample_counts(np.array(self.edges), 5, 20000, np.random.default_rng(42))
        mu, var = self.g.moments(5)
        self.assertLess(abs(counts.mean() - mu), 5 * np.sqrt(var / len(counts)))
        self.assertAlmostEqual(counts.var() / var, 1, delta=0.05)

    def test_invalid(self):
        for edges in (np.empty((0, 2)), np.array([3]), np.array([[-1, 2]]), np.array([[0.5, 1]])):
            with self.assertRaises(ValueError):
                Graph.from_edges(edges)
        for n in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                self.g.moments(n)
        with self.assertRaises(ValueError):
            self.g.occupied(6)
