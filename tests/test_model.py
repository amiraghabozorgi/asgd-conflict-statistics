"""Protocol and numerical checks that require no dataset or network."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from conflicts.data import Ratings, acquire, map_split
from conflicts.model import Fit, Model, fit, predict, rmse, stale_step
from conflicts.theory import Graph
from experiments.run import summarize


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.train = np.array([[42, 4, 2], [42, 7, 3], [3, 7, 4]])
        self.test = np.array([[3, 4, 1], [41, 7, 2], [42, 8, 3]])
        self.a, self.b = map_split(self.train, self.test)

    def test_first_seen_and_cold(self):
        self.assertEqual(self.a.shape, (2, 2))
        np.testing.assert_array_equal(self.b.edges, [[1, 0], [2, 1], [0, 2]])
        model = Fit(np.array([[2.0], [1.0]]), np.array([[4.0], [5.0]]), 1, 1)
        values, warm = predict(model, self.a, self.b)
        np.testing.assert_array_equal(warm, [True, False, False])
        np.testing.assert_allclose(values, [4, 3, 3])

    def test_no_test_rating_leakage(self):
        other = self.test.copy()
        other[:, 2] = 5
        a, b = map_split(self.train, other)
        model = fit(a, Model(), 2, 15)
        np.testing.assert_array_equal(predict(model, a, b)[0], predict(model, self.a, self.b)[0])

    def test_reject_overlap_and_bad_ratings(self):
        for rows in (self.train, np.array([[1, 1, 6]]), np.array([[3, 2, 0]])):
            with self.assertRaises(ValueError):
                map_split(self.train, rows)
        with self.assertRaises(ValueError):
            Ratings(np.array([0]), np.array([0]), np.array([float("nan")]))

    def test_archive_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ratings.zip"
            with self.assertRaises(FileNotFoundError):
                acquire(path)
            path.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                acquire(path, download=True)
            self.assertEqual(path.read_bytes(), b"corrupt")

    def test_snapshot_and_independent_last_writers(self):
        cfg = Model(rank=1, learning_rate=0.1, penalty=0.2)
        p, q = np.array([[1.0], [2.0]]), np.array([[3.0], [4.0]])
        # Residuals are -1, -1, -4. The middle edge wins only user 0.
        kept = stale_step(p, q, self.a.users, self.a.items, self.a.values, cfg)
        self.assertEqual(kept, 4)
        np.testing.assert_allclose(p[:, 0], [0.58, 0.36])
        np.testing.assert_allclose(q[:, 0], [2.84, 3.12])

    def test_sequential_matches_singleton_snapshots(self):
        cfg = Model(rank=3, epochs=3)
        model = fit(self.a, cfg, 1, 7)
        init, order_rng = map(np.random.default_rng, np.random.SeedSequence(7).spawn(2))
        p, q = [cfg.init_sd * init.standard_normal((2, 3)) for _ in range(2)]
        order = np.arange(3)
        for _ in range(3):
            order_rng.shuffle(order)
            for t in order:
                stale_step(p, q, self.a.users[[t]], self.a.items[[t]], self.a.values[[t]], cfg)
        np.testing.assert_allclose(model.p, p)
        np.testing.assert_allclose(model.q, q)
        self.assertEqual(model.retention, 1)

    def test_all_rows_in_one_batch(self):
        for batch in (3, 8):
            model = fit(self.a, Model(), batch, 3)
            self.assertAlmostEqual(model.retention, 4 / 6)
            np.testing.assert_array_equal(model.p, fit(self.a, Model(), batch, 3).p)

    def test_error_and_config(self):
        self.assertEqual(rmse(np.array([1.0, 5.0]), np.array([2.0, 6.0])), 1)
        with self.assertRaises(ValueError):
            rmse(np.array([]), np.array([]))
        for kwargs in ({"learning_rate": 0}, {"penalty": -1}, {"rank": 0}, {"epochs": 0}):
            with self.assertRaises(ValueError):
                Model(**kwargs)

    def test_paired_summary(self):
        rows = [
            {"seed": s, "batch": b, "rmse": s + b, "warm_rmse": 1, "retention": 1}
            for s, b in ((1, 1), (2, 1), (2, 3), (1, 3))
        ]
        summary = summarize(rows, Graph.from_edges(self.a.edges))
        self.assertEqual(summary[1]["delta"], 2)
        self.assertEqual(summary[1]["delta_sd"], 0)
