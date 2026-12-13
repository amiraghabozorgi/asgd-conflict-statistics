"""Offline checks for the reference experiment and its figures."""

import csv
import json
import unittest
from math import comb, sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from experiments.render import render

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"


def rows(name):
    with (METRICS / f"{name}.csv").open(encoding="utf-8") as file:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]


class ReferenceTests(unittest.TestCase):
    def test_graph_and_windows(self):
        graph = json.loads((METRICS / "graph.json").read_text())
        self.assertEqual(
            graph["settings"], json.loads((ROOT / "experiments/config.json").read_text())
        )
        self.assertEqual(graph["joint_h"], 1 / graph["train"])
        self.assertAlmostEqual(graph["pair"], graph["user_h"] + graph["item_h"] - graph["joint_h"])
        self.assertEqual([r["workers"] for r in rows("windows")], graph["settings"]["workers"])
        for row in rows("windows"):
            self.assertAlmostEqual(row["expected"], comb(int(row["workers"]), 2) * graph["pair"])
            self.assertAlmostEqual(
                row["mc_se"], sqrt(row["variance"] / graph["settings"]["replicates"])
            )
            self.assertLess(abs(row["expected"] - row["observed"]), 5 * row["mc_se"])

    def test_aggregate_metrics(self):
        runs = rows("runs")
        summary = rows("summary")
        self.assertEqual(len(runs), 20)
        self.assertEqual([r["batch"] for r in summary], [1, 16, 64, 512])
        for r in summary:
            group = [x for x in runs if x["batch"] == r["batch"]]
            self.assertEqual(sorted(x["seed"] for x in group), list(range(5)))
            for key in ("rmse", "retention", "warm_rmse"):
                values = [x[key] for x in group]
                self.assertAlmostEqual(r[key], mean(values))
                self.assertAlmostEqual(r[key + "_sd"], stdev(values))
            self.assertLess(abs(r["predicted"] - r["retention"]), 0.001)

    def test_archived_values(self):
        self.assertEqual(
            [round(x["raw_rmse"], 4) for x in rows("legacy")], [1.0155, 1.0165, 1.0189, 1.0451]
        )
        self.assertEqual(
            [round(x["batch_average"], 4) for x in rows("legacy")], [1.0, 0.9860, 0.9440, 0.6797]
        )

    def test_regeneration(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "metrics").mkdir()
            for source in METRICS.glob("*.csv"):
                (out / "metrics" / source.name).write_bytes(source.read_bytes())
            render(out)
            for image in (out / "figures").glob("*.png"):
                self.assertEqual(image.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(
                {p.name for p in (out / "figures").glob("*.png")},
                {"retention.png", "rmse.png", "windows.png"},
            )
