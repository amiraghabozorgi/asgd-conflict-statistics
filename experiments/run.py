"""Generate aggregate, per-seed and archival results from the official split."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from conflicts.data import SHA256, load
from conflicts.model import Model, fit, predict, rmse
from conflicts.theory import Graph, positive, sample_counts


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], graph: Graph) -> list[dict]:
    """Match differences to the sequential run with the same seed."""
    base = {r["seed"]: r["rmse"] for r in rows if r["batch"] == 1}
    output = []
    for b in sorted({r["batch"] for r in rows}):
        group = [r for r in rows if r["batch"] == b]
        result = {"batch": b, "predicted": graph.retention(b)}
        for key in ("retention", "rmse", "warm_rmse", "delta"):
            values = [r["rmse"] - base[r["seed"]] if key == "delta" else r[key] for r in group]
            result[key] = mean(values)
            result[key + "_sd"] = stdev(values)
        output.append(result)
    return output


def run(settings: dict, archive: Path, output: Path, download: bool = False) -> None:
    """Run the paired study and a separate seed-zero historical comparison."""
    cfg = Model(**settings["model"])
    seeds, batches = settings["seeds"], sorted(settings["batch_sizes"])
    workers, n = settings["workers"], positive(settings["replicates"])
    if (
        len(seeds) < 2
        or len(set(seeds)) != len(seeds)
        or any(type(s) is not int or s < 0 for s in seeds)
    ):
        raise ValueError("Use at least two unique, nonnegative integer seeds")
    if 1 not in batches or not workers:
        raise ValueError("Include batch size 1 and at least one window size")
    for group in (workers, batches):
        for value in group:
            positive(value)
        if len(set(group)) != len(group):
            raise ValueError("Window and batch sizes must be unique and positive")
    if type(settings["simulation_seed"]) is not int or settings["simulation_seed"] < 0:
        raise ValueError("Use a nonnegative integer for the simulation seed")
    train, test = load(archive, download)
    edges = train.edges
    graph = Graph.from_edges(edges)
    shape = tuple(map(max, train.shape, test.shape))
    cold = ~np.isin(test.items, train.items) | ~np.isin(test.users, train.users)
    users, items = train.shape
    stats = {
        "sha256": SHA256,
        "settings": settings,
        "train": graph.m,
        "test": len(test.values),
        "users": users,
        "items": items,
        "full_users": shape[0],
        "full_items": shape[1],
        "cold_ratings": int(cold.sum()),
        "train_mean": float(train.values.mean()),
        "mean_rmse": rmse(test.values, np.full(len(test.values), train.values.mean())),
        "user_h": graph.user_h,
        "item_h": graph.item_h,
        "joint_h": graph.joint_h,
        "pair": graph.pair,
        "distinct_pair": graph.distinct_pair,
        "uniform": 1 / users + 1 / items - 1 / (users * items),
        "shared_cov": graph.shared_cov,
    }
    counts = []
    for t in sorted(workers):
        rng = np.random.default_rng([settings["simulation_seed"], t])
        samples = sample_counts(edges, t, n, rng)
        mu, var = graph.moments(t)
        counts.append(
            {
                "workers": t,
                "expected": mu,
                "observed": float(samples.mean()),
                "variance": var,
                "observed_variance": float(samples.var()),
                "mc_se": float(np.sqrt(var / n)),
                "any_bound": min(1.0, mu),
                "any_observed": float((samples > 0).mean()),
            }
        )
    rows = []
    for seed in seeds:
        for b in batches:
            fitted = fit(train, cfg, b, seed)
            predictions, warm = predict(fitted, train, test)
            rows.append(
                {
                    "seed": seed,
                    "batch": b,
                    "retention": fitted.retention,
                    "rmse": rmse(test.values, predictions),
                    "warm_rmse": rmse(test.values[warm], predictions[warm]),
                }
            )
            print(rows[-1], flush=True)

    # Reconstruct the old ID allocation, cold predictions and equal batch weighting.
    history = []
    for b in batches:
        old = fit(train, cfg, b, 0, legacy_shape=shape)
        raw = np.sum(old.p[test.users] * old.q[test.items], axis=1)
        history.append(
            {
                "batch": b,
                "seed": 0,
                "batch_average": old.batch_average,
                "weighted": old.retention,
                "iid_full_batch": graph.occupied(b, replace=True) / (2 * b),
                "raw_rmse": rmse(test.values, raw),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "graph.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    for name, results in (
        ("windows", counts),
        ("runs", rows),
        ("summary", summarize(rows, graph)),
        ("legacy", history),
    ):
        save_csv(output / (name + ".csv"), results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/config.json"))
    parser.add_argument("--archive", type=Path, default=Path("data/ml-100k.zip"))
    parser.add_argument("--output", type=Path, default=Path("results/metrics"))
    parser.add_argument("--download", action="store_true", help="Fetch missing GroupLens archive")
    args = parser.parse_args()
    run(
        json.loads(args.config.read_text(encoding="utf-8")),
        args.archive,
        args.output,
        args.download,
    )
