"""Exact fixed-graph quantities and Monte Carlo checks for iid windows."""

from dataclasses import dataclass
from math import comb

import numpy as np


def positive(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Expected a positive integer")
    return int(n)


@dataclass(frozen=True)
class Graph:
    m: int
    degrees: tuple[np.ndarray, np.ndarray]
    user_h: float
    item_h: float
    joint_h: float
    pair: float
    shared_cov: float

    @classmethod
    def from_edges(cls, edges: np.ndarray) -> "Graph":
        """Count row occurrences, including duplicate edges and arbitrary ID gaps."""
        if (
            edges.ndim != 2
            or edges.shape[1] != 2
            or len(edges) == 0
            or edges.dtype.kind not in "iu"
            or edges.min() < 0
        ):
            raise ValueError("Expected a nonempty m by 2 array of nonnegative integers")
        m = len(edges)
        pairs, counts = np.unique(edges, axis=0, return_counts=True)
        # Work with unique keys to evaluate g(e) for each possible anchor.
        degrees = []
        matches = -counts.copy()
        for ids in pairs.T:
            _, idx = np.unique(ids, return_inverse=True)
            d = np.zeros(idx.max() + 1, dtype=np.int64)
            np.add.at(d, idx, counts)
            degrees.append(d)
            matches += d[idx]
        du, dv = degrees
        hu, hv, joint = (int(d @ d) for d in (du, dv, counts))
        p = (hu + hv - joint) / (m * m)
        cov = float((counts / m) @ ((matches / m - p) ** 2))
        return cls(m, (du, dv), hu / m**2, hv / m**2, joint / m**2, p, cov)

    @property
    def distinct_pair(self) -> float:
        """Conflict probability for two distinct record indices."""
        if self.m < 2:
            raise ValueError("Need at least two records")
        return (self.m * self.pair - 1) / (self.m - 1)

    def moments(self, workers: int) -> tuple[float, float]:
        """Conditional mean and variance of the iid conflicting-pair count."""
        t = positive(workers)
        mean = comb(t, 2) * self.pair
        return mean, mean * (1 - self.pair) + 6 * comb(t, 3) * self.shared_cov

    def occupied(self, b: int, *, replace: bool = False) -> float:
        """Expected number of distinct blocks touched in one window."""
        b = positive(b)
        if not replace and b > self.m:
            raise ValueError("Cannot sample more records than available")
        if b == 1:
            return 2.0
        d, multiplicities = np.unique(np.concatenate(self.degrees), return_counts=True)
        # Evaluate log P(absent) without subtracting nearly equal log-factorials.
        log_miss = np.full(len(d), -np.inf)
        if replace:
            valid = d < self.m
            log_miss[valid] = b * np.log1p(-d[valid] / self.m)
        else:
            valid = d <= self.m - b
            if not np.any(valid):
                return float(multiplicities.sum())
            log_miss[valid] = 0.0
            for j in range(b):
                log_miss[valid] += np.log1p(-d[valid] / (self.m - j))
        return float(multiplicities @ -np.expm1(log_miss))

    def retention(self, batch: int) -> float:
        """Expected retained writes / attempted writes in a shuffled epoch."""
        full, tail = divmod(self.m, positive(batch))
        total = full * self.occupied(batch) if full else 0.0
        if tail:
            total += self.occupied(tail)
        return total / (2 * self.m)


def sample_counts(
    edges: np.ndarray, workers: int, replicates: int, rng: np.random.Generator
) -> np.ndarray:
    """Direct pair enumeration per independent window, with bounded memory."""
    t = positive(workers)
    counts = np.zeros(positive(replicates), dtype=np.int64)
    for start in range(0, len(counts), 4096):
        chunk = counts[start : start + 4096]
        draws = rng.integers(len(edges), size=(t, len(chunk)))
        u, v = edges[:, 0][draws], edges[:, 1][draws]
        for j in range(1, t):
            chunk += ((u[:j] == u[j]) | (v[:j] == v[j])).sum(axis=0)
    return counts
