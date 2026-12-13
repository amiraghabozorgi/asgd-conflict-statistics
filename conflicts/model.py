"""Serial SGD and a deterministic stale-read, last-writer-wins simulator."""

from dataclasses import dataclass

import numpy as np

from .data import Ratings
from .theory import positive


@dataclass(frozen=True)
class Model:
    rank: int = 20
    learning_rate: float = 0.01
    penalty: float = 0.02
    epochs: int = 5
    init_sd: float = 0.1

    def __post_init__(self) -> None:
        positive(self.rank)
        positive(self.epochs)
        if (
            not np.isfinite([self.learning_rate, self.penalty, self.init_sd]).all()
            or self.learning_rate <= 0
            or self.penalty < 0
            or self.init_sd <= 0
        ):
            raise ValueError("Check learning rate, regularization and initialization scale")


@dataclass(frozen=True)
class Fit:
    p: np.ndarray
    q: np.ndarray
    retention: float
    batch_average: float


def _last(ids: np.ndarray) -> np.ndarray:
    """One position per distinct ID, in sorted ID order."""
    return len(ids) - 1 - np.unique(ids[::-1], return_index=True)[1]


def stale_step(
    p: np.ndarray, q: np.ndarray, u: np.ndarray, i: np.ndarray, r: np.ndarray, cfg: Model
) -> int:
    """Apply one ordered window in place. Return the number of surviving writes."""
    # Advanced indexing copies the pre-window values, even for repeated rows.
    x, y = p[u], q[i]
    err = (r - np.sum(x * y, axis=1))[:, None]
    new_p = x + cfg.learning_rate * (err * y - cfg.penalty * x)
    new_q = y + cfg.learning_rate * (err * x - cfg.penalty * y)
    a, b = _last(u), _last(i)
    p[u[a]] = new_p[a]
    q[i[b]] = new_q[b]
    return len(a) + len(b)


def fit(
    train: Ratings,
    cfg: Model,
    batch: int,
    seed: int,
    *,
    legacy_shape: tuple[int, int] | None = None,
) -> Fit:
    """Pair initialization and epoch order across batch sizes for a given seed.

    legacy_shape activates the archival protocol (two generators with the
    same seed, including unused factors for cold IDs) for comparison only.
    """
    positive(batch)
    users, items = train.shape
    if legacy_shape is None:
        init, shuffle = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    else:
        if legacy_shape[0] < users or legacy_shape[1] < items:
            raise ValueError("Legacy shape excludes training IDs")
        users, items = legacy_shape
        init, shuffle = np.random.default_rng(seed), np.random.default_rng(seed)
    p = cfg.init_sd * init.standard_normal((users, cfg.rank))
    q = cfg.init_sd * init.standard_normal((items, cfg.rank))
    order = np.arange(len(train.values))
    kept = windows = 0
    fractions = 0.0
    lr, reg = cfg.learning_rate, cfg.penalty
    with np.errstate(over="raise", invalid="raise"):
        for _ in range(cfg.epochs):
            shuffle.shuffle(order)
            if batch == 1:
                for t in order:
                    u, i = train.users[t], train.items[t]
                    x, y = p[u].copy(), q[i].copy()
                    err = train.values[t] - np.dot(x, y)
                    p[u] = x + lr * (err * y - reg * x)
                    q[i] = y + lr * (err * x - reg * y)
                continue
            for start in range(0, len(order), batch):
                ids = order[start : start + batch]
                k = stale_step(p, q, train.users[ids], train.items[ids], train.values[ids], cfg)
                kept += k
                fractions += k / (2 * len(ids))
                windows += 1
    if not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise FloatingPointError("Nonfinite factors. Check the learning rate.")
    if batch == 1:
        return Fit(p, q, 1.0, 1.0)
    return Fit(p, q, kept / (2 * cfg.epochs * len(order)), fractions / windows)


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Unclipped rating error."""
    if not actual.size or actual.shape != predicted.shape:
        raise ValueError("Expected equally shaped, nonempty arrays")
    delta = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite residuals")
    return float(np.sqrt(np.mean(delta**2)))


def predict(model: Fit, train: Ratings, test: Ratings) -> tuple[np.ndarray, np.ndarray]:
    """Use the training mean whenever either endpoint lacks a training rating."""
    warm = np.isin(test.users, train.users) & np.isin(test.items, train.items)
    values = np.full(len(test.values), train.values.mean(), dtype=float)
    values[warm] = np.sum(model.p[test.users[warm]] * model.q[test.items[warm]], axis=1)
    return values, warm
