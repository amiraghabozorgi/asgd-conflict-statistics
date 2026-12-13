"""Read only the two official rating files from a verified GroupLens archive."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"


@dataclass(frozen=True)
class Ratings:
    """Parallel arrays with nonnegative, zero-based indices."""

    users: NDArray[np.int64]
    items: NDArray[np.int64]
    values: NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.values.ndim != 1 or not self.values.size or not np.isfinite(self.values).all():
            raise ValueError("Ratings must be a nonempty finite vector")
        for ids in (self.users, self.items):
            if ids.shape != self.values.shape or ids.dtype.kind not in "iu" or np.any(ids < 0):
                raise ValueError("Expected matching, nonnegative integer ID arrays")

    @property
    def edges(self) -> NDArray[np.int64]:
        return np.column_stack((self.users, self.items))

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.users.max()) + 1, int(self.items.max()) + 1


def acquire(path: Path, download: bool = False) -> Path:
    """Check cached bytes too. Never silently replace a different archive."""
    if path.exists():
        content = path.read_bytes()
    elif download:
        with urlopen(URL, timeout=60) as response:
            content = response.read(6_000_000)
    else:
        raise FileNotFoundError(f"Missing {path}. See data/README.md or use --download")
    if sha256(content).hexdigest() != SHA256:
        raise ValueError("MovieLens checksum mismatch. Check the source before retrying.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path


def map_split(train: np.ndarray, test: np.ndarray) -> tuple[Ratings, Ratings]:
    """Assign indices by first occurrence, with training IDs first.

    Test-only IDs extend the map but never enter the training array.
    """
    for rows in (train, test):
        if (
            rows.ndim != 2
            or rows.shape[1] != 3
            or not len(rows)
            or rows.dtype.kind not in "iu"
            or rows.min() < 1
            or rows[:, 2].max() > 5
        ):
            raise ValueError("Expected positive integer IDs and ratings in 1..5")
    rows = np.concatenate((train, test))
    if len(np.unique(rows[:, :2], axis=0)) != len(rows):
        raise ValueError("Repeated user/movie key within or across splits")
    ids = []
    for col in rows[:, :2].T:
        mapping: dict[int, int] = {}
        ids.append(np.array([mapping.setdefault(int(x), len(mapping)) for x in col]))
    values = rows[:, 2].astype(float)
    n = len(train)
    return (
        Ratings(ids[0][:n], ids[1][:n], values[:n]),
        Ratings(ids[0][n:], ids[1][n:], values[n:]),
    )


def load(path: Path, download: bool = False) -> tuple[Ratings, Ratings]:
    """Require the official u1 partition. No random split fallback."""
    with ZipFile(acquire(path, download)) as archive:
        parts = []
        for name, count in (("u1.base", 80000), ("u1.test", 20000)):
            with archive.open("ml-100k/" + name) as f:
                rows = np.loadtxt(f, dtype=np.int64)
            if rows.shape != (count, 4):
                raise ValueError(f"Unexpected shape for {name}")
            parts.append(rows[:, :3])
    return map_split(*parts)
