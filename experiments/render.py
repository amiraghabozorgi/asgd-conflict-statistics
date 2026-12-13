"""Regenerate the experiment plots without retraining."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter

INK = "#14334B"
TEAL = "#006E69"
ORANGE = "#B74318"


def read(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def axes(x: np.ndarray, xlabel: str, ylabel: str):
    """Use actual design points on log2 axes, without synthetic intermediate ticks."""
    fig, ax = plt.subplots(figsize=(5.6, 3.45), layout="constrained")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(x))
    ax.set_xticks(x, [str(int(v)) for v in x])
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.margins(x=0.075, y=0.12)
    ax.grid(axis="y", color="#DAE3E6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#879AA6")
    ax.tick_params(length=0, pad=6)
    return fig, ax


def save(fig, ax, path: Path, loc: str):
    ax.legend(loc=loc, frameon=True, framealpha=1, edgecolor="none", handlelength=1.6, fontsize=11)
    fig.savefig(path, dpi=320, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def render(root: Path) -> None:
    metrics, out = root / "metrics", root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    s, w, runs = (read(metrics / (f + ".csv")) for f in ("summary", "windows", "runs"))
    b, t = s["batch"], w["workers"]
    plt.rcParams.update(
        {
            "font.size": 12,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelpad": 8,
        }
    )
    fig, ax = axes(t, "Independent draws per window, T", "Mean conflicting pairs")
    if min(w["observed"]) > 0:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
    ax.plot(t, w["expected"], lw=2.2, color=TEAL, label="Exact mean")
    ax.errorbar(
        t,
        w["observed"],
        yerr=w["mc_se"],
        fmt="o",
        ms=6,
        color=ORANGE,
        capsize=3,
        label="Simulation ± 1 SE",
    )
    save(fig, ax, out / "windows.png", "upper left")

    fig, ax = axes(b, "Batch size, B", "Retained block writes")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.plot(b, s["predicted"], color=TEAL, lw=2.4, label="Shuffled prediction")
    ax.plot(b, s["retention"], "o", ms=7, color=ORANGE, label="Observed mean")
    save(fig, ax, out / "retention.png", "lower left")

    fig, ax = axes(b, "Batch size, B", "Test RMSE")
    for j, seed in enumerate(np.unique(runs["seed"])):
        mask = runs["seed"] == seed
        ax.plot(
            runs["batch"][mask],
            runs["rmse"][mask],
            lw=1.1,
            color="#91B3BA",
            label="Individual seeds" if j == 0 else None,
        )
    ax.errorbar(
        b,
        s["rmse"],
        yerr=s["rmse_sd"],
        fmt="o-",
        color=INK,
        ecolor=ORANGE,
        capsize=5,
        capthick=1.8,
        lw=1.8,
        label="Mean ± 1 SD",
    )
    save(fig, ax, out / "rmse.png", "upper left")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    render(parser.parse_args().root)
