# Conflict Statistics for Asynchronous SGD in Sparse Matrix Factorization

**Mohammad Reza Ostadazim and Amirmohammad Aghabozorgi**  
Probabilistic Analysis in High Dimensions, Sharif University of Technology  
Course project

[Article](paper/paper.pdf) · [Beamer slides](presentation/presentation.pdf) · [Experiment settings](experiments/config.json) · [Results](results/metrics/summary.csv)

The [seven-page article](paper/paper.tex) and [21-slide presentation](presentation/presentation.tex) use the original course templates and cover dates. The December 2026 revision adds the conflict-count variance, a proof of the concentration bound, and a comparison of shuffled and independent sampling. Both reports use the five-seed results below. The article also explains how they relate to the [original single-seed experiment](results/metrics/legacy.csv).

One rating changes two vectors, one for a user and one for a movie. A popular movie can draw many competing writes even in a sparse matrix. How often do updates share a vector? How many proposed writes survive if each vector keeps only its last update?

On MovieLens 100K, two independent training draws share a vector with probability **0.003778**. In a shuffled batch experiment with up to 512 ratings per batch, the model predicts **67.853%** retention and the observed mean is **67.854%**. The implementation simulates contention serially. It measures no parallel speedup.

## From pair conflicts to retained writes

For $m$ rating records, let $d_u$ and $d_i$ count user and movie occurrences, and let $c_{ui}$ count copies of a pair. With independent uniform draws from the fixed training list $\Omega$, inclusion–exclusion gives

$$
p=\sum_u(d_u/m)^2+\sum_i(d_i/m)^2-\sum_{u,i}(c_{ui}/m)^2,
\qquad \mathbb{E}[C_T\mid\Omega]=\binom{T}{2}p.
$$

The first two sums are Herfindahl indices. The last equals $1/m$ for unique pairs. The count $C_T$ includes all conflicting pairs among $T$ draws. Indicators sharing a draw can be dependent. The [implementation](conflicts/theory.py) accounts for this dependence when computing the count variance and Monte Carlo standard errors.

For the independent-endpoint model in the slides, two fresh population draws have conflict probability $A+D-AD$, where $A$ and $D$ are the user and item match probabilities. The joint term $AD$ corrects for matching both endpoints. Resampling a list of $m$ such records gives expected conflict probability $1/m+(1-1/m)(A+D-AD)$.

A shuffled epoch uses distinct record indices. Two positions conflict with probability $(mp-1)/(m-1)$ for $m>1$. A block of degree $d$ appears in a batch of size $b$ with probability

$$
1-\frac{\binom{m-d}{b}}{\binom{m}{b}}.
$$

Summing over blocks gives the expected number of surviving writes under the last-writer-wins rule. We count the shorter final batch at its actual size and divide total surviving writes by total attempted writes.

## MovieLens 100K

The [official split](data/README.md) contains 80,000 training ratings and 20,000 test ratings. Training covers 943 users and 1,650 movies. In 100,000 independent windows per size, the simulated mean at $T=64$ was 7.627 conflicting pairs, compared with 7.616 predicted and a Monte Carlo standard error of 0.0091. [All six window sizes](results/metrics/windows.csv) include the estimated probability of at least one conflict.

For training, each batch reads one snapshot. For each user and movie vector, the final proposal in batch order wins. We used rank 20, a learning rate of 0.01, a per-rating penalty of 0.02, and five epochs. Seeds 0 through 4 pair the initial factors and shuffle order across batch sizes. At $B=1$ the algorithm reduces to sequential SGD.

| Batch size | Predicted retention | Mean retention | Test RMSE, mean ± SD | Mean paired RMSE increase |
|---:|---:|---:|---:|---:|
| 1 | 1.00000 | 1.00000 | 1.01523 ± 0.00130 | 0.00000 |
| 16 | 0.98607 | 0.98596 | 1.01575 ± 0.00122 | 0.00052 |
| 64 | 0.94406 | 0.94390 | 1.01793 ± 0.00126 | 0.00270 |
| 512 | 0.67853 | 0.67854 | 1.04231 ± 0.00093 | 0.02707 |

<img src="results/figures/retention.png" width="48%" alt="Mean retention closely follows shuffled occupancy, falling to 0.679 at batch size 512"> <img src="results/figures/rmse.png" width="48%" alt="Five paired runs show higher test error at batch size 512">

RMSE uses unclipped predictions and the training mean for the 32 ratings of unseen movies. The constant training-mean baseline scores 1.15368. SD describes variation across seeds on this split. Paired differences use unrounded errors. [Per-seed results](results/metrics/runs.csv) also report warm-only RMSE.

The largest batch retained fewer writes and had higher RMSE in all five pairs against sequential SGD. This design changes staleness and write loss together. It cannot separate their effects or establish convergence or throughput. A controlled follow-up could sum all proposals from each snapshot and compare that rule with overwriting.

## Reproduce the study

Use Python 3.12 from the project root. Create a virtual environment, install the pinned direct dependencies and run the offline tests.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Review the [dataset terms](data/README.md) before downloading. The first command below fetches and verifies the official archive if missing. The second regenerates the three experiment figures from saved metrics.

```sh
python -m experiments.run --download
python -m experiments.render
```

With the archive cached, omit `--download` for a network-free run. To try other settings without changing the reference results, copy `experiments/config.json` to `trial.json`, edit the copy and run

```sh
python -m experiments.run --config trial.json --output trial/metrics
python -m experiments.render --root trial
```

To build both documents, install XeLaTeX, BibTeX, latexmk, Beamer, PGF/TikZ, Portuguese Babel support for the course template (TeX Live’s `texlive-lang-portuguese`) and the standard LaTeX extra packages. Run `make docs` from the repository root. The sources use the plots in `results/figures/`. The command writes `build/paper/paper.pdf` and `build/presentation/presentation.pdf` and leaves the published PDFs untouched. `make reproduce` runs the tests, downloads missing data, retrains, plots the results and builds both documents.

The reference run used CPython 3.12.16 on Linux with NumPy 2.3.5 and Matplotlib 3.10.8. Compare numerical values at the displayed precision. Platform and font differences can affect the final digits and rendering.

## Repository guide

| Path | Contents |
|---|---|
| [conflicts](conflicts/) | Verified split loader, graph statistics, sequential and stale-update training |
| [experiments](experiments/) | Configuration, paired study and figure generation |
| [tests](tests/) | Exact small graphs, numerical checks, update semantics and saved-result checks |
| [results](results/) | [Graph and settings](results/metrics/graph.json), CSV files and plots |
| [paper](paper/) and [presentation](presentation/) | Revised article and slides in the course templates, with sources and compiled PDFs |

The [archival comparison](results/metrics/legacy.csv) reproduces the February values using the reconstructed seed-zero protocol. It includes untrained cold factors, equal weighting of batch fractions and a with-replacement reference. The main results use separate random streams for initialization and shuffling, a training-mean fallback and the exact shuffled occupancy calculation.

## Citation and references

Cite both authors using [CITATION.cff](CITATION.cff). This is a joint university course project. No reuse license has been granted in this package. MovieLens remains subject to [GroupLens terms](data/README.md).

The [article](paper/paper.pdf) includes its bibliography. The [Beamer bibliography](presentation/refs.bib) is available separately. We acknowledge the GroupLens Research Project at the University of Minnesota and [Harper and Konstan (2015)](https://doi.org/10.1145/2827872) for MovieLens.
