# MovieLens 100K

The GroupLens Research Project at the University of Minnesota collected [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/). Read the [usage terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) before obtaining it. GroupLens requires acknowledgment, prohibits implying endorsement, and requires separate permission for redistribution and commercial use. This project contains aggregate statistics only.

From the project root, run `python -m experiments.run --download` or save the [official ZIP](https://files.grouplens.org/datasets/movielens/ml-100k.zip) at `data/ml-100k.zip` and run `python -m experiments.run`. For another cache location pass `--archive PATH`. The loader checks SHA-256 on every run, reads two members directly, and rejects unexpected counts, repeated keys or train/test overlap. If verification fails, check the source and download a new copy. No alternate split is substituted.

| Integrity check | Digest |
|---|---|
| [GroupLens MD5](https://files.grouplens.org/datasets/movielens/ml-100k.zip.md5) | `0e33842e24a9c977be4e0107933c0723` |
| SHA-256 measured on that ZIP | `50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229` |

The official `u1.base` partition has 80,000 ratings and `u1.test` has 20,000. Only user ID, movie ID and rating enter the analysis. Maps preserve training order of first appearance. Test-only IDs extend the map for identification. The main fit uses no test ratings or test-only factors. All 943 users occur in training. Each of the 32 unseen movies has one test rating. Warm-only results cover 19,968 ratings.

F. Maxwell Harper and Joseph A. Konstan (2015). [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). *ACM Transactions on Interactive Intelligent Systems*, 5(4), Article 19.
