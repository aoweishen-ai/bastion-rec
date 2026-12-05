# BASTION and BASTION-Bench

[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Budget-aware adaptive test-time compute for semantic-ID generative recommendation, plus a
model-agnostic benchmark for accuracy under a compute budget.**

This repository is an improved and extended implementation based on the paper

> Aowei Shen and Wenhe Liu. *Budget-Aware Adaptive Test-Time Compute with Hierarchical
> Self-Verification for Semantic ID Generative Recommendation.* Computers 15(11):807, 2026.
> [doi:10.3390/computers15110807](https://doi.org/10.3390/computers15110807)

It contains two things:

1. **BASTION**, the method of the paper. A router predicts, for every request, the NDCG gain of
   each decoding configuration on a finite menu (beam width, number of samples, verification
   depth) and picks the configuration with the largest gain net of a priced latency cost. It
   comes with a hierarchical process verifier over the residual-quantization levels,
   codeword-consistency voting, a listwise terminal verifier, and budget-constrained GRPO
   whose price is set by dual ascent.
2. **BASTION-Bench**, a benchmark that any sequential or generative recommender can use. It
   provides shared, checksummed splits of five public datasets; full-catalogue
   Recall/NDCG/MRR; batch-1 latency at the mean, median and 99th percentile;
   accuracy-versus-latency frontiers and the budget-aligned gain; and paired significance
   tests across users and seeds.

> **Status of this release.** The code here improves on the original code release of the paper:
> it fixes several defects and adds the experiment tooling the release lacked. Where its
> behaviour departs from the text of the paper, the change is listed in
> [docs/differences_from_paper.md](docs/differences_from_paper.md). This version has been
> tested end to end on synthetic data only. It has **not** yet been run on the five benchmarks,
> so the numbers quoted below are the ones reported in the paper, not results of this code.
> [docs/reproducibility.md](docs/reproducibility.md) tracks, table by table, what is
> implemented and what has been re-run.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Benchmark your own model](#benchmark-your-own-model)
- [Train and evaluate BASTION](#train-and-evaluate-bastion)
- [Systems](#systems)
- [Results reported in the paper](#results-reported-in-the-paper)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## Installation

```bash
git clone https://github.com/OWNER/REPO.git && cd REPO
pip install -e .            # numpy + torch only
pip install -e ".[all]"     # + sentence-transformers (paper's text encoder), scipy, matplotlib, pytest
```

Python ≥ 3.10 and PyTorch ≥ 2.1 are required. Everything also runs on CPU.

## Quick start

On a laptop CPU, the following runs the complete protocol on synthetic data in under a
minute: training, evaluation of every system, two baselines, two seeds, and a report.

```bash
bastion-bench benchmark --preset smoke --seeds 2021 2022 --output runs/smoke \
    --max-requests 60 --calibration-requests 60 --sasrec-epochs 5
cat runs/smoke/REPORT.md
pytest -q                   # 43 tests, about 30 s
```

The `smoke` preset shrinks every model so that the run is quick. Its numbers only show that
the pipeline works; they say nothing about the method.

## Benchmark your own model

Start by exporting a dataset's splits. This writes plain files with SHA-256 checksums, so every
framework sees the same users, items and leave-one-out targets:

```bash
bastion-bench prepare --dataset ml-1m --output splits/ml-1m     # see docs/data.md for raw files
```

**Option A: Python.** Any object with a `name` and a `recommend(request, k)` method can be
benchmarked:

```python
from bastion.bench import Recommendation, load_splits, run
from bastion.bench.protocol import as_requests, targets_of

class MyModel:
    name = "my-model"
    def recommend(self, request, k):          # request.user, request.history (item indices)
        return Recommendation(items=my_top_k(request.history, k))

dataset = load_splits("splits/ml-1m")
rows = dataset.test_requests()
result = run(MyModel(), as_requests(rows), targets_of(rows), device="cuda")
print(result.summary())                       # Recall/NDCG/MRR@5,10 and mean/P50/P99 latency
result.save("runs/ml-1m/seed-2021")           # per-request records for significance tests
```

[examples/benchmark_your_model.py](examples/benchmark_your_model.py) is a complete example.

**Option B: a predictions file from any framework.** Write one JSON line per test user and
score it:

```json
{"user": 17, "items": [523, 88, 1024, 7, 61, 300, 12, 9, 45, 2], "latency_ms": 3.1}
```

```bash
bastion-bench score --splits splits/ml-1m --predictions preds.jsonl --name GRU4Rec \
    --output runs/ml-1m/seed-2021
```

**Compare systems across seeds.** Pass one result directory per seed:

```bash
bastion-bench compare --results runs/ml-1m/seed-2021 runs/ml-1m/seed-2022 runs/ml-1m/seed-2023 \
    --reference SASRec --bootstrap 10000 --output runs/ml-1m/comparison
```

This reports, for each system, the paired difference with a two-way (user × seed)
cluster-robust 95% interval, a bias-corrected bootstrap interval, and a paired t-test. The
protocol, file formats and statistics are specified in [docs/benchmark.md](docs/benchmark.md).

## Train and evaluate BASTION

```bash
# 1. data (raw files from the original providers; see docs/data.md)
bastion-bench prepare --dataset amazon-beauty --output splits/amazon-beauty

# 2. train every stage of the pipeline (tokenizer, generator, verifiers, ladder, router, GRPO)
bastion-bench train --splits splits/amazon-beauty --device cuda --output runs/beauty/seed-2021

# 3. measure the menu's latency on *your* hardware (the default costs are the paper's A100 values)
bastion-bench measure-costs --splits splits/amazon-beauty --device cuda \
    --run runs/beauty/seed-2021 --output runs/beauty/menu.json

# 4. evaluate BASTION, its controls and ablations at a latency budget
bastion-bench evaluate --splits splits/amazon-beauty --device cuda --run runs/beauty/seed-2021 \
    --menu runs/beauty/menu.json --budget-ms 14.5 --ablations no-level-verifier no-voting

# 5. accuracy-versus-latency frontiers and budget-aligned gain
bastion-bench frontier --splits splits/amazon-beauty --device cuda --run runs/beauty/seed-2021 \
    --menu runs/beauty/menu.json

# or all of it, over five seeds, with SASRec and Popularity baselines and a report:
bash scripts/reproduce_paper.sh amazon-beauty cuda
```

Any hyperparameter can be changed with `--set section.field=value`, for example
`--set search.voting_mode=off grpo.first_phase_steps=0`. `evaluate`, `frontier` and
`measure-costs` start from the configuration stored with the checkpoint; only `--set` and
`--menu` change it. Defaults are the values in Section 5.4
of the paper. Training at those defaults is expensive (see
[docs/reproducibility.md](docs/reproducibility.md#compute)).

## Systems

| Name | What it is | Generator |
|---|---|---|
| `TIGER`, `TIGER-BS50` | trie-constrained beam search, width 20 / 50 | supervised |
| `TIGER-SC` | 8 stochastic beam searches of width 10, majority vote over identifiers | supervised |
| `TIGER-TV`, `TIGER-TV-B15` | TIGER + terminal listwise verifier and candidate pool | supervised |
| `BASTION` | marginal-utility router over the 12-configuration menu | post-trained |
| `BASTION-U` | the most expensive configuration (a12) for every request (not budget-matched) | post-trained |
| `BASTION-U-iso` | request-independent a6/a8 mixture at BASTION's nominal mean cost | post-trained |
| `BASTION-R` | BASTION's configuration frequencies, assigned at random | post-trained |
| `BASTION-noGRPO` | router after pretraining, no budget-constrained GRPO, same budget | supervised |
| `router-entropy`, `router-difficulty` | BASTION's configuration mix, placed by entropy / by a difficulty classifier | post-trained |
| `ablation:*` | serving-time ablations of Table 10 (`--ablations`) | post-trained |
| `SASRec`, `Popularity` | reference baselines (`bastion-bench baseline`) | – |

## Results reported in the paper

These values are **copied from the paper** (Tables 6–8). They are not outputs of this repository;
see the status note above. NDCG@10, full-catalogue ranking, mean of five seeds:

| System | Amazon-Beauty | Amazon-Games | MovieLens-1M | MovieLens-25M | MicroLens-100K |
|---|---|---|---|---|---|
| TIGER | 0.0369 | 0.0345 | 0.0986 | 0.0687 | 0.0409 |
| TIGER-TV | 0.0397 | 0.0373 | 0.1043 | 0.0733 | 0.0443 |
| LatentR3 | 0.0406 | 0.0379 | 0.1056 | 0.0745 | 0.0450 |
| BASTION-U-iso | 0.0418 | 0.0391 | 0.1078 | 0.0760 | 0.0461 |
| BASTION | 0.0441 | 0.0412 | 0.1116 | 0.0791 | 0.0486 |

On Amazon-Beauty (one A100, batch size 1), the paper reports a mean / P99 latency of
14.6 / 21.6 ms for TIGER and 14.5 / 28.6 ms for BASTION. When you reproduce a table with this
code, please open an issue or pull request with your numbers, configuration and hardware.

## Repository layout

```
bastion/
  bench/         model-agnostic benchmark: protocol, runner, splits, predictions, frontier, stats, report
  baselines/     SASRec and Popularity reference baselines
  data/          dataset loaders (Amazon Reviews 2023, MovieLens, MicroLens) and text encoders
  tokenizer/     RQ-VAE, semantic identifiers, identifier trie
  models/        generator backbone, router, verifiers, matrix factorization
  inference/     menu, constrained decoding (incl. Gumbel-top-k), voting, candidate pool, engine
  training/      the staged pipeline of Table 2 and checkpoint I/O
  evaluation/    BASTION policies, controls, analyses (strata, entropy × utility, prefix retention)
  cli.py         `bastion-bench` command line
docs/            benchmark protocol, data, reproducibility status, differences from the paper
examples/        benchmarking your own model
scripts/         smoke test and the full reproduction script
tests/           unit and end-to-end tests
```

## Citation

If you use the method or the benchmark, please cite the paper:

```bibtex
@article{shen2026bastion,
  title   = {Budget-Aware Adaptive Test-Time Compute with Hierarchical Self-Verification
             for Semantic ID Generative Recommendation},
  author  = {Shen, Aowei and Liu, Wenhe},
  journal = {Computers},
  volume  = {15},
  number  = {11},
  pages   = {807},
  year    = {2026},
  doi     = {10.3390/computers15110807}
}
```

## License

Code: MIT (see [LICENSE](LICENSE)). The datasets are not redistributed and remain under their
providers' licenses.
