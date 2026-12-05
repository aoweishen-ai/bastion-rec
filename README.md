<div align="center">

# BASTION

### Spend decoding compute where it pays off.

**Budget-aware adaptive test-time compute for semantic-ID generative recommendation,**<br>
**plus BASTION-Bench, a model-agnostic benchmark for recommendation under a latency budget.**

[![Paper](https://img.shields.io/badge/paper-Computers%2015%2811%29%3A807-b31b1b.svg)](https://doi.org/10.3390/computers15110807)
[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[Paper](https://doi.org/10.3390/computers15110807) ·
[Quick start](#quick-start) ·
[Benchmark your model](#benchmark-your-own-model) ·
[Protocol](docs/benchmark.md) ·
[Reproducibility](docs/reproducibility.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/paper_frontier_dark.png">
  <img alt="Accuracy versus mean latency on Amazon-Beauty as reported in Table 9 of the paper. BASTION's frontier lies above TIGER, TIGER-SC, TIGER-TV and LatentR3 at every budget; at 14.5 ms it reaches NDCG@10 0.0441 against 0.0369 for TIGER at 14.6 ms." src="docs/assets/paper_frontier_light.png" width="760">
</picture>

<sub>Operating points reported in the paper (Table 9; data in <a href="docs/paper_results.md">docs/paper_results.md</a>). See <a href="#project-status">Project status</a>.</sub>

</div>

---

## Why BASTION?

Semantic-ID generative recommenders (TIGER and its successors) decode every request with the
same beam width. Requests are not alike, though. A user with fifty consistent interactions is
served almost perfectly by a narrow beam. A cold-start, drifting or long-tail user needs a much
wider search. A fixed beam wastes compute on the first kind of user and starves the second.

BASTION treats inference compute as a budget to be allocated. For every request, a lightweight
router predicts **how much NDCG each decoding configuration would add** over the cheapest one,
prices that against the configuration's latency, and spends compute only where the predicted
gain is worth its cost. The search operators it routes between are built for the structure of
semantic identifiers.

**What the paper reports**

- **+5.7% to +8.7% NDCG@10** over the strongest baseline on five benchmarks, at a mean latency
  no higher than a beam-20 TIGER decoder.
- **+19.5% NDCG@10 over TIGER on Amazon-Beauty at the same mean latency** (14.5 ms vs 14.6 ms;
  the median and P99 are 0.9 ms and 7.0 ms higher). TIGER does not reach that accuracy at any
  beam width up to 200.
- **Above every baseline frontier at every evaluated budget**, on all three datasets whose
  frontiers were measured.
- **About half of the gain comes from where the compute goes.** A random policy with exactly
  the same configuration mix recovers only 10.3 of the 19.5 points.
- **Compute follows need.** Cold-start users receive 3.1× the initial beam width of
  long-history users, and gain +40.3% NDCG@10 over TIGER.

> [!NOTE]
> These are the paper's numbers. This release has been verified end to end on synthetic data and
> has not yet been re-run on the five benchmarks. See [Project status](#project-status).

## Highlights

| | |
|---|---|
| **Marginal-utility routing** | The router regresses the *gain* of each configuration over the cheapest one, not a difficulty score, and selects with the Lagrangian rule `argmax û(x,a) − λ·C(a)`, which is optimal on a finite menu when the gains are known (Proposition 2). |
| **Search operators native to semantic IDs** | A process verifier scores prefixes at every RQ-VAE level; codeword-consistency voting recombines samples position by position and projects onto the identifier trie, so only valid items come out; a listwise verifier that is not factorized along code levels reranks the pool; a geometrically contracting beam decodes 48% fewer codewords at equal initial width (66 instead of 128 at B = 32). |
| **A budget in milliseconds** | Budget-constrained GRPO prices compute with a Lagrange multiplier updated by dual ascent. At serving time, a price calibrator sets the price for any feasible mean-latency target without retraining. |
| **A benchmark anyone can use** | Shared checksummed splits, full-catalogue metrics, batch-1 latency (mean / P50 / P99), frontiers and budget-aligned gain. Connect a model through a single method, or bring a JSONL file of predictions from any framework. |
| **Statistics done properly** | Paired t-tests, two-way (user × seed) cluster-robust confidence intervals and bias-corrected bootstrap intervals, built into the report. |
| **Batteries included** | 12 systems and controls, 7 serving-time ablations, SASRec and Popularity baselines, loaders for 5 public datasets, 43 tests (including statistical tests that the stochastic beam samples exactly), CI on every push. |

## How it works

```mermaid
flowchart LR
    H["User history"] --> E["Encoder"]
    E --> R{"Marginal-utility router<br/>argmax û(x,a) − λ·C(a)"}
    R -->|"easy request<br/>B = 5"| S
    R -->|"hard request<br/>B = 48, S = 8, ν = 2"| S
    S["Constrained beam over RQ levels<br/>width B·γ^(l−1), level verifiers prune prefixes"] --> P["Candidate pool"]
    R -.->|"S > 1"| V["Codeword-consistency voting<br/>projected onto the trie"]
    V --> P
    P --> T["Listwise terminal verifier"]
    T --> K["Top-K items"]
```

Training follows the staged schedule of the paper: RQ-VAE tokenizer → supervised generator →
verifiers → compute ladder → router → budget-constrained GRPO (reward = NDCG − λ·cost, with λ
set by dual ascent) → verifier refresh → GRPO. One command runs all of it:
`bastion-bench train`.

## BASTION-Bench at a glance

| | A common shortcut | BASTION-Bench |
|---|---|---|
| **Ranking** | 100 sampled negatives | full catalogue, no negative sampling |
| **Splits** | re-derived in every codebase | exported once, SHA-256 checksummed, framework-independent |
| **Cost** | omitted, or FLOPs only | batch-1 latency at mean / P50 / P99, plus tokens and GFLOPs |
| **Comparison under a budget** | one operating point per method | accuracy-versus-latency frontiers and the budget-aligned gain |
| **Significance** | none, or a t-test over users only | paired t-test, two-way clustered CI, bootstrap CI |
| **Integration** | port the model into one framework | implement one method, or submit a predictions file |

## Quick start

```bash
git clone https://github.com/OWNER/REPO.git && cd REPO
pip install -e ".[all]"        # or `pip install -e .` for numpy + torch only

# Full protocol on synthetic data in under a minute on a laptop CPU:
# training, 12 systems, SASRec + Popularity, two seeds, significance tests, report.
bastion-bench benchmark --preset smoke --seeds 2021 2022 --output runs/smoke \
    --max-requests 60 --calibration-requests 60 --sasrec-epochs 5
cat runs/smoke/REPORT.md

pytest -q                      # 43 tests, about 30 s
```

The `smoke` preset shrinks every model so the run is quick. Its numbers only show that the
pipeline works; they say nothing about the method.

## Benchmark your own model

Export a dataset once (raw files: [docs/data.md](docs/data.md)):

```bash
bastion-bench prepare --dataset ml-1m --output splits/ml-1m
```

**Option A: Python.** Anything with a `name` and a `recommend(request, k)` method can be benchmarked:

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
result.save("runs/ml-1m/seed-2021")
```

**Option B: a predictions file from any framework.** One JSON line per test user:

```json
{"user": 17, "items": [523, 88, 1024, 7, 61, 300, 12, 9, 45, 2], "latency_ms": 3.1}
```

```bash
bastion-bench score --splits splits/ml-1m --predictions preds.jsonl --name GRU4Rec \
    --output runs/ml-1m/seed-2021
```

**Compare across seeds**, with paired, clustered and bootstrap statistics:

```bash
bastion-bench compare --results runs/ml-1m/seed-2021 runs/ml-1m/seed-2022 runs/ml-1m/seed-2023 \
    --reference SASRec --bootstrap 10000 --output runs/ml-1m/comparison
```

A complete example is in [examples/benchmark_your_model.py](examples/benchmark_your_model.py);
[docs/benchmark.md](docs/benchmark.md) specifies the protocol, file formats and statistics.

## Train and evaluate BASTION

```bash
bastion-bench prepare       --dataset amazon-beauty --output splits/amazon-beauty
bastion-bench train         --splits splits/amazon-beauty --device cuda --output runs/beauty/seed-2021
bastion-bench measure-costs --splits splits/amazon-beauty --device cuda --run runs/beauty/seed-2021 \
                            --output runs/beauty/menu.json        # menu latency on *your* hardware
bastion-bench evaluate      --splits splits/amazon-beauty --device cuda --run runs/beauty/seed-2021 \
                            --menu runs/beauty/menu.json --budget-ms 14.5 \
                            --ablations no-level-verifier no-voting
bastion-bench frontier      --splits splits/amazon-beauty --device cuda --run runs/beauty/seed-2021 \
                            --menu runs/beauty/menu.json

bash scripts/reproduce_paper.sh amazon-beauty cuda               # everything, five seeds
```

Every hyperparameter defaults to Section 5.4 of the paper and can be changed with
`--set section.field=value` (for example `--set search.voting_mode=off`). `evaluate`, `frontier`
and `measure-costs` start from the configuration stored with the checkpoint; only `--set` and
`--menu` change it. Training at the paper's defaults is expensive; see
[docs/reproducibility.md](docs/reproducibility.md#compute) for how to scale it down.

## Systems included

| Name | What it is | Generator |
|---|---|---|
| `TIGER`, `TIGER-BS50` | trie-constrained beam search, width 20 / 50 | supervised |
| `TIGER-SC` | 8 stochastic beam searches of width 10, majority vote over identifiers | supervised |
| `TIGER-TV`, `TIGER-TV-B15` | TIGER + listwise terminal verifier and candidate pool | supervised |
| `BASTION` | marginal-utility router over the 12-configuration menu | post-trained |
| `BASTION-U` | the most expensive configuration for every request (not budget-matched) | post-trained |
| `BASTION-U-iso` | request-independent mixture at BASTION's nominal mean cost | post-trained |
| `BASTION-R` | BASTION's configuration frequencies, assigned at random | post-trained |
| `BASTION-noGRPO` | pretrained router without budget-constrained GRPO, same budget | supervised |
| `router-entropy`, `router-difficulty` | BASTION's compute mix, placed by entropy / by predicted difficulty | post-trained |
| `ablation:*` | serving-time ablations of Table 10 | post-trained |
| `SASRec`, `Popularity` | reference baselines | – |

## Project status

This repository is an improved and extended implementation of the paper, released by its
authors. Compared with the code originally supplied with the article, it fixes 18 defects, each
with a regression test, and adds the benchmark and the experiment tooling. Where its behaviour
departs from the text of the paper, the change is recorded in
[docs/differences_from_paper.md](docs/differences_from_paper.md).

All numbers on this page come from the paper; [docs/paper_results.md](docs/paper_results.md)
collects them. This release has been verified end to end on synthetic data, and the full
five-dataset protocol has not yet been re-run with it. Progress is tracked table by table in
[docs/reproducibility.md](docs/reproducibility.md). Reproduction reports are very welcome; use
the *Reproduction report* issue template.

## Repository layout

```
bastion/
  bench/        model-agnostic benchmark: protocol, runner, splits, predictions, frontier, stats, report
  baselines/    SASRec and Popularity
  data/         loaders for Amazon Reviews 2023, MovieLens and MicroLens; text encoders
  tokenizer/    RQ-VAE, semantic identifiers, identifier trie
  models/       generator, router, verifiers, matrix factorization
  inference/    menu, constrained decoding (incl. Gumbel-top-k), voting, candidate pool, engine
  training/     the staged pipeline and checkpoint I/O
  evaluation/   policies, controls, analyses (strata, entropy × utility, prefix retention)
  cli.py        the `bastion-bench` command line
docs/           protocol, data, paper results, reproducibility, differences from the paper
examples/       benchmarking your own model
scripts/        smoke test and full reproduction script
tests/          unit, statistical and end-to-end tests
```

## Contributing

Reproduction reports, new baselines and fixes are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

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

Code: MIT ([LICENSE](LICENSE)). The datasets are not redistributed and remain under their
providers' licenses.
