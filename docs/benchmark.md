# BASTION-Bench: protocol and formats

BASTION-Bench evaluates next-item recommenders under the protocol of Section 5 of the paper. It
is independent of the BASTION model: anything that returns a ranked list per request can be
evaluated, either in-process through a Python interface or offline from a predictions file.

## 1. Data and splits

| Dataset | Preset | Source files (see [data.md](data.md)) | History cap |
|---|---|---|---|
| Amazon-Beauty | `amazon-beauty` | Amazon Reviews 2023, Beauty_and_Personal_Care | 20 |
| Amazon-Games | `amazon-games` | Amazon Reviews 2023, Video_Games | 20 |
| MovieLens-1M | `ml-1m` | `ratings.dat`, `movies.dat` | 50 |
| MovieLens-25M | `ml-25m` | `ratings.csv`, `movies.csv`; ratings ≥ 4.0 | 50 |
| MicroLens-100K | `microlens-100k` | `MicroLens-100k_pairs.csv`, `MicroLens-100k_title_en.csv` | 20 |
| any Amazon 2023 category | `amazon:<Category>` | `<Category>.jsonl(.gz)`, `meta_<Category>.jsonl(.gz)` | 20 |

Preprocessing: iterative five-core filter on users and items; each user's interactions are
sorted by timestamp. The last interaction is the test target, the second to last the
validation target, and the rest is the training sequence. Users with fewer than three
interactions after filtering are dropped.

Requests:

- validation request of user *u*: history = `train[u]`, target = `valid[u]`;
- test request: history = `train[u] + [valid[u]]`, target = `test[u]`;
- histories are truncated to the most recent *cap* items.

`bastion-bench prepare` writes these splits as plain files with SHA-256 checksums:

```
manifest.json   format version, preprocessing parameters, statistics, checksums
items.tsv       item_index  original_item_id  item_text
users.tsv       user_index  original_user_id
train.jsonl     {"user": u, "history": [item_index, ...]}
valid.tsv       user_index  target_item_index
test.tsv        user_index  target_item_index
```

`bastion.bench.load_splits(directory)` verifies the checksums and rebuilds the dataset object.
Every command accepts `--splits directory` in place of `--dataset`.

## 2. Metrics

Each test request has a single held-out target, so the metrics depend only on its rank *r* in
the returned list (*r* = ∞ if absent):

- Recall@K = 1[r ≤ K]
- NDCG@K = 1[r ≤ K] / log₂(1 + r)
- MRR@K = 1[r ≤ K] / r

These are computed over the **full catalogue**, with no negative sampling and no filtering of
previously consumed items, for K ∈ {5, 10}, and averaged over requests. A system must return
K distinct items; duplicates are an error.

## 3. Cost

`bastion.bench.run` times every `recommend` call at batch size 1. It runs a warm-up first and
synchronizes the accelerator before and after each call. It reports the mean, median (P50) and
99th-percentile latency. Adaptive systems should be compared on all three: a policy can meet a
mean budget while having a heavier tail. Any numeric metadata a system returns in
`Recommendation.info` (decoded tokens, beam width, verifier calls, chosen configuration, …) is
averaged into the summary as `mean_<key>`.

Latency depends on hardware and implementation, so only numbers measured on the same machine
should be compared. Each report includes an environment block.

## 4. Frontiers and the budget-aligned gain

A frontier is the set of (mean latency, NDCG@10) operating points that a method reaches by
sweeping its compute knob. `bastion.bench.frontier` provides:

- `pareto_front(points)`, the non-dominated points;
- `interpolate(points, cost)`, linear interpolation between a method's adjacent operating
  points, with no extrapolation outside its measured range;
- `budget_aligned_gain(ours, references, cost)` = Q_ours(C) − max_ref Q_ref(C), the BAG of
  Section 5.3, against the upper envelope of the reference frontiers.

## 5. Significance

Systems are compared on the same requests, so the tests are paired. With δ<sub>u,s</sub> the
metric difference for user *u* under seed *s*:

- **paired t-test**: two-sided, of the seed-averaged differences δ̄<sub>u</sub> over users;
- **clustered interval**: the standard error of the mean of δ is cluster-robust in two
  dimensions, users and seeds (Cameron, Gelbach and Miller, 2011), with G/(G−1)
  corrections. The interval uses the normal critical value by default; `--small-sample` uses
  Student-t with (number of seeds − 1) degrees of freedom, which is more conservative with five
  seeds;
- **bootstrap interval**: bias-corrected percentile bootstrap of δ̄<sub>u</sub> over users
  (`--bootstrap 10000`).

Report intervals, not only p-values: with thousands of users, very small differences become
"significant".

## 6. Adding a system

**In Python**:

```python
from bastion.bench import Recommendation, run

class MyModel:
    name = "my-model"
    def recommend(self, request, k):
        # request.user: int, request.history: tuple of item indices (oldest first)
        return Recommendation(items=[...], info={"tokens": 42})   # info is optional
```

`bastion.bench.FunctionRecommender(name, f)` wraps a plain function `f(history, k)`.

**From another framework**: produce one JSON line per test user and run `bastion-bench score`.

```json
{"user": 17, "items": [523, 88, 1024, 7, 61, 300, 12, 9, 45, 2], "latency_ms": 3.1}
```

Users and items are indices from `users.tsv` / `items.tsv` (`--id-space index`, the default) or
the original identifiers (`--id-space original`). `latency_ms` is optional. Missing users are
an error unless `--allow-missing` is given, in which case they count as misses.

## 7. Result files

`RunResult.save(directory)` writes `<system>.jsonl`. The first line is a header with the system
name, cutoffs and metadata. Every following line is one request:

```json
{"user": 17, "target": 523, "rank": 1, "history_length": 12,
 "recall@5": 1.0, "ndcg@5": 1.0, "mrr@5": 1.0, "recall@10": 1.0, "ndcg@10": 1.0, "mrr@10": 1.0,
 "latency_ms": 3.1, "info": {"config": 7, "tokens": 66}}
```

`bastion-bench compare --results <dir per seed> ...` reads these files directly.
