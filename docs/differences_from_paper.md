# Differences from the paper and from the original code release

The published article cannot be changed, so this page records every way in which this
repository departs from it. Section A covers defects of the original code release that this
version fixes; each fix has a regression test. Section B covers deliberate departures from the
text of the paper. Section C lists what the paper reports but this repository does not
implement.

## A. Defects of the original code release

| # | Defect | Consequence | Fix | Test |
|---|---|---|---|---|
| A1 | `.gitignore` contained `data/`, which also matched the package `bastion/data/` | a clone from GitHub would have no dataset loaders and would not import | patterns anchored to the repository root (`/data/`, `/runs/`) | – |
| A2 | `Config.from_dict` left nested sections as plain dicts (`from __future__ import annotations` turns field types into strings) | `--config file.json` produced a broken configuration | types resolved with `typing.get_type_hints`; unknown fields rejected | `test_config.py::test_json_round_trip_rebuilds_dataclasses` |
| A3 | The compute ladder was collected **before** the verifiers were fitted | utilities of configurations with ν ≥ 1 were measured with randomly initialized verifiers (in a check on synthetic data, about 9% of those ladder cells changed once the verifiers were trained) | ladder collected after verifier fitting (see B1) | `test_pipeline.py::test_stage_order_fits_verifiers_before_the_ladder` |
| A4 | GRPO computed old log-probabilities in eval mode and new ones in train mode | dropout noise moved the importance ratio away from 1 with no policy update (on synthetic data, 5% of tokens fell outside the clip range at the first step) | dropout disabled for the policy-gradient step | `test_pipeline.py::test_grpo_ratio_is_one_on_policy` |
| A5 | "Stochastic beam search" added fresh Gumbel noise at every level to unperturbed parent scores | not the Gumbel-top-k sampler of Kool et al. (2019) that Section 4.6 describes; e.g. the top candidate's distribution is biased after pruning (0.555 instead of 0.5 in the test case) | truncated-Gumbel conditioning on the parent's perturbed score | `test_decoding.py::test_stochastic_beam_top1_is_exact_after_pruning` |
| A6 | RQ-VAE codebooks initialized by k-means on the first 256 items with 256 codewords | one centroid per item, so level-1 residuals were zero and the level-2/3 codebooks started as identical zero vectors | k-means on a random sample of `kmeans_init_size` (8192) items (see B2) | `test_tokenizer.py::test_codebook_initialization_is_not_degenerate` |
| A7 | Disambiguation codes assigned as `index % Kd` | more than 64 items in one semantic cluster silently produced duplicate identifiers, making items unreachable | explicit check; codebook grows (with a warning) or tokenization fails; the trie rejects duplicates | `test_tokenizer.py::test_disambiguation_overflow_is_never_silent` |
| A8 | Any failure to load Sentence-T5 silently switched to a hashing text encoder | results could be produced on different item features without notice | encoder chosen explicitly (`data.text_encoder`); failure is an error unless `allow_encoder_fallback` | – |
| A9 | `amazon-beauty` loaded the `All_Beauty` category | Section 5.1 names *Beauty and Personal Care*; All_Beauty has 701.5K ratings in total, fewer than the 1,051,283 interactions Table 3 reports after filtering | `amazon-beauty` loads `Beauty_and_Personal_Care`; `amazon-all-beauty` and `amazon:<Category>` remain available; `.jsonl.gz` files are read directly | `test_config.py::test_dataset_presets_follow_the_paper` |
| A10 | `train.py` saved a checkpoint that nothing could load, without the RQ-VAE codebooks the level verifier needs; `evaluate.py` retrained from scratch | evaluation could not be separated from training | complete checkpoint and `load_system` | `test_pipeline.py::test_checkpoint_round_trip_reproduces_rankings` |
| A11 | The TIGER baselines decoded with the **post-GRPO** BASTION generator; TIGER-SC used BASTION's own codeword voting | baselines were not the systems Section 5.2 describes | Group B baselines use the supervised generator and stage-3 verifiers; TIGER-SC runs 8 stochastic beams of width 10 with majority voting over complete identifiers | `test_pipeline.py::test_all_policies_return_valid_lists` |
| A12 | Every timed request computed router features (an extra decoder step for the first-level entropy), including fixed baselines | baselines were charged for BASTION's routing overhead | features computed only for policies that use them; latency measured with warm-up and accelerator synchronization | – |
| A13 | Prefix retention was measured on the final pool for every level | retention at levels 1–3 was underestimated | measured on the hypotheses kept at each level; the pool for the last level | `test_pipeline.py::test_prefix_retention_uses_level_beams` |
| A14 | The GRPO importance ratio used every pool member, including voted projections and trie backfill, and omitted the ancestral samples | the likelihood was evaluated on identifiers that were not sampled from the policy | trajectory = stochastic-beam identifiers + ancestral samples (Section 4.6) | `test_pipeline.py::test_rollout_trajectory_excludes_deterministic_entries` |
| A15 | The router's policy-gradient term back-propagated into the generator encoder | an undocumented coupling of the two objectives | router features detached (`grpo.detach_router_features`, default on) | – |
| A16 | BASTION-U-iso used hard-coded weights 0.55/0.45 | not budget-matched for other budgets or hardware | a6/a8 weights solved so the nominal mean cost equals BASTION's | – |
| A17 | Each dual update routed the whole validation split | slow; the paper does not require it | a random subset of 4096 validation requests (`grpo.dual_holdout_size`) | – |
| A18 | Verifier training data: Monte Carlo rollouts issued one batch-1 decoder call per rollout per level | about 90 decoder calls per training request | rollouts of a level batched: about 10 calls per request | – |

## B. Deliberate departures from the text of the paper

| # | Paper | This repository | Why |
|---|---|---|---|
| B1 | Table 2 lists the compute ladder (stage 2) before verifier fitting (stage 3) | stages run 0, 1, 3, 2, 4, 5, 6, 7 | the ladder must decode configurations that use the verifiers (A3) |
| B2 | k-means initialization "from the first training batch" | from a random sample of 8192 items | A6; set `tokenizer.kmeans_init_size=256` to restore the stated behaviour |
| B3 | K<sub>d</sub> = 64 "is sufficient" | K<sub>d</sub> grows to the next power of two if a catalogue needs it | A7 |
| B4 | KL penalty against a "frozen reference model" | the supervised generator is the reference in both GRPO phases | standard practice; the original code used the policy at the start of each phase |
| B5 | Menu costs measured on one A100 (Table 5) | Table 5 values are the defaults; `measure-costs` re-measures them on the local machine | the router prices, and the dual variable targets, these costs |
| B6 | Each budget of the frontier re-runs dual ascent | `evaluate --budget-ms` and `frontier` choose the price at serving time by bisection on validation requests | Proposition 2: for fixed utility predictions the price alone sets the operating point; retraining per budget remains possible with `train --budget-ms` |
| B7 | Ablations of Table 10 re-tune each variant to the same mean latency | `--ablations` switches components off at serving time with the same router and price (same nominal cost); measured latency is reported. Training-time variants: `train --set search.voting_mode=off` etc. | cheap and transparent; the router is not retrained for the serving-time variants |
| B8 | "router → entropy threshold" and "router → difficulty classifier" are not specified in detail | both spend BASTION's realized configuration mix and assign it by quantiles of entropy or of predicted difficulty (P[a1 misses the target]) | same compute mix by construction, so only placement differs |
| B9 | "Approximately 13M parameters" | the stated hyperparameters (d = 128, 4 + 4 layers, 6 heads × 64, FFN 1024) give 4.67M parameters | the stated hyperparameters are kept |
| B10 | Level verifiers fitted "over prefixes sampled from the beams" | per-level beam hypotheses of a ν = 0 decode of width 48 (the original code used prefixes of the final pool only) | follows the text |
| B11 | SASRec run as published | re-implementation with full-softmax cross-entropy and validation early stopping | a self-contained reference; any published implementation can be scored with `bastion-bench score` |

## C. Not implemented here

- Group A baselines other than SASRec: GRU4Rec, BERT4Rec, S³-Rec, UniSRec, VQ-Rec, LC-Rec,
  LETTER-TIGER, HSTU. Run their reference implementations on the exported splits and score
  them with `bastion-bench score`.
- ReaRec, LatentR3 and LETTER-TIGER†.
- CUDA graphs. Latency here is eager PyTorch at batch size 1, with no KV cache, so absolute
  numbers are higher than an optimized server's. Compare systems measured on the same machine.

## Dataset statistics

Table 3 of the paper should be checked against `bastion-bench stats --dataset <name>` once the raw
files are in place. In particular, Table 3 lists 3,706 items for MovieLens-1M, which is the raw
catalogue; with the five-core filter that this code applies to every dataset, the number is
lower, because MovieLens-1M contains movies with fewer than five ratings. Record any difference you find in [reproducibility.md](reproducibility.md).
