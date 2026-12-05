# Reproducibility status

This page tracks what the repository implements for each result of the paper, and whether
it has been re-run. **Re-run** means the full protocol (five seeds, paper defaults) has been
executed with this code on that dataset and the numbers have been added to this page. So far
only synthetic data has been run, so every row is still "not yet re-run".

| Paper | Content | Command | Implemented | Re-run |
|---|---|---|---|---|
| Table 3 | dataset statistics | `bastion-bench stats` | yes (A9: category corrected) | not yet |
| Tables 6–7 | accuracy, Group B and BASTION variants | `bastion-bench benchmark` | yes | not yet |
| Tables 6–7 | Group A baselines | `bastion-bench baseline` (SASRec), `score` (others) | SASRec only (B11, C) | not yet |
| Tables 6–7 | ReaRec, LatentR3 | – | no (C) | – |
| Table 8 | cost: tokens, beams, verifier calls, pool, GFLOPs, mean/P50/P99 latency | `evaluate --flops N` | yes (eager PyTorch, no CUDA graphs) | not yet |
| Table 9, Figure 2 | frontiers and budget-aligned gain | `bastion-bench frontier` | yes (B6) | not yet |
| Table 10 | ablations | `evaluate --ablations ...`, `train --set ...` | yes (B7, B8); BC-GRPO row = `BASTION-noGRPO` | not yet |
| Table 11 | stratified NDCG and allocated compute | `analysis.json` of `evaluate` | yes | not yet |
| Table 12 | entropy × predicted-utility cross-tabulation | `analysis.json` of `evaluate` | yes | not yet |
| Figure 4a | prefix retention by level | `evaluate --retention N` | yes (A13) | not yet |
| Figure 5 | budget controllability | `frontier` (nominal and measured mean per target) | yes | not yet |
| Table 13 | sensitivity to β<sub>v</sub>, γ, P<sub>min</sub> | `evaluate --set search.fusion_weight=…` | serving-time | not yet |
| Tables 14–15 | variance and paired confidence intervals | `bastion-bench compare`, `benchmark` report | yes | not yet |

## Compute

At the paper's defaults every stage processes the whole training split. For Amazon-Beauty
(about 780K training requests), the dominant costs are:

- **verifier data** (stages 3 and 6): one decode of width 48 plus batched Monte Carlo rollouts
  per training request, about 10 decoder calls per request;
- **logged bandit stream** (stage 4): 80% of training requests decoded once per router epoch
  (10 epochs);
- **compute ladder** (stage 2): 20% of training requests decoded under all 12 configurations;
- **GRPO** (stages 5 and 7): 16K steps × 4 requests × 8 rollouts.

All of this is per request at batch size 1, without a KV cache. To scale down while keeping
every stage, set `verifier.max_requests`, `router.ladder_max_requests`,
`router.logged_max_requests` and `router.recollect_logged_each_epoch=false`, for example:

```bash
bastion-bench train --splits splits/amazon-beauty --device cuda --output runs/beauty-small \
  --set verifier.max_requests=50000 router.ladder_max_requests=20000 \
        router.logged_max_requests=50000 router.recollect_logged_each_epoch=false
```

Report any such reduction together with the results.

## Reporting a reproduction

Please open an issue or pull request containing:

1. the command lines and `config.json` of every seed;
2. `REPORT.md`, `summary.json` and `analysis.json`;
3. `training_log.json` (codebook usage, disambiguation size, dual-variable trajectory);
4. the output of `measure-costs` (hardware and menu costs).
