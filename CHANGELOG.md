# Changelog

## 0.2.0

First public release on GitHub. Compared with the code supplied with the article (0.1.0):

**Benchmark (new).** `bastion.bench` and the `bastion-bench` command line: framework-independent
checksummed splits, a `Recommender` protocol, scoring of external prediction files,
full-catalogue metrics, batch-1 latency (mean/P50/P99), accuracy-versus-latency frontiers and
budget-aligned gain, paired tests with two-way clustered standard errors and bias-corrected
bootstrap intervals, Markdown/JSON reports, and a multi-seed `benchmark` command.

**Baselines and controls (new).** Supervised-generator TIGER, TIGER-BS50, TIGER-SC (majority
vote over stochastic beams) and TIGER-TV; BASTION-noGRPO; entropy and difficulty allocation
controls; serving-time ablations; SASRec and Popularity.

**Fixes.** Eighteen defects of 0.1.0, among them: compute ladder collected before the
verifiers were fitted; dropout inside the GRPO importance ratio; stochastic beam search that
was not Gumbel-top-k; degenerate RQ-VAE initialization; silent identifier collisions;
`.gitignore` excluding the `bastion/data` package; unusable `--config`; a checkpoint that could
not be loaded. The full list, with tests, is in docs/differences_from_paper.md.

**Tooling.** Price calibration at serving time, menu cost measurement, complete checkpoints,
per-level prefix retention, entropy × utility cross-tabulation, stratified analysis including
drift, CI.
