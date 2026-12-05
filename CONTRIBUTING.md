# Contributing

Contributions of three kinds are especially welcome.

**Reproduction reports.** If you run the protocol on a real dataset, open an issue with the
*Reproduction report* template. Confirmed reports are added to
[docs/reproducibility.md](docs/reproducibility.md) and to the README.

**Baselines.** A new model can be added in two ways:

- In-process: implement the `Recommender` protocol (`name` and `recommend(request, k)`) under
  `bastion/baselines/`, add it to `run_baselines` in `bastion/cli.py`, and add a test that runs it on
  synthetic data.
- Out-of-process: keep the model in its own repository, export ranked lists for the shared
  splits, and score them with `bastion-bench score`. A short README section describing the
  export is enough.

**Fixes.** Please add a regression test that fails before the fix. If a fix changes behaviour
described in the paper, add a row to [docs/differences_from_paper.md](docs/differences_from_paper.md).

Before opening a pull request:

```bash
pip install -e ".[dev]"
pytest -q
python -m pyflakes bastion tests examples scripts   # optional
```
