# Datasets

The datasets are not redistributed. Download them from their providers, accept their licenses,
and place them under `data/<preset>/` (or pass `--data-root`):

```
data/
  amazon-beauty/   Beauty_and_Personal_Care.jsonl.gz   meta_Beauty_and_Personal_Care.jsonl.gz
  amazon-games/    Video_Games.jsonl.gz                meta_Video_Games.jsonl.gz
  ml-1m/           ratings.dat   movies.dat
  ml-25m/          ratings.csv   movies.csv
  microlens-100k/  MicroLens-100k_pairs.csv   MicroLens-100k_title_en.csv
```

Both `.jsonl` and `.jsonl.gz` are read.

## Amazon Reviews 2023

Project page: <https://amazon-reviews-2023.github.io/>. Each category has a review file and a
metadata file, for example:

```bash
mkdir -p data/amazon-beauty && cd data/amazon-beauty
BASE=https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw
wget $BASE/review_categories/Beauty_and_Personal_Care.jsonl.gz
wget $BASE/meta_categories/meta_Beauty_and_Personal_Care.jsonl.gz
```

Fields used: `user_id`, `parent_asin`, `timestamp`, `rating` (reviews) and `title`, `store`,
`categories`, `description` (metadata). Item text = title, store (brand), categories and the
first 128 words of the description.

Other categories work with `--dataset amazon:<Category>` and files in `data/amazon_<Category>/`.
The original code release used `All_Beauty` for Amazon-Beauty; it is available as
`amazon-all-beauty`.

## MovieLens

From <https://grouplens.org/datasets/movielens/>: unzip `ml-1m.zip` into `data/ml-1m/` and
`ml-25m.zip` into `data/ml-25m/`. Item text = title (which includes the release year) and
genres. For ML-25M only ratings ≥ 4.0 are kept.

## MicroLens-100K

From the MicroLens project (<https://github.com/westlake-repl/MicroLens>): the 100K user subset's
interaction file `MicroLens-100k_pairs.csv` and its English titles `MicroLens-100k_title_en.csv`.
The loader expects the columns `user`, `item`, `timestamp` (also accepted: `user_id`, `item_id`,
`time`) and `item`, `title`; adapt the files if a release names them differently.

## Check

```bash
bastion-bench stats --dataset amazon-beauty
bastion-bench prepare --dataset amazon-beauty --output splits/amazon-beauty
```

Compare the statistics with Table 3 of the paper and note any difference in
[reproducibility.md](reproducibility.md).
