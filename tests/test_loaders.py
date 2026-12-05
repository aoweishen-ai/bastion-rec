"""The raw-file loaders, on tiny files in each provider's format."""
import gzip
import json

from bastion.config import dataset_config
from bastion.data.dataset import load_dataset


def _users_items(n_users=8, n_items=6, per_user=6):
    for user in range(n_users):
        for step in range(per_user):
            yield user, (user + step) % n_items, 1_600_000_000 + 1000 * step


def test_amazon_2023_loader_reads_gzip(tmp_path):
    root = tmp_path / "amazon-beauty"
    root.mkdir()
    with gzip.open(root / "Beauty_and_Personal_Care.jsonl.gz", "wt", encoding="utf-8") as f:
        for user, item, stamp in _users_items():
            f.write(json.dumps({"user_id": f"U{user}", "parent_asin": f"B{item:03d}",
                                "timestamp": stamp, "rating": 5.0}) + "\n")
    with gzip.open(root / "meta_Beauty_and_Personal_Care.jsonl.gz", "wt", encoding="utf-8") as f:
        for item in range(6):
            f.write(json.dumps({"parent_asin": f"B{item:03d}", "title": f"Item {item}",
                                "store": "Brand", "categories": ["Beauty", "Skin"],
                                "description": ["A long description"] * 3}) + "\n")
    dataset = load_dataset(dataset_config("amazon-beauty", str(tmp_path)))
    assert dataset.num_users == 8 and dataset.num_items == 6
    assert dataset.item_text[0].startswith("Item 0 Brand Beauty Skin")
    assert all(len(history) == 4 for history in dataset.train)


def test_movielens_1m_loader(tmp_path):
    root = tmp_path / "ml-1m"
    root.mkdir()
    (root / "ratings.dat").write_text("\n".join(
        f"{u}::{i}::4::{t}" for u, i, t in _users_items()) + "\n", encoding="latin-1")
    (root / "movies.dat").write_text("\n".join(
        f"{i}::Movie {i} (1999)::Drama|Comedy" for i in range(6)) + "\n", encoding="latin-1")
    dataset = load_dataset(dataset_config("ml-1m", str(tmp_path)))
    assert dataset.num_users == 8 and "Drama Comedy" in dataset.item_text[0]
    assert dataset.max_history == 50


def test_movielens_25m_rating_filter(tmp_path):
    root = tmp_path / "ml-25m"
    root.mkdir()
    rows = ["userId,movieId,rating,timestamp"]
    for user, item, stamp in _users_items():
        rows.append(f"{user},{item},4.5,{stamp}")
    rows.append("0,5,1.0,1700000000")                    # below 4.0: dropped
    (root / "ratings.csv").write_text("\n".join(rows) + "\n")
    (root / "movies.csv").write_text("movieId,title,genres\n" + "\n".join(
        f"{i},Movie {i},Drama" for i in range(6)) + "\n")
    dataset = load_dataset(dataset_config("ml-25m", str(tmp_path)))
    assert dataset.statistics()["interactions"] == 48


def test_microlens_loader(tmp_path):
    root = tmp_path / "microlens-100k"
    root.mkdir()
    (root / "MicroLens-100k_pairs.csv").write_text("user,item,timestamp\n" + "\n".join(
        f"{u},{i},{t}" for u, i, t in _users_items()) + "\n")
    (root / "MicroLens-100k_title_en.csv").write_text("item,title\n" + "\n".join(
        f"{i},video {i}" for i in range(6)) + "\n")
    dataset = load_dataset(dataset_config("microlens-100k", str(tmp_path)))
    assert dataset.num_users == 8 and dataset.item_text[0] == "video 0"
