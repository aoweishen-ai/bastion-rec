from __future__ import annotations

import csv
import gzip
import json
import os
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class Interaction:
    user: str
    item: str
    timestamp: float
    rating: float = 1.0


@dataclass
class SequentialDataset:
    name: str
    item_ids: List[str]
    item_text: List[str]
    train: List[List[int]]
    valid_target: List[int]
    test_target: List[int]
    max_history: int
    item_popularity: np.ndarray = field(default=None)
    user_ids: List[str] = field(default=None)

    def __post_init__(self):
        if self.user_ids is None:
            self.user_ids = [str(index) for index in range(len(self.train))]
        if self.item_popularity is None:
            counts = np.zeros(self.num_items, dtype=np.float64)
            for history in self.train:
                for item in history:
                    counts[item] += 1.0
            self.item_popularity = counts

    @property
    def num_items(self) -> int:
        return len(self.item_ids)

    @property
    def num_users(self) -> int:
        return len(self.train)

    def truncate(self, history: Sequence[int]) -> List[int]:
        return list(history[-self.max_history:])

    def train_examples(self) -> List[Tuple[List[int], int]]:
        examples = []
        for history in self.train:
            for position in range(1, len(history)):
                examples.append((self.truncate(history[:position]), history[position]))
        return examples

    def valid_requests(self) -> List[Tuple[int, List[int], int]]:
        out = []
        for user, history in enumerate(self.train):
            if self.valid_target[user] < 0 or not history:
                continue
            out.append((user, self.truncate(history), self.valid_target[user]))
        return out

    def test_requests(self) -> List[Tuple[int, List[int], int]]:
        out = []
        for user, history in enumerate(self.train):
            if self.test_target[user] < 0:
                continue
            full = list(history)
            if self.valid_target[user] >= 0:
                full = full + [self.valid_target[user]]
            if not full:
                continue
            out.append((user, self.truncate(full), self.test_target[user]))
        return out

    def statistics(self) -> Dict[str, float]:
        lengths = [len(h) + int(self.valid_target[u] >= 0) + int(self.test_target[u] >= 0)
                   for u, h in enumerate(self.train)]
        total = float(sum(lengths))
        return {
            "users": float(self.num_users),
            "items": float(self.num_items),
            "interactions": total,
            "avg_length": total / max(1, self.num_users),
            "sparsity": 1.0 - total / max(1.0, float(self.num_users * self.num_items)),
        }


def apply_core_filter(interactions: List[Interaction], core: int) -> List[Interaction]:
    current = interactions
    while True:
        user_counts: Dict[str, int] = {}
        item_counts: Dict[str, int] = {}
        for row in current:
            user_counts[row.user] = user_counts.get(row.user, 0) + 1
            item_counts[row.item] = item_counts.get(row.item, 0) + 1
        kept = [row for row in current
                if user_counts[row.user] >= core and item_counts[row.item] >= core]
        if len(kept) == len(current):
            return kept
        if not kept:
            return kept
        current = kept


def build_dataset(
    name: str,
    interactions: List[Interaction],
    texts: Dict[str, str],
    core: int = 5,
    max_history: int = 20,
    min_rating: float | None = None,
) -> SequentialDataset:
    rows = interactions
    if min_rating is not None:
        rows = [row for row in rows if row.rating >= min_rating]
    rows = apply_core_filter(rows, core)
    by_user: Dict[str, List[Interaction]] = {}
    for row in rows:
        by_user.setdefault(row.user, []).append(row)

    item_ids = sorted({row.item for row in rows})
    item_index = {item: idx for idx, item in enumerate(item_ids)}
    item_text = [texts.get(item, item) for item in item_ids]

    train: List[List[int]] = []
    valid_target: List[int] = []
    test_target: List[int] = []
    user_ids: List[str] = []
    for user in sorted(by_user):
        ordered = sorted(by_user[user], key=lambda r: r.timestamp)
        sequence = [item_index[row.item] for row in ordered]
        if len(sequence) < 3:
            continue
        user_ids.append(str(user))
        train.append(sequence[:-2])
        valid_target.append(sequence[-2])
        test_target.append(sequence[-1])
    return SequentialDataset(
        name=name,
        item_ids=item_ids,
        item_text=item_text,
        train=train,
        valid_target=valid_target,
        test_target=test_target,
        max_history=max_history,
        user_ids=user_ids,
    )


def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def _first_existing(*paths: str) -> str:
    for path in paths:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("none of these files exist: " + ", ".join(paths)
                            + " (see docs/data.md for download instructions)")


def _read_jsonl(path: str) -> Iterable[dict]:
    with _open_text(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_amazon(root: str, category: str, core: int, max_history: int,
                description_words: int = 128) -> SequentialDataset:
    review_path = _first_existing(os.path.join(root, f"{category}.jsonl"),
                                  os.path.join(root, f"{category}.jsonl.gz"))
    meta_candidates = [os.path.join(root, f"meta_{category}.jsonl"),
                       os.path.join(root, f"meta_{category}.jsonl.gz")]
    meta_path = next((path for path in meta_candidates if os.path.exists(path)), "")
    interactions: List[Interaction] = []
    for record in _read_jsonl(review_path):
        interactions.append(Interaction(
            user=str(record["user_id"]),
            item=str(record["parent_asin"]),
            timestamp=float(record.get("timestamp", 0.0)),
            rating=float(record.get("rating", 1.0)),
        ))
    texts: Dict[str, str] = {}
    if meta_path:
        for record in _read_jsonl(meta_path):
            parts = [str(record.get("title", ""))]
            parts.append(str(record.get("store", "") or ""))
            categories = record.get("categories") or []
            parts.append(" ".join(str(c) for c in categories))
            description = record.get("description") or []
            if isinstance(description, list):
                description = " ".join(str(d) for d in description)
            parts.append(" ".join(str(description).split()[:description_words]))
            texts[str(record["parent_asin"])] = " ".join(p for p in parts if p).strip()
    return build_dataset(f"amazon:{category}", interactions, texts, core, max_history)


def load_movielens(root: str, core: int, max_history: int,
                   min_rating: float | None = None) -> SequentialDataset:
    ratings_path = os.path.join(root, "ratings.csv")
    movies_path = os.path.join(root, "movies.csv")
    interactions: List[Interaction] = []
    if os.path.exists(ratings_path):
        with open(ratings_path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                interactions.append(Interaction(
                    user=row["userId"],
                    item=row["movieId"],
                    timestamp=float(row["timestamp"]),
                    rating=float(row["rating"]),
                ))
    else:
        with open(_first_existing(os.path.join(root, "ratings.dat")), encoding="latin-1") as handle:
            for line in handle:
                user, item, rating, stamp = line.strip().split("::")
                interactions.append(Interaction(user, item, float(stamp), float(rating)))

    texts: Dict[str, str] = {}
    if os.path.exists(movies_path):
        with open(movies_path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                genres = row["genres"].replace("|", " ")
                texts[row["movieId"]] = f"{row['title']} {genres}".strip()
    else:
        movies_dat = os.path.join(root, "movies.dat")
        if os.path.exists(movies_dat):
            with open(movies_dat, encoding="latin-1") as handle:
                for line in handle:
                    item, title, genres = line.strip().split("::")
                    texts[item] = f"{title} {genres.replace('|', ' ')}"
    name = "ml-25m" if min_rating is not None else "ml-1m"
    return build_dataset(name, interactions, texts, core, max_history, min_rating)


def load_microlens(root: str, core: int, max_history: int) -> SequentialDataset:
    pairs_path = _first_existing(os.path.join(root, "MicroLens-100k_pairs.csv"))
    interactions: List[Interaction] = []
    with open(pairs_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = {name.lower(): name for name in (reader.fieldnames or [])}
        user_col = columns.get("user") or columns.get("user_id")
        item_col = columns.get("item") or columns.get("item_id")
        time_col = columns.get("timestamp") or columns.get("time")
        if user_col is None or item_col is None:
            raise ValueError(f"unexpected MicroLens columns: {reader.fieldnames}")
        for row in reader:
            interactions.append(Interaction(
                user=row[user_col],
                item=row[item_col],
                timestamp=float(row[time_col]) if time_col else 0.0,
            ))
    texts: Dict[str, str] = {}
    title_path = os.path.join(root, "MicroLens-100k_title_en.csv")
    if os.path.exists(title_path):
        with open(title_path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            columns = {name.lower(): name for name in (reader.fieldnames or [])}
            item_col = columns.get("item") or columns.get("item_id")
            title_col = columns.get("title")
            for row in reader:
                if item_col and title_col:
                    texts[row[item_col]] = row.get(title_col, "") or ""
    return build_dataset("microlens-100k", interactions, texts, core, max_history)


def make_synthetic(
    num_users: int = 240,
    num_items: int = 160,
    num_groups: int = 8,
    min_length: int = 4,
    max_length: int = 12,
    seed: int = 0,
    max_history: int = 20,
) -> SequentialDataset:
    rng = random.Random(seed)
    group_items: List[List[int]] = [[] for _ in range(num_groups)]
    for item in range(num_items):
        group_items[item % num_groups].append(item)
    interactions: List[Interaction] = []
    texts: Dict[str, str] = {f"item_{i}": f"group {i % num_groups} item {i} synthetic content"
                             for i in range(num_items)}
    for user in range(num_users):
        home = rng.randrange(num_groups)
        length = rng.randint(min_length, max_length)
        for step in range(length):
            group = home if rng.random() < 0.8 else rng.randrange(num_groups)
            item = rng.choice(group_items[group])
            interactions.append(Interaction(f"user_{user}", f"item_{item}", float(step)))
    return build_dataset("synthetic", interactions, texts, core=1, max_history=max_history)


def load_dataset(config) -> SequentialDataset:
    name = config.name
    if name == "synthetic":
        return make_synthetic(max_history=config.max_history)
    root = os.path.join(config.root, name.replace(":", "_"))
    if config.amazon_category:
        return load_amazon(root, config.amazon_category, config.core, config.max_history,
                           config.description_words)
    if name in {"ml-1m", "ml-25m"}:
        return load_movielens(root, config.core, config.max_history, config.min_rating)
    if name == "microlens-100k":
        return load_microlens(root, config.core, config.max_history)
    raise KeyError(f"unknown dataset: {name}")
