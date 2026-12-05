"""Export and reload the preprocessed benchmark splits as plain, checksummed files.

The exported directory is framework-independent, so a model implemented elsewhere can be
trained and evaluated on exactly the same users, items and leave-one-out targets:

    manifest.json   preprocessing parameters, statistics, SHA-256 of every file
    items.tsv       item_index <TAB> original_item_id <TAB> item_text
    users.tsv       user_index <TAB> original_user_id
    train.jsonl     {"user": u, "history": [...]}  (chronological, excludes valid/test targets)
    valid.tsv       user_index <TAB> target_item_index
    test.tsv        user_index <TAB> target_item_index

Protocol: the validation request of user u is train[u] -> valid[u]; the test request is
train[u] + [valid[u]] -> test[u]. Histories are truncated to the most recent ``max_history``
items. Metrics are computed over the full catalogue without negative sampling.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, Optional

from ..data.dataset import SequentialDataset

FORMAT_VERSION = 1
FILES = ("items.tsv", "users.tsv", "train.jsonl", "valid.tsv", "test.tsv")


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _clean(text: str) -> str:
    return " ".join(str(text).split())


def export_splits(dataset: SequentialDataset, directory: str,
                  preprocessing: Optional[Dict[str, object]] = None) -> str:
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "items.tsv"), "w", encoding="utf-8") as handle:
        for index, (item_id, text) in enumerate(zip(dataset.item_ids, dataset.item_text)):
            handle.write(f"{index}\t{_clean(item_id)}\t{_clean(text)}\n")
    with open(os.path.join(directory, "users.tsv"), "w", encoding="utf-8") as handle:
        for index, user_id in enumerate(dataset.user_ids):
            handle.write(f"{index}\t{_clean(user_id)}\n")
    with open(os.path.join(directory, "train.jsonl"), "w", encoding="utf-8") as handle:
        for user, history in enumerate(dataset.train):
            handle.write(json.dumps({"user": user, "history": [int(i) for i in history]}) + "\n")
    for name, targets in (("valid.tsv", dataset.valid_target), ("test.tsv", dataset.test_target)):
        with open(os.path.join(directory, name), "w", encoding="utf-8") as handle:
            for user, target in enumerate(targets):
                if target >= 0:
                    handle.write(f"{user}\t{int(target)}\n")
    manifest = {
        "format_version": FORMAT_VERSION,
        "dataset": dataset.name,
        "max_history": dataset.max_history,
        "preprocessing": preprocessing or {},
        "statistics": dataset.statistics(),
        "sha256": {name: _sha256(os.path.join(directory, name)) for name in FILES},
    }
    path = os.path.join(directory, "manifest.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return path


def load_splits(directory: str, verify: bool = True) -> SequentialDataset:
    with open(os.path.join(directory, "manifest.json"), "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported split format {manifest.get('format_version')}")
    if verify:
        for name, expected in manifest["sha256"].items():
            actual = _sha256(os.path.join(directory, name))
            if actual != expected:
                raise ValueError(f"{name} does not match its checksum in manifest.json")
    item_ids, item_text = [], []
    with open(os.path.join(directory, "items.tsv"), "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            item_ids.append(parts[1])
            item_text.append(parts[2] if len(parts) > 2 else "")
    user_ids = []
    with open(os.path.join(directory, "users.tsv"), "r", encoding="utf-8") as handle:
        for line in handle:
            user_ids.append(line.rstrip("\n").split("\t")[1])
    train = [[] for _ in user_ids]
    with open(os.path.join(directory, "train.jsonl"), "r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            train[int(row["user"])] = [int(i) for i in row["history"]]

    def targets(name):
        out = [-1] * len(user_ids)
        with open(os.path.join(directory, name), "r", encoding="utf-8") as handle:
            for line in handle:
                user, target = line.split("\t")
                out[int(user)] = int(target)
        return out

    return SequentialDataset(name=manifest["dataset"], item_ids=item_ids, item_text=item_text,
                             train=train, valid_target=targets("valid.tsv"),
                             test_target=targets("test.tsv"),
                             max_history=int(manifest["max_history"]), user_ids=user_ids)
