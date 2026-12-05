import warnings

import numpy as np
import pytest
import torch

from bastion.config import TokenizerConfig
from bastion.tokenizer.rqvae import ResidualQuantizedVAE
from bastion.tokenizer.semantic_ids import (IdentifierTrie, SemanticIdSpace, build_identifiers,
                                            required_disambiguation_size)
from bastion.training.tokenizer import train_tokenizer


def test_identifiers_are_injective():
    codes = np.array([[1, 2, 3], [1, 2, 3], [4, 5, 6]], dtype=np.int64)
    identifiers = build_identifiers(codes, disambiguation_size=8)
    assert len({tuple(row) for row in identifiers}) == identifiers.shape[0]


def test_disambiguation_overflow_is_never_silent():
    codes = np.zeros((70, 3), dtype=np.int64)          # 70 items share one semantic prefix
    with pytest.raises(ValueError):
        build_identifiers(codes, disambiguation_size=64)
    with pytest.raises(ValueError):
        required_disambiguation_size(codes, 64, grow=False)
    with pytest.warns(UserWarning):
        size = required_disambiguation_size(codes, 64, grow=True)
    assert size == 128
    identifiers = build_identifiers(codes, size)
    assert len({tuple(row) for row in identifiers}) == 70


def test_trie_rejects_duplicate_identifiers():
    identifiers = np.array([[0, 1, 2, 0], [0, 1, 2, 0]], dtype=np.int64)
    with pytest.raises(ValueError):
        IdentifierTrie(identifiers, SemanticIdSpace(3, 8, 4))


def test_trie_returns_valid_items():
    codes = np.array([[0, 1, 2], [0, 1, 3], [1, 0, 0]], dtype=np.int64)
    identifiers = build_identifiers(codes, disambiguation_size=4)
    trie = IdentifierTrie(identifiers, SemanticIdSpace(3, 8, 4))
    for item in range(identifiers.shape[0]):
        assert trie.item_of(trie.identifier_of(item)) == item
    assert trie.allowed(()) == sorted({int(row[0]) for row in identifiers})


def test_codebook_initialization_is_not_degenerate():
    # With as many initialization points as codewords, every level-1 residual is zero and the
    # deeper codebooks collapse to a single (zero) vector. A larger sample avoids that.
    torch.manual_seed(0)
    points = torch.randn(512, 16)
    model = ResidualQuantizedVAE(16, (32,), 8, 3, 16)
    model.initialize_codebooks(points[:16], iters=5)
    assert torch.unique(model.codebooks[1], dim=0).shape[0] == 1
    model.initialize_codebooks(points, iters=5)
    for level in range(3):
        assert torch.unique(model.codebooks[level], dim=0).shape[0] == 16


def test_train_tokenizer_returns_unique_identifiers():
    rng = np.random.default_rng(0)
    content = rng.normal(size=(300, 16)).astype(np.float32)
    config = TokenizerConfig(content_dim=16, encoder_widths=(32,), latent_dim=8,
                             codebook_size=8, disambiguation_size=2, steps=30, batch_size=32,
                             kmeans_iters=3, kmeans_init_size=300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, identifiers, space = train_tokenizer(content, config, "cpu")
    assert len({tuple(row) for row in identifiers}) == identifiers.shape[0]
    assert space.disambiguation_size >= 2
