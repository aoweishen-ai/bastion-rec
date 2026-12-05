"""Item content embeddings (Section 3.2).

The paper encodes item text with Sentence-T5 base (768 dimensions). A deterministic hashing
encoder is provided for offline tests; it is only used when explicitly requested, or when
``allow_encoder_fallback`` is set, so that a missing dependency can never silently change the
features behind a reported number.
"""
from __future__ import annotations

import hashlib
import warnings
from typing import List, Sequence

import numpy as np


class HashingTextEncoder:
    def __init__(self, dim: int = 768, ngram: int = 3):
        self.dim = dim
        self.ngram = ngram

    def encode(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = text.lower().split()
            units: List[str] = list(tokens)
            for size in range(2, self.ngram + 1):
                units.extend(" ".join(tokens[i:i + size]) for i in range(len(tokens) - size + 1))
            for unit in units:
                digest = hashlib.blake2b(unit.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                out[row, index] += sign
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
        return out


class SentenceTransformerEncoder:
    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        vectors = self.model.encode(list(texts), batch_size=batch_size,
                                    convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


def build_text_encoder(kind: str, model_name: str, dim: int, allow_fallback: bool = False,
                       device: str = "cpu"):
    if kind == "hashing":
        return HashingTextEncoder(dim=dim)
    if kind != "sentence-t5":
        raise ValueError(f"unknown text encoder: {kind} (use sentence-t5 or hashing)")
    try:
        return SentenceTransformerEncoder(model_name, device=device)
    except Exception as error:  # pragma: no cover - depends on the environment
        if not allow_fallback:
            raise RuntimeError(
                f"could not load the sentence encoder {model_name!r} ({error}). Install it with "
                "`pip install -e .[text]`, or pass data.text_encoder=hashing to use the offline "
                "hashing encoder (results will then differ from the paper).") from error
        warnings.warn(f"sentence encoder unavailable ({error}); falling back to hashing features")
        return HashingTextEncoder(dim=dim)


def encode_items(texts: Sequence[str], data_config, dim: int, device: str = "cpu") -> np.ndarray:
    encoder = build_text_encoder(data_config.text_encoder, data_config.sentence_encoder, dim,
                                 data_config.allow_encoder_fallback, device)
    vectors = encoder.encode(texts)
    if vectors.shape[1] != dim:
        raise ValueError(
            f"text encoder produced {vectors.shape[1]}-d vectors but tokenizer.content_dim={dim}; "
            "set tokenizer.content_dim to match the encoder")
    return vectors.astype(np.float32)
