from __future__ import annotations

import random
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..config import BackboneConfig
from ..models.backbone import SemanticIdGenerator
from ..tokenizer.semantic_ids import SemanticIdSpace
from ..utils import inverse_sqrt_schedule


class GeneratorBatcher:
    def __init__(self, identifiers, space: SemanticIdSpace, max_history: int, device: str):
        self.identifiers = identifiers
        self.space = space
        self.max_history = max_history
        self.device = device

    def tokens_for(self, item: int) -> List[int]:
        return self.space.tokens([int(c) for c in self.identifiers[int(item)]])

    def encode_history(self, history: Sequence[int]) -> List[int]:
        tokens: List[int] = []
        for item in list(history)[-self.max_history:]:
            tokens.extend(self.tokens_for(item))
        return tokens or [self.space.pad_id]

    def collate(self, examples: Sequence[Tuple[Sequence[int], int]]):
        sources = [self.encode_history(history) for history, _ in examples]
        width = max(len(row) for row in sources)
        padded = [[self.space.pad_id] * (width - len(row)) + row for row in sources]
        targets = [self.tokens_for(target) for _, target in examples]
        decoder_input = [[self.space.bos_id] + row[:-1] for row in targets]
        return (
            torch.tensor(padded, dtype=torch.long, device=self.device),
            torch.tensor(decoder_input, dtype=torch.long, device=self.device),
            torch.tensor(targets, dtype=torch.long, device=self.device),
        )


def level_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, space: SemanticIdSpace,
                        label_smoothing: float) -> torch.Tensor:
    loss = logits.new_zeros(())
    for level in range(space.num_levels):
        start, end = space.level_slice(level)
        level_logits = logits[:, level, start:end]
        level_targets = targets[:, level] - start
        loss = loss + F.cross_entropy(level_logits, level_targets,
                                      label_smoothing=label_smoothing)
    return loss / space.num_levels


def pretrain_generator(generator: SemanticIdGenerator, batcher: GeneratorBatcher,
                       examples: Sequence[Tuple[Sequence[int], int]],
                       space: SemanticIdSpace, config: BackboneConfig, device: str,
                       seed: int = 0, log_every: int = 0) -> SemanticIdGenerator:
    generator.train()
    optimizer = torch.optim.AdamW(generator.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    scheduler = inverse_sqrt_schedule(optimizer, config.warmup_steps)
    rng = random.Random(seed)
    pool = list(examples)
    for step in range(config.steps):
        batch = [pool[rng.randrange(len(pool))] for _ in range(min(config.batch_size, len(pool)))]
        source, decoder_input, targets = batcher.collate(batch)
        logits = generator(source, decoder_input)
        loss = level_cross_entropy(logits, targets, space, config.label_smoothing)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if log_every and step % log_every == 0:
            print(f"[generator] step {step} loss {float(loss.item()):.4f}")
    generator.eval()
    return generator
