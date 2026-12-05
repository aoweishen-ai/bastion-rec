from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..config import VerifierConfig
from ..inference.engine import BastionEngine
from ..inference.menu import DecodeSpec


@dataclass
class LevelSample:
    history: List[int]
    level: int
    prefix: Tuple[int, ...]
    target_value: float


@dataclass
class ListwiseSample:
    history: List[int]
    candidates: List[int]
    target: int


def fitting_spec(config: VerifierConfig, search_config) -> DecodeSpec:
    return DecodeSpec(
        beam=config.fitting_beam,
        samples=1,
        verification=0,
        contraction=search_config.contraction,
        pool_floor=search_config.pool_floor,
        vote_pool_size=search_config.vote_pool_size,
    )


@torch.no_grad()
def collect_verifier_samples(engine: BastionEngine, requests: Sequence[Tuple[Sequence[int], int]],
                             config: VerifierConfig, seed: int,
                             max_requests: Optional[int] = None,
                             log_every: int = 0) -> Tuple[List[LevelSample], List[ListwiseSample]]:
    """Training data for both verifiers, drawn from the beams of the current policy.

    Level-l samples are the prefixes the beam keeps at level l (Section 4.3); the last level
    uses the candidate pool. Each prefix gets the target of Eq. (14): the exact reachability
    indicator blended with a Monte Carlo estimate from ``prefix_rollouts`` completions.
    """
    selected = list(requests)[:max_requests] if max_requests else list(requests)
    spec = fitting_spec(config, engine.search)
    generator = torch.Generator(device=engine.device)
    generator.manual_seed(seed)
    level_samples: List[LevelSample] = []
    listwise_samples: List[ListwiseSample] = []
    num_levels = engine.num_levels
    for index, (history, target) in enumerate(selected):
        prepared = engine.prepare(history, with_features=False)
        result = engine.decode(prepared, spec)
        target_identifier = engine.trie.identifier_of(int(target))
        prefixes_by_level: List[List[Tuple[int, ...]]] = [
            list(dict.fromkeys(prefixes)) for prefixes in result.level_prefixes]
        while len(prefixes_by_level) < num_levels - 1:
            prefixes_by_level.append([])
        prefixes_by_level.append(list(dict.fromkeys(
            entry.identifier for entry in result.pool if entry.source != "backfill")))
        for level in range(num_levels):
            prefixes = prefixes_by_level[level]
            if not prefixes:
                continue
            values = _rollout_values(engine, prepared, prefixes, int(target),
                                     config.prefix_rollouts, generator)
            for prefix, value in zip(prefixes, values):
                exact = 1.0 if prefix == target_identifier[:level + 1] else 0.0
                blended = config.prefix_alpha * exact + (1.0 - config.prefix_alpha) * value
                level_samples.append(LevelSample(list(history), level, prefix, blended))
        candidates = [entry.item for entry in result.pool]
        listwise_samples.append(ListwiseSample(list(history), candidates, int(target)))
        if log_every and index % log_every == 0:
            print(f"[verifier-data] request {index}/{len(selected)}")
    return level_samples, listwise_samples


@torch.no_grad()
def _rollout_values(engine: BastionEngine, prepared, prefixes: Sequence[Tuple[int, ...]],
                    target: int, rollouts: int, generator: torch.Generator) -> List[float]:
    """Monte Carlo prefix values (second term of Eq. 14), all prefixes of one level batched."""
    if not prefixes:
        return []
    length = len(prefixes[0])
    if length >= engine.num_levels:
        return [1.0 if engine.trie.item_of(prefix) == target else 0.0 for prefix in prefixes]
    rollouts = max(1, rollouts)
    current = [tuple(prefix) for prefix in prefixes for _ in range(rollouts)]
    for level in range(length, engine.num_levels):
        log_probs = engine.decoder.level_log_probs(prepared.context, current, level)
        draws = torch.multinomial(log_probs.exp(), 1, generator=generator).squeeze(-1).tolist()
        current = [prefix + (int(code),) for prefix, code in zip(current, draws)]
    hits = [1.0 if engine.trie.item_of(identifier) == target else 0.0 for identifier in current]
    return [sum(hits[i * rollouts:(i + 1) * rollouts]) / rollouts for i in range(len(prefixes))]


def train_level_verifier(engine: BastionEngine, level_verifier, samples: Sequence[LevelSample],
                         config: VerifierConfig, device: str, steps: int,
                         seed: int = 0, log_every: int = 0) -> None:
    if not samples:
        return
    optimizer = torch.optim.Adam(level_verifier.parameters(), lr=config.learning_rate)
    rng = random.Random(seed)
    cache: dict = {}
    level_verifier.train()
    for step in range(steps):
        batch = [samples[rng.randrange(len(samples))]
                 for _ in range(min(config.batch_size, len(samples)))]
        loss = torch.zeros((), device=device)
        for level in range(engine.num_levels):
            subset = [sample for sample in batch if sample.level == level]
            if not subset:
                continue
            states = []
            for sample in subset:
                key = tuple(sample.history)
                if key not in cache:
                    with torch.no_grad():
                        cache[key] = engine.decoder.encode(
                            engine.input_ids(sample.history)).state.detach()
                states.append(cache[key])
            state = torch.cat(states, dim=0)
            sums = engine.decoder._prefix_sums([sample.prefix for sample in subset])
            logits = level_verifier(level, state, sums)
            targets = torch.tensor([sample.target_value for sample in subset],
                                   dtype=torch.float32, device=device)
            loss = loss + F.binary_cross_entropy_with_logits(logits, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if log_every and step % log_every == 0:
            print(f"[level-verifier] step {step} loss {float(loss.item()):.4f}")
    level_verifier.eval()


def train_terminal_verifier(engine: BastionEngine, terminal_verifier,
                            samples: Sequence[ListwiseSample], config: VerifierConfig,
                            device: str, steps: int, seed: int = 0,
                            log_every: int = 0) -> None:
    if not samples:
        return
    optimizer = torch.optim.Adam(terminal_verifier.parameters(), lr=config.learning_rate)
    rng = random.Random(seed)
    cache: dict = {}
    terminal_verifier.train()
    for step in range(steps):
        batch = [samples[rng.randrange(len(samples))]
                 for _ in range(min(config.batch_size, len(samples)))]
        loss = torch.zeros((), device=device)
        for sample in batch:
            pool = list(dict.fromkeys(list(sample.candidates) + [sample.target]))
            key = tuple(sample.history)
            if key not in cache:
                with torch.no_grad():
                    cache[key] = engine.decoder.encode(
                        engine.input_ids(sample.history)).state.detach()
            state = cache[key].expand(len(pool), -1)
            items = torch.tensor(pool, dtype=torch.long, device=device)
            scores = terminal_verifier(state, engine.content[items], items)
            position = pool.index(sample.target)
            loss = loss + F.cross_entropy(
                (scores / config.listwise_temperature).unsqueeze(0),
                torch.tensor([position], dtype=torch.long, device=device))
        loss = loss / len(batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if log_every and step % log_every == 0:
            print(f"[terminal-verifier] step {step} loss {float(loss.item()):.4f}")
    terminal_verifier.eval()
