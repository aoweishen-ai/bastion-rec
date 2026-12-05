"""Serving-time engine: request features, routing, decoding and list formation (Algorithm 1)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..tokenizer.semantic_ids import IdentifierTrie, SemanticIdSpace
from .beam import ConstrainedDecoder, Hypothesis, RequestContext
from .menu import ComputeMenu, DecodeSpec, beam_schedule
from .pool import PoolEntry, backfill_pool, build_pool, rank_pool
from .voting import consistency_vote, decode_weights, identifier_vote, majority_vote

VOTING_MODES = {"codeword", "identifier", "pool", "off"}
POOL_MODES = {"pool", "truncated"}


@dataclass
class PreparedRequest:
    context: RequestContext
    statistics: Optional[torch.Tensor]
    features: Optional[torch.Tensor]
    entropy: Optional[float]


@dataclass
class DecodeResult:
    items: List[int]
    pool: List[PoolEntry]
    schedule: List[int]
    decoded_tokens: int
    verifier_calls: int
    pool_size: int
    backfilled: bool
    terminal_scores: Optional[torch.Tensor] = None
    vote_identifiers: List[Tuple[int, ...]] = field(default_factory=list)
    sample_identifiers: List[Tuple[int, ...]] = field(default_factory=list)
    # Prefixes kept after each of levels 1 .. L-1, used for the prefix-retention analysis.
    level_prefixes: List[List[Tuple[int, ...]]] = field(default_factory=list)


class BastionEngine:
    def __init__(self, generator, trie: IdentifierTrie, space: SemanticIdSpace,
                 codebooks: Sequence[torch.Tensor], content_embeddings: torch.Tensor,
                 popularity: np.ndarray, menu: ComputeMenu, search_config,
                 level_verifier=None, terminal_verifier=None, router=None,
                 device: str = "cpu", max_history: int = 20):
        if search_config.voting_mode not in VOTING_MODES:
            raise ValueError(f"search.voting_mode must be one of {sorted(VOTING_MODES)}")
        if search_config.pool_mode not in POOL_MODES:
            raise ValueError(f"search.pool_mode must be one of {sorted(POOL_MODES)}")
        self.generator = generator
        self.trie = trie
        self.space = space
        self.codebooks = [tensor.to(device) for tensor in codebooks]
        self.content = content_embeddings.to(device)
        self.popularity = popularity
        self.menu = menu
        self.search = search_config
        self.level_verifier = level_verifier
        self.terminal_verifier = terminal_verifier
        self.router = router
        self.device = device
        self.max_history = max_history
        self.num_levels = space.num_levels
        self.decoder = ConstrainedDecoder(
            generator=generator, trie=trie, space=space, codebooks=self.codebooks,
            level_verifier=level_verifier, fusion_weight=search_config.fusion_weight,
            device=device,
        )
        self.log_popularity = np.log1p(popularity)
        self._normalized_costs = torch.tensor(menu.normalized_costs, dtype=torch.float32,
                                              device=device)

    # ------------------------------------------------------------------ components
    def set_codebooks(self, codebooks: Sequence[torch.Tensor]) -> None:
        self.codebooks = [tensor.to(self.device) for tensor in codebooks]
        self.decoder.codebooks = self.codebooks

    def set_verifiers(self, level_verifier, terminal_verifier) -> None:
        self.level_verifier = level_verifier
        self.terminal_verifier = terminal_verifier
        self.decoder.level_verifier = level_verifier

    def set_generator(self, generator) -> None:
        self.generator = generator
        self.decoder.generator = generator

    def set_menu(self, menu: ComputeMenu) -> None:
        self.menu = menu
        self._normalized_costs = torch.tensor(menu.normalized_costs, dtype=torch.float32,
                                              device=self.device)

    # ------------------------------------------------------------------ request features
    def _history_tokens(self, history: Sequence[int]) -> List[int]:
        tokens: List[int] = []
        for item in list(history)[-self.max_history:]:
            tokens.extend(self.space.tokens(self.trie.identifier_of(int(item))))
        return tokens

    def input_ids(self, history: Sequence[int]) -> torch.Tensor:
        tokens = self._history_tokens(history) or [self.space.pad_id]
        return torch.tensor([tokens], dtype=torch.long, device=self.device)

    def batch_input_ids(self, histories: Sequence[Sequence[int]]) -> torch.Tensor:
        rows = [self._history_tokens(history) for history in histories]
        width = max(1, max(len(row) for row in rows))
        padded = [[self.space.pad_id] * (width - len(row)) + row for row in rows]
        return torch.tensor(padded, dtype=torch.long, device=self.device)

    def drift(self, history: Sequence[int]) -> float:
        trimmed = list(history)[-self.max_history:]
        if len(trimmed) < 4:
            return 0.0
        recent = self.content[torch.tensor(trimmed[-3:], dtype=torch.long,
                                           device=self.device)].mean(dim=0)
        earlier = self.content[torch.tensor(trimmed[:-3], dtype=torch.long,
                                            device=self.device)].mean(dim=0)
        similarity = torch.nn.functional.cosine_similarity(recent, earlier, dim=0)
        return float(1.0 - similarity.item())

    def statistics(self, history: Sequence[int], entropy: float) -> torch.Tensor:
        trimmed = list(history)[-self.max_history:]
        length = math.log(max(1, len(trimmed)))
        popularity = (float(np.mean([self.log_popularity[int(i)] for i in trimmed]))
                      if trimmed else 0.0)
        return torch.tensor([[length, popularity, entropy, self.drift(trimmed)]],
                            dtype=torch.float32, device=self.device)

    def prepare(self, history: Sequence[int], with_features: bool = True) -> PreparedRequest:
        """Encode a request. Router features (which cost one extra decoder step for the
        first-level entropy) are only computed when ``with_features`` is set, so that fixed
        decoding baselines are not charged for them."""
        context = self.decoder.encode(self.input_ids(history))
        if not with_features:
            return PreparedRequest(context=context, statistics=None, features=None, entropy=None)
        entropy = self.decoder.first_level_entropy(context)
        statistics = self.statistics(history, entropy)
        features = torch.cat([context.state, context.mean_state, statistics], dim=-1)
        return PreparedRequest(context=context, statistics=statistics,
                               features=features, entropy=entropy)

    # ------------------------------------------------------------------ routing
    def predicted_utilities(self, request: PreparedRequest) -> torch.Tensor:
        return self.router(request.features)[0]

    def route(self, request: PreparedRequest, price: float) -> int:
        if request.features is None:
            raise ValueError("request was prepared without router features")
        scores = self.router.scores(request.features, self._normalized_costs, price)
        return int(torch.argmax(scores, dim=-1).item())

    # ------------------------------------------------------------------ decoding
    def _uses_level_verifier(self, spec: DecodeSpec) -> bool:
        return (spec.use_level_verifier and self.search.level_verifier_enabled
                and self.level_verifier is not None)

    def _uses_terminal_verifier(self, spec: DecodeSpec) -> bool:
        return (spec.use_terminal_verifier and self.search.terminal_verifier_enabled
                and self.terminal_verifier is not None)

    def _beam_search(self, context: RequestContext, spec: DecodeSpec, schedule: List[int],
                     use_level: bool, stochastic: bool,
                     generator: Optional[torch.Generator]):
        beam = [Hypothesis(prefix=(), loglik=0.0, fused=0.0, perturbed=0.0)]
        level_prefixes: List[List[Tuple[int, ...]]] = []
        calls = 0
        for level in range(self.num_levels - 1):
            beam = self.decoder.expand(context, beam, level, schedule[level],
                                       use_verifier=use_level, stochastic=stochastic,
                                       generator=generator)
            calls += int(use_level)
            level_prefixes.append([hypothesis.prefix for hypothesis in beam])
            if not beam:
                break
        if not beam:
            beam = [Hypothesis(prefix=(), loglik=0.0, fused=0.0, perturbed=0.0)]
        # The last decoder pass materializes every completion of the surviving prefixes; the
        # result is already sorted by the (perturbed, when stochastic) fused score.
        completions = self.decoder.expand(context, beam, self.num_levels - 1, width=10 ** 9,
                                          use_verifier=use_level, stochastic=stochastic,
                                          generator=generator)
        calls += int(use_level)
        return beam, completions, level_prefixes, calls

    def decode(self, request: PreparedRequest, spec: DecodeSpec,
               generator: Optional[torch.Generator] = None) -> DecodeResult:
        if spec.self_consistency:
            return self._decode_self_consistency(request, spec, generator)
        context = request.context
        use_level = self._uses_level_verifier(spec)
        use_terminal = self._uses_terminal_verifier(spec)
        samples = spec.samples if self.search.voting_mode != "off" else 1
        schedule = beam_schedule(spec.beam, self.num_levels, spec.contraction,
                                 self.search.min_beam)
        beam, completions, level_prefixes, verifier_calls = self._beam_search(
            context, spec, schedule, use_level, spec.stochastic, generator)

        if self.search.pool_mode == "truncated":
            pool_size = schedule[self.num_levels - 1]
        else:
            pool_size = max(schedule[self.num_levels - 1], spec.pool_floor)
        beam_entries: List[PoolEntry] = []
        for hypothesis in completions[:pool_size]:
            item = self.trie.item_of(hypothesis.prefix)
            if item is not None:
                beam_entries.append(PoolEntry(identifier=hypothesis.prefix, item=item,
                                              loglik=hypothesis.loglik, fused=hypothesis.fused,
                                              source="beam"))

        vote_entries: List[PoolEntry] = []
        vote_identifiers: List[Tuple[int, ...]] = []
        raw_samples: List[Tuple[int, ...]] = []
        decoded_tokens = sum(schedule)
        if samples > 1:
            raw_samples = self.decoder.sample_identifiers(
                context, samples - 1, self.search.sampling_temperature, generator)
            decoded_tokens += (samples - 1) * self.num_levels
            vote_identifiers, source = self._vote(context, beam_entries, raw_samples, use_level,
                                                  spec.vote_pool_size)
            if vote_identifiers:
                loglik, fused = self.decoder.score_identifiers(context, vote_identifiers,
                                                               use_level)
                for index, identifier in enumerate(vote_identifiers):
                    item = self.trie.item_of(identifier)
                    if item is not None:
                        vote_entries.append(PoolEntry(identifier=identifier, item=item,
                                                      loglik=float(loglik[index].item()),
                                                      fused=float(fused[index].item()),
                                                      source=source))

        pool = build_pool(self.trie, beam_entries, vote_entries)
        pool.sort(key=lambda entry: entry.fused, reverse=True)
        before = len(pool)
        best_prefix = beam[0].prefix if beam else ()
        pool = backfill_pool(self.trie, pool, best_prefix, self.search.list_length)
        terminal_scores = None
        if use_terminal and pool:
            terminal_scores = self.terminal_scores(context, pool)
        items = rank_pool(pool, self.num_levels, use_terminal, terminal_scores,
                          self.search.rerank_mix)
        return DecodeResult(
            items=items[:self.search.list_length], pool=pool, schedule=schedule,
            decoded_tokens=decoded_tokens, verifier_calls=verifier_calls, pool_size=before,
            backfilled=before < self.search.list_length, terminal_scores=terminal_scores,
            vote_identifiers=vote_identifiers, sample_identifiers=raw_samples,
            level_prefixes=level_prefixes,
        )

    def _vote(self, context: RequestContext, beam_entries: Sequence[PoolEntry],
              raw_samples: Sequence[Tuple[int, ...]], use_level: bool, top_k: int):
        mode = self.search.voting_mode
        if mode == "pool":
            # Ablation "voting -> pooling and reranking only": the samples join the pool as-is.
            unique = list(dict.fromkeys(tuple(sample) for sample in raw_samples))
            return unique, "sample"
        decodes: List[Tuple[int, ...]] = []
        if beam_entries:
            decodes.append(beam_entries[0].identifier)
        decodes.extend(raw_samples)
        log_likelihoods, _ = self.decoder.score_identifiers(context, decodes, False)
        if use_level:
            verifier_log_sigma = torch.nn.functional.logsigmoid(
                self.decoder.verifier_logits(context, decodes, self.num_levels - 1))
        else:
            verifier_log_sigma = torch.zeros(len(decodes), device=self.device)
        if mode == "identifier":
            weights = decode_weights(log_likelihoods, verifier_log_sigma, self.num_levels,
                                     self.search.vote_sharpness, self.search.fusion_weight)
            voted = identifier_vote(decodes, weights, top_k)
        else:
            voted = consistency_vote(
                trie=self.trie, identifiers=decodes, log_likelihoods=log_likelihoods,
                verifier_log_sigma=verifier_log_sigma, level_sizes=self.space.level_sizes,
                num_levels=self.num_levels, sharpness=self.search.vote_sharpness,
                fusion_weight=self.search.fusion_weight, epsilon=self.search.vote_epsilon,
                top_k=top_k, exact=self.search.exact_vote_projection)
        return [identifier for _, identifier in voted], "vote"

    def _decode_self_consistency(self, request: PreparedRequest, spec: DecodeSpec,
                                 generator: Optional[torch.Generator]) -> DecodeResult:
        context = request.context
        schedule = beam_schedule(spec.beam, self.num_levels, spec.contraction,
                                 self.search.min_beam)
        decodes = []
        level_prefixes: List[List[Tuple[int, ...]]] = []
        for _ in range(max(1, spec.samples)):
            _, completions, prefixes, _ = self._beam_search(context, spec, schedule, False,
                                                            True, generator)
            level_prefixes = prefixes
            final = completions[:schedule[self.num_levels - 1]]
            decodes.append([(hypothesis.prefix, hypothesis.loglik) for hypothesis in final])
        ranked = majority_vote(decodes)
        pool = []
        for identifier, votes, mean_loglik in ranked:
            item = self.trie.item_of(identifier)
            if item is not None:
                pool.append(PoolEntry(identifier=identifier, item=item, loglik=mean_loglik,
                                      fused=mean_loglik, source="beam"))
        before = len(pool)
        order = [entry.item for entry in pool]
        best_prefix = pool[0].identifier[:-1] if pool else ()
        pool = backfill_pool(self.trie, pool, best_prefix, self.search.list_length)
        order.extend(entry.item for entry in pool[before:])
        return DecodeResult(
            items=order[:self.search.list_length], pool=pool, schedule=schedule,
            decoded_tokens=sum(schedule) * max(1, spec.samples), verifier_calls=0,
            pool_size=before, backfilled=before < self.search.list_length,
            level_prefixes=level_prefixes,
        )

    def terminal_scores(self, context: RequestContext, pool: Sequence[PoolEntry]) -> torch.Tensor:
        items = torch.tensor([entry.item for entry in pool], dtype=torch.long, device=self.device)
        state = context.state.expand(len(pool), -1)
        return self.terminal_verifier(state, self.content[items], items)

    def run(self, history: Sequence[int], spec: DecodeSpec,
            generator: Optional[torch.Generator] = None) -> DecodeResult:
        return self.decode(self.prepare(history, with_features=False), spec, generator)
