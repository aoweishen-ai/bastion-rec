"""Trie-constrained decoding over semantic identifiers (Sections 3.3, 4.3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..tokenizer.semantic_ids import IdentifierTrie, SemanticIdSpace
from ..utils import gumbel_like

NEG_INF = float("-inf")


@dataclass
class RequestContext:
    memory: torch.Tensor
    memory_mask: torch.Tensor
    state: torch.Tensor
    mean_state: torch.Tensor


@dataclass
class Hypothesis:
    prefix: Tuple[int, ...]
    loglik: float
    fused: float
    # Perturbed log-probability of the prefix under Gumbel-top-k stochastic beam search.
    perturbed: float = 0.0


def gumbel_with_maximum(phi: torch.Tensor, maximum: torch.Tensor,
                        generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Sample Gumbel(phi) perturbations conditioned on their row maximum being ``maximum``.

    This is the truncated-Gumbel step of stochastic beam search (Kool et al., 2019, Eq. 23 and
    their numerically stable form), which makes the top-k of the perturbed prefixes an exact
    sample without replacement from the sequence model. ``phi`` holds child log-probabilities
    with ``-inf`` for infeasible children.
    """
    finite = torch.isfinite(phi)
    safe_phi = torch.where(finite, phi, torch.zeros_like(phi))
    g = safe_phi + gumbel_like(safe_phi, generator)
    g = torch.where(finite, g, torch.full_like(g, NEG_INF))
    z = g.max(dim=-1, keepdim=True).values
    t = maximum.unsqueeze(-1)
    with torch.no_grad():
        v = t - g + torch.log1p(-torch.exp((g - z).clamp(max=0.0)) + 0.0)
        shifted = t - F.relu(v) - torch.log1p(torch.exp(-v.abs()))
    return torch.where(finite, shifted, torch.full_like(shifted, NEG_INF))


class ConstrainedDecoder:
    def __init__(self, generator, trie: IdentifierTrie, space: SemanticIdSpace,
                 codebooks: Optional[List[torch.Tensor]] = None,
                 level_verifier=None, fusion_weight: float = 0.5,
                 device: str = "cpu"):
        self.generator = generator
        self.trie = trie
        self.space = space
        self.codebooks = codebooks
        self.level_verifier = level_verifier
        self.fusion_weight = fusion_weight
        self.device = device
        self.num_levels = space.num_levels
        self._allowed_cache: Dict[Tuple[int, ...], torch.Tensor] = {}

    def encode(self, input_ids: torch.Tensor) -> RequestContext:
        memory, mask = self.generator.encode(input_ids)
        last, mean = self.generator.request_state(memory, mask)
        return RequestContext(memory=memory, memory_mask=mask, state=last, mean_state=mean)

    def _decoder_inputs(self, prefixes: Sequence[Tuple[int, ...]]) -> torch.Tensor:
        rows = [[self.space.bos_id] + self.space.tokens(prefix) for prefix in prefixes]
        return torch.tensor(rows, dtype=torch.long, device=self.device)

    def _teacher_forced_logits(self, context: RequestContext,
                               identifiers: Sequence[Tuple[int, ...]]) -> torch.Tensor:
        rows = [[self.space.bos_id] + self.space.tokens(identifier)[:-1]
                for identifier in identifiers]
        decoder_input = torch.tensor(rows, dtype=torch.long, device=self.device)
        count = decoder_input.shape[0]
        memory = context.memory.expand(count, -1, -1)
        memory_mask = context.memory_mask.expand(count, -1)
        return self.generator.decode(memory, memory_mask, decoder_input)

    def _allowed_row(self, prefix: Tuple[int, ...], level: int) -> torch.Tensor:
        cached = self._allowed_cache.get(prefix)
        if cached is None:
            size = self.space.level_sizes[level]
            cached = torch.zeros(size, dtype=torch.bool, device=self.device)
            codes = self.trie.allowed(prefix)
            if codes:
                cached[torch.tensor(codes, dtype=torch.long, device=self.device)] = True
            if len(self._allowed_cache) > 500000:
                self._allowed_cache.clear()
            self._allowed_cache[prefix] = cached
        return cached

    def allowed_mask(self, prefixes: Sequence[Tuple[int, ...]], level: int) -> torch.Tensor:
        if not prefixes:
            return torch.zeros(0, self.space.level_sizes[level], dtype=torch.bool,
                               device=self.device)
        return torch.stack([self._allowed_row(tuple(prefix), level) for prefix in prefixes])

    def level_log_probs(self, context: RequestContext, prefixes: Sequence[Tuple[int, ...]],
                        level: int) -> torch.Tensor:
        """Trie-masked log-probabilities of the next codeword; infeasible entries are -inf."""
        decoder_input = self._decoder_inputs(prefixes)
        count = decoder_input.shape[0]
        memory = context.memory.expand(count, -1, -1)
        memory_mask = context.memory_mask.expand(count, -1)
        logits = self.generator.decode(memory, memory_mask, decoder_input)[:, -1, :]
        start, end = self.space.level_slice(level)
        level_logits = logits[:, start:end].float()
        allowed = self.allowed_mask(prefixes, level)
        level_logits = level_logits.masked_fill(~allowed, NEG_INF)
        return torch.log_softmax(level_logits, dim=-1)

    def first_level_entropy(self, context: RequestContext) -> float:
        log_probs = self.level_log_probs(context, [()], 0)[0]
        finite = torch.isfinite(log_probs)
        probs = log_probs[finite].exp()
        return float(-(probs * log_probs[finite]).sum().item())

    def _prefix_sums(self, prefixes: Sequence[Tuple[int, ...]]) -> torch.Tensor:
        latent = self.codebooks[0].shape[1]
        if not prefixes:
            return torch.zeros(0, latent, device=self.device)
        lengths = {len(prefix) for prefix in prefixes}
        if len(lengths) == 1:
            length = lengths.pop()
            codes = torch.tensor([list(prefix) for prefix in prefixes], dtype=torch.long,
                                 device=self.device).reshape(len(prefixes), length)
            total = torch.zeros(len(prefixes), latent, device=self.device)
            for level in range(length):
                total = total + self.codebooks[level][codes[:, level]]
            return total
        return torch.cat([self._prefix_sums([prefix]) for prefix in prefixes], dim=0)

    def verifier_logits(self, context: RequestContext, prefixes: Sequence[Tuple[int, ...]],
                        level: int) -> torch.Tensor:
        sums = self._prefix_sums(prefixes)
        state = context.state.expand(len(prefixes), -1)
        return self.level_verifier(level, state, sums)

    def verifier_term(self, context: RequestContext, prefixes: Sequence[Tuple[int, ...]],
                      level: int) -> torch.Tensor:
        """beta_v * eta_l * log sigma(v_l), the verifier part of the fused score (Eq. 15)."""
        weight = self.fusion_weight * ((level + 1) / self.num_levels)
        return weight * F.logsigmoid(self.verifier_logits(context, prefixes, level))

    def expand(self, context: RequestContext, beam: List[Hypothesis], level: int,
               width: int, use_verifier: bool, stochastic: bool = False,
               generator: Optional[torch.Generator] = None) -> List[Hypothesis]:
        prefixes = [item.prefix for item in beam]
        log_probs = self.level_log_probs(context, prefixes, level)
        parent = torch.tensor([item.loglik for item in beam], device=self.device)
        totals = parent.unsqueeze(-1) + log_probs
        if stochastic:
            parent_perturbed = torch.tensor([item.perturbed for item in beam], device=self.device)
            perturbed = gumbel_with_maximum(totals, parent_perturbed, generator)
        else:
            perturbed = totals
        valid = torch.isfinite(log_probs)
        indices = valid.nonzero(as_tuple=False)
        if indices.numel() == 0:
            return []
        rows = indices[:, 0].tolist()
        codes = indices[:, 1].tolist()
        candidates = [beam[row].prefix + (code,) for row, code in zip(rows, codes)]
        candidate_loglik = totals[indices[:, 0], indices[:, 1]]
        candidate_perturbed = perturbed[indices[:, 0], indices[:, 1]]
        if use_verifier:
            bonus = self.verifier_term(context, candidates, level)
            fused = candidate_loglik + bonus
            ranking = (candidate_perturbed if stochastic else candidate_loglik) + bonus
        else:
            fused = candidate_loglik
            ranking = candidate_perturbed if stochastic else candidate_loglik
        keep = min(width, fused.shape[0])
        selected = torch.topk(ranking, keep).indices.tolist()
        loglik_list = candidate_loglik.tolist()
        fused_list = fused.tolist()
        perturbed_list = candidate_perturbed.tolist()
        return [
            Hypothesis(prefix=candidates[index], loglik=loglik_list[index],
                       fused=fused_list[index], perturbed=perturbed_list[index])
            for index in selected
        ]

    def score_identifiers(self, context: RequestContext,
                          identifiers: Sequence[Tuple[int, ...]],
                          use_verifier: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        if not identifiers:
            empty = torch.zeros(0, device=self.device)
            return empty, empty
        total = self.sequence_log_probs(context, identifiers).sum(dim=1)
        if use_verifier:
            fused = total + self.verifier_term(context, list(identifiers), self.num_levels - 1)
        else:
            fused = total
        return total, fused

    def masked_distributions(self, context: RequestContext,
                             identifiers: Sequence[Tuple[int, ...]]) -> List[torch.Tensor]:
        logits = self._teacher_forced_logits(context, identifiers)
        out = []
        for level in range(self.num_levels):
            start, end = self.space.level_slice(level)
            prefixes = [tuple(identifier[:level]) for identifier in identifiers]
            allowed = self.allowed_mask(prefixes, level)
            level_logits = logits[:, level, start:end].float().masked_fill(~allowed, NEG_INF)
            out.append(torch.log_softmax(level_logits, dim=-1))
        return out

    def sequence_log_probs(self, context: RequestContext,
                           identifiers: Sequence[Tuple[int, ...]]) -> torch.Tensor:
        """Per-level log-probabilities of complete identifiers, shape (count, L)."""
        distributions = self.masked_distributions(context, identifiers)
        token_log_probs = []
        for level, log_probs in enumerate(distributions):
            codes = torch.tensor([identifier[level] for identifier in identifiers],
                                 dtype=torch.long, device=self.device)
            token_log_probs.append(log_probs.gather(-1, codes.unsqueeze(-1)).squeeze(-1))
        return torch.stack(token_log_probs, dim=1)

    def sample_identifiers(self, context: RequestContext, count: int, temperature: float,
                           generator: Optional[torch.Generator] = None
                           ) -> List[Tuple[int, ...]]:
        prefixes: List[Tuple[int, ...]] = [() for _ in range(count)]
        for level in range(self.num_levels):
            log_probs = self.level_log_probs(context, prefixes, level) / max(temperature, 1e-6)
            probs = torch.softmax(log_probs, dim=-1)
            draw = torch.multinomial(probs, 1, generator=generator).squeeze(-1).tolist()
            prefixes = [prefix + (int(code),) for prefix, code in zip(prefixes, draw)]
        return prefixes
