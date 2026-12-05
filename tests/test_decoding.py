import math
from collections import Counter

import numpy as np
import torch

from bastion.inference.beam import ConstrainedDecoder, Hypothesis, gumbel_with_maximum
from bastion.inference.menu import beam_schedule
from bastion.inference.voting import consistency_vote, identifier_vote, majority_vote
from bastion.tokenizer.semantic_ids import IdentifierTrie, SemanticIdSpace


class TableGenerator(torch.nn.Module):
    """A fake generator whose next-codeword distribution is a fixed table of the prefix."""

    def __init__(self, space, table):
        super().__init__()
        self.space = space
        self.table = table

    def encode(self, input_ids):
        return torch.zeros(1, 1, 4), torch.ones(1, 1, dtype=torch.bool)

    def request_state(self, memory, mask):
        return torch.zeros(1, 4), torch.zeros(1, 4)

    def decode(self, memory, mask, decoder_input):
        rows = []
        for row in decoder_input.tolist():
            prefix = tuple(token - self.space.offsets[level]
                           for level, token in enumerate(row[1:]))
            logits = torch.full((self.space.vocab_size,), -30.0)
            start, end = self.space.level_slice(len(prefix))
            logits[start:end] = torch.log(torch.tensor(self.table[prefix]))
            rows.append(logits.repeat(len(row), 1))
        return torch.stack(rows)


def two_level_decoder():
    space = SemanticIdSpace(1, 2, 2)                       # two levels, two codes each
    identifiers = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    trie = IdentifierTrie(identifiers, space)
    table = {(): [0.7, 0.3], (0,): [0.9, 0.1], (1,): [0.5, 0.5]}
    decoder = ConstrainedDecoder(TableGenerator(space, table), trie, space)
    exact = {(0, 0): 0.63, (0, 1): 0.07, (1, 0): 0.15, (1, 1): 0.15}
    return decoder, exact


def test_beam_schedule_contracts():
    assert beam_schedule(32, 4, 0.55, 5) == [32, 18, 10, 6]
    assert beam_schedule(48, 4, 0.55, 5) == [48, 27, 15, 8]
    assert beam_schedule(20, 4, 1.0, 5) == [20, 20, 20, 20]


def test_gumbel_with_maximum_conditions_on_the_maximum():
    torch.manual_seed(0)
    phi = torch.tensor([[-0.1, -2.0, float("-inf"), -1.0]])
    maximum = torch.tensor([0.3])
    shifted = gumbel_with_maximum(phi, maximum)
    assert math.isclose(float(shifted.max()), 0.3, abs_tol=1e-5)
    assert shifted[0, 2] == float("-inf")


def test_stochastic_beam_samples_from_the_model():
    """Gumbel-top-k stochastic beam search with width 1 is ancestral sampling."""
    decoder, exact = two_level_decoder()
    context = decoder.encode(torch.zeros(1, 1, dtype=torch.long))
    generator = torch.Generator().manual_seed(0)
    counts = Counter()
    trials = 4000
    for _ in range(trials):
        beam = [Hypothesis((), 0.0, 0.0, 0.0)]
        beam = decoder.expand(context, beam, 0, 1, False, stochastic=True, generator=generator)
        final = decoder.expand(context, beam, 1, 1, False, stochastic=True, generator=generator)
        counts[final[0].prefix] += 1
    for identifier, probability in exact.items():
        assert abs(counts[identifier] / trials - probability) < 0.03


def test_stochastic_beam_without_replacement_top2():
    """With width 2 everywhere, the top-2 set follows sampling without replacement."""
    decoder, exact = two_level_decoder()
    context = decoder.encode(torch.zeros(1, 1, dtype=torch.long))
    generator = torch.Generator().manual_seed(1)
    first = Counter()
    trials = 4000
    for _ in range(trials):
        beam = decoder.expand(context, [Hypothesis((), 0.0, 0.0, 0.0)], 0, 2, False,
                              stochastic=True, generator=generator)
        final = decoder.expand(context, beam, 1, 2, False, stochastic=True, generator=generator)
        assert len({h.prefix for h in final}) == 2
        first[final[0].prefix] += 1
    for identifier, probability in exact.items():
        assert abs(first[identifier] / trials - probability) < 0.03


def test_deterministic_beam_is_sorted_by_likelihood():
    decoder, exact = two_level_decoder()
    context = decoder.encode(torch.zeros(1, 1, dtype=torch.long))
    beam = decoder.expand(context, [Hypothesis((), 0.0, 0.0)], 0, 2, False)
    final = decoder.expand(context, beam, 1, 10, False)
    order = [h.prefix for h in final]
    assert order == sorted(exact, key=exact.get, reverse=True)[:len(order)]
    assert math.isclose(math.exp(final[0].loglik), 0.63, rel_tol=1e-4)


def test_codeword_vote_recombines_and_stays_valid():
    space = SemanticIdSpace(2, 3, 1)
    identifiers = np.array([[0, 1, 0], [2, 2, 0], [0, 2, 0]])
    trie = IdentifierTrie(identifiers, space)
    # two decodes, neither of which is (0, 2, 0), but their per-position majority is.
    decodes = [(0, 1, 0), (2, 2, 0), (0, 2, 0)]
    weights = torch.zeros(3)
    voted = consistency_vote(trie, decodes[:2] + [(0, 2, 0)], weights, torch.zeros(3),
                             space.level_sizes, 3, 1.0, 0.0, 1e-9, top_k=1)
    assert trie.is_item(voted[0][1])
    whole = identifier_vote(decodes, torch.tensor([0.5, 0.3, 0.2]), top_k=1)
    assert whole[0][1] == (0, 1, 0)


def test_majority_vote_counts_decodes():
    ranked = majority_vote([[((1,), -1.0), ((2,), -2.0)], [((2,), -1.5)], [((3,), -0.1)]])
    assert ranked[0][0] == (2,) and ranked[0][1] == 2


def test_stochastic_beam_top1_is_exact_after_pruning():
    """Prune 3 first-level branches to 2, then take the top completion.

    Exact stochastic beam search keeps the top-1 distributed as the model (0.5, 0.25, 0.25).
    Re-sampling fresh Gumbel noise at the last level, as the original release did, gives about
    0.556 for the first item instead.
    """
    space = SemanticIdSpace(1, 3, 1)
    trie = IdentifierTrie(np.array([[0, 0], [1, 0], [2, 0]]), space)
    table = {(): [0.5, 0.25, 0.25], (0,): [1.0], (1,): [1.0], (2,): [1.0]}
    decoder = ConstrainedDecoder(TableGenerator(space, table), trie, space)
    context = decoder.encode(torch.zeros(1, 1, dtype=torch.long))
    generator = torch.Generator().manual_seed(2)
    trials = 6000
    first = Counter()
    for _ in range(trials):
        beam = decoder.expand(context, [Hypothesis((), 0.0, 0.0, 0.0)], 0, 2, False,
                              stochastic=True, generator=generator)
        final = decoder.expand(context, beam, 1, 1, False, stochastic=True, generator=generator)
        first[final[0].prefix[0]] += 1
    assert abs(first[0] / trials - 0.5) < 0.025
