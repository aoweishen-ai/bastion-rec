"""Staged training pipeline (Table 2) and checkpoint I/O.

Stage order in this release: 0 tokenizer, 1 generator, 3 verifier fitting, 2 compute ladder,
4 router pretraining, 5 GRPO, 6 verifier refresh, 7 GRPO. The ladder (stage 2) runs after the
verifiers are fitted because configurations with verification depth >= 1 use them; Table 2 of
the paper lists it before stage 3. See docs/differences_from_paper.md.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..config import Config
from ..data.content import encode_items
from ..data.dataset import SequentialDataset
from ..inference.engine import BastionEngine
from ..inference.menu import ComputeMenu
from ..models.backbone import SemanticIdGenerator
from ..models.factorization import fit_matrix_factorization
from ..models.router import MarginalUtilityRouter
from ..models.verifiers import HierarchicalProcessVerifier, TerminalListwiseVerifier
from ..tokenizer.semantic_ids import IdentifierTrie, SemanticIdSpace
from ..utils import ensure_dir, resolve_device, set_seed
from .generator import GeneratorBatcher, pretrain_generator
from .grpo import DualVariable, run_grpo_phase
from .ladder import LadderRecord, collect_ladder, split_requests
from .router import train_router
from .tokenizer import train_tokenizer
from .verifier import collect_verifier_samples, train_level_verifier, train_terminal_verifier

CHECKPOINT_VERSION = 2


@dataclass
class TrainedSystem:
    """Everything needed to serve BASTION and its controls.

    ``engine`` serves the post-trained system. The ``sft_*`` modules are snapshots taken after
    supervised training and the first verifier fit (stages 1 and 3); they serve the Group B
    baselines that have no budget-constrained post-training (TIGER, TIGER-BS50, TIGER-SC,
    TIGER-TV) and the "w/o BC-GRPO" ablation, together with the router as it was after stage 4.
    """
    config: Config
    dataset: SequentialDataset
    space: SemanticIdSpace
    identifiers: np.ndarray
    trie: IdentifierTrie
    generator: SemanticIdGenerator
    level_verifier: HierarchicalProcessVerifier
    terminal_verifier: TerminalListwiseVerifier
    router: MarginalUtilityRouter
    menu: ComputeMenu
    engine: BastionEngine
    dual: DualVariable
    content: torch.Tensor
    codebooks: List[torch.Tensor]
    sft_generator: SemanticIdGenerator
    sft_level_verifier: HierarchicalProcessVerifier
    sft_terminal_verifier: TerminalListwiseVerifier
    pretrained_router: MarginalUtilityRouter
    pretrained_price: float
    ladder: List[LadderRecord] = field(default_factory=list)
    log: Dict[str, object] = field(default_factory=dict)

    def sft_engine(self, router: Optional[MarginalUtilityRouter] = None) -> BastionEngine:
        engine = build_engine(self.config, self.trie, self.space, self.sft_generator,
                              self.codebooks, self.content, self.dataset.item_popularity,
                              self.menu, self.sft_level_verifier, self.sft_terminal_verifier,
                              router or self.pretrained_router)
        return engine

    def save(self, directory: str) -> str:
        ensure_dir(directory)
        path = os.path.join(directory, "system.pt")
        torch.save({
            "version": CHECKPOINT_VERSION,
            "config": self.config.to_dict(),
            "identifiers": self.identifiers,
            "disambiguation_size": self.space.disambiguation_size,
            "codebooks": [table.detach().cpu() for table in self.codebooks],
            "content": self.content.detach().cpu(),
            "item_popularity": self.dataset.item_popularity,
            "generator": self.generator.state_dict(),
            "level_verifier": self.level_verifier.state_dict(),
            "terminal_verifier": self.terminal_verifier.state_dict(),
            "router": self.router.state_dict(),
            "price": self.dual.value,
            "dual_history": self.dual.history,
            "sft_generator": self.sft_generator.state_dict(),
            "sft_level_verifier": self.sft_level_verifier.state_dict(),
            "sft_terminal_verifier": self.sft_terminal_verifier.state_dict(),
            "pretrained_router": self.pretrained_router.state_dict(),
            "pretrained_price": self.pretrained_price,
            "log": self.log,
        }, path)
        self.config.save(os.path.join(directory, "config.json"))
        return path


def build_generator(config: Config, space: SemanticIdSpace, device: str) -> SemanticIdGenerator:
    return SemanticIdGenerator(
        vocab_size=space.vocab_size,
        model_dim=config.backbone.model_dim,
        num_encoder_layers=config.backbone.num_encoder_layers,
        num_decoder_layers=config.backbone.num_decoder_layers,
        num_heads=config.backbone.num_heads,
        head_dim=config.backbone.head_dim,
        ffn_dim=config.backbone.ffn_dim,
        dropout=config.backbone.dropout,
        pad_id=space.pad_id,
        bos_id=space.bos_id,
    ).to(device)


def build_verifiers(config: Config, space: SemanticIdSpace, num_items: int, device: str):
    level = HierarchicalProcessVerifier(
        model_dim=config.backbone.model_dim, latent_dim=config.tokenizer.latent_dim,
        num_levels=space.num_levels, hidden_dim=config.verifier.level_hidden_dim).to(device)
    terminal = TerminalListwiseVerifier(
        model_dim=config.backbone.model_dim, content_dim=config.tokenizer.content_dim,
        num_items=num_items, collaborative_dim=config.verifier.collaborative_dim,
        hidden_dim=config.verifier.terminal_hidden_dim).to(device)
    return level, terminal


def build_router(config: Config, menu: ComputeMenu, device: str) -> MarginalUtilityRouter:
    return MarginalUtilityRouter(
        model_dim=config.backbone.model_dim, num_configs=len(menu),
        hidden_dim=config.router.hidden_dim,
        num_stat_features=config.router.num_stat_features).to(device)


def build_engine(config: Config, trie: IdentifierTrie, space: SemanticIdSpace, generator,
                 codebooks: Sequence[torch.Tensor], content: torch.Tensor,
                 popularity: np.ndarray, menu: ComputeMenu, level_verifier, terminal_verifier,
                 router) -> BastionEngine:
    device = resolve_device(config.device)
    return BastionEngine(
        generator=generator, trie=trie, space=space, codebooks=codebooks,
        content_embeddings=content, popularity=popularity, menu=menu,
        search_config=config.search, level_verifier=level_verifier,
        terminal_verifier=terminal_verifier, router=router, device=device,
        max_history=config.backbone.max_history_items)


def build_requests(dataset: SequentialDataset) -> List[Tuple[List[int], int]]:
    return [(history, target) for history, target in dataset.train_examples()]


def _codebook_tensors(rqvae, config: Config, space: SemanticIdSpace,
                      device: str) -> List[torch.Tensor]:
    """RQ-VAE codebooks plus a fixed random table for the disambiguation level.

    The disambiguation codes carry no semantics (they are assigned by insertion order), so the
    level verifier sees a fixed random vector for them, scaled like the learned codebooks.
    """
    tables: List[torch.Tensor] = [table.detach().to(device) for table in rqvae.codebooks]
    scale = float(torch.stack([table.std() for table in tables]).mean().item()) or 0.01
    rng = torch.Generator(device="cpu")
    rng.manual_seed(config.seed)
    disambiguation = torch.randn(space.disambiguation_size, config.tokenizer.latent_dim,
                                 generator=rng) * scale
    tables.append(disambiguation.to(device))
    return tables


def _fit_verifiers(engine: BastionEngine, config: Config,
                   requests: Sequence[Tuple[Sequence[int], int]], level_verifier,
                   terminal_verifier, device: str, steps: int, seed: int) -> None:
    level_samples, listwise_samples = collect_verifier_samples(
        engine, requests, config.verifier, seed=seed,
        max_requests=config.verifier.max_requests)
    train_level_verifier(engine, level_verifier, level_samples, config.verifier, device,
                         steps=steps, seed=seed)
    train_terminal_verifier(engine, terminal_verifier, listwise_samples, config.verifier,
                            device, steps=steps, seed=seed)
    engine.set_verifiers(level_verifier, terminal_verifier)


def _frozen_copy(module: torch.nn.Module) -> torch.nn.Module:
    clone = copy.deepcopy(module)
    clone.eval()
    for parameter in clone.parameters():
        parameter.requires_grad_(False)
    return clone


def train_system(config: Config, dataset: SequentialDataset, verbose: bool = True
                 ) -> TrainedSystem:
    device = resolve_device(config.device)
    config.device = device
    set_seed(config.seed)
    say = print if verbose else (lambda *args, **kwargs: None)
    log: Dict[str, object] = {"stage_order": []}
    order = log["stage_order"]

    say("[pipeline] stage 0: tokenizer")
    order.append("tokenizer")
    content = encode_items(dataset.item_text, config.data, config.tokenizer.content_dim, device)
    rqvae, identifiers, space = train_tokenizer(content, config.tokenizer, device, seed=config.seed)
    log["codebook_usage"] = list(getattr(rqvae, "usage", []))
    log["disambiguation_size"] = space.disambiguation_size
    trie = IdentifierTrie(identifiers, space, dataset.item_popularity)
    codebooks = _codebook_tensors(rqvae, config, space, device)
    content_tensor = torch.tensor(content, dtype=torch.float32, device=device)

    say("[pipeline] stage 1: generator pretraining")
    order.append("generator")
    generator = build_generator(config, space, device)
    batcher = GeneratorBatcher(identifiers, space, config.backbone.max_history_items, device)
    pretrain_generator(generator, batcher, dataset.train_examples(), space, config.backbone,
                       device, seed=config.seed, log_every=0)

    menu = ComputeMenu(config.menu)
    level_verifier, terminal_verifier = build_verifiers(config, space, dataset.num_items, device)
    factors = fit_matrix_factorization(
        dataset.train, dataset.num_items, config.verifier.collaborative_dim,
        config.verifier.mf_steps, config.verifier.mf_learning_rate, device)
    terminal_verifier.initialize_collaborative(factors.to(device))
    router = build_router(config, menu, device)
    engine = build_engine(config, trie, space, generator, codebooks, content_tensor,
                          dataset.item_popularity, menu, level_verifier, terminal_verifier,
                          router)

    requests = build_requests(dataset)
    ladder_requests, logged_requests = split_requests(
        requests, config.router.ladder_fraction, config.seed)

    say("[pipeline] stage 3: verifier fitting")
    order.append("verifiers")
    _fit_verifiers(engine, config, requests, level_verifier, terminal_verifier, device,
                   config.verifier.steps, config.seed)
    sft_generator = _frozen_copy(generator)
    sft_level_verifier = _frozen_copy(level_verifier)
    sft_terminal_verifier = _frozen_copy(terminal_verifier)

    say("[pipeline] stage 2: compute ladder")
    order.append("ladder")
    ladder = collect_ladder(engine, ladder_requests, menu, cutoff=max(config.eval_cutoffs),
                            max_requests=config.router.ladder_max_requests, seed=config.seed)

    say("[pipeline] stage 4: router pretraining")
    order.append("router")
    dual = DualVariable(config.grpo.dual_lambda_init, config.grpo.dual_step_size,
                        menu.normalized_target(config.grpo.target_latency_ms))
    train_router(engine, router, menu, ladder, logged_requests, config.router,
                 dual.value, device, seed=config.seed, cutoff=max(config.eval_cutoffs))
    pretrained_router = _frozen_copy(router)
    pretrained_price = dual.value

    validation = [(history, target) for _, history, target in dataset.valid_requests()]
    say("[pipeline] stage 5: budget-constrained GRPO, phase 1")
    order.append("grpo-1")
    run_grpo_phase(engine, router, menu, requests, validation, config.grpo, dual,
                   config.grpo.first_phase_steps, device, seed=config.seed,
                   cutoff=max(config.eval_cutoffs), reference=sft_generator)

    say("[pipeline] stage 6: verifier refresh")
    order.append("verifier-refresh")
    if config.grpo.first_phase_steps > 0:
        _fit_verifiers(engine, config, requests, level_verifier, terminal_verifier, device,
                       config.verifier.refresh_steps, config.seed + 1)

    say("[pipeline] stage 7: budget-constrained GRPO, phase 2")
    order.append("grpo-2")
    run_grpo_phase(engine, router, menu, requests, validation, config.grpo, dual,
                   config.grpo.second_phase_steps, device, seed=config.seed + 1,
                   cutoff=max(config.eval_cutoffs), reference=sft_generator)
    log["final_price"] = dual.value
    log["dual_history"] = dual.history

    return TrainedSystem(
        config=config, dataset=dataset, space=space, identifiers=identifiers, trie=trie,
        generator=generator, level_verifier=level_verifier,
        terminal_verifier=terminal_verifier, router=router, menu=menu, engine=engine,
        dual=dual, content=content_tensor, codebooks=codebooks, sft_generator=sft_generator,
        sft_level_verifier=sft_level_verifier, sft_terminal_verifier=sft_terminal_verifier,
        pretrained_router=pretrained_router, pretrained_price=pretrained_price,
        ladder=ladder, log=log,
    )


def load_system(directory: str, dataset: SequentialDataset,
                config: Optional[Config] = None, device: Optional[str] = None) -> TrainedSystem:
    """Rebuild a :class:`TrainedSystem` from ``<directory>/system.pt``.

    ``dataset`` must be the same preprocessed dataset the system was trained on (it is checked
    against the stored catalogue size). A different ``config`` may be passed to change serving
    settings such as ``search.*`` or the menu; model shapes come from the stored config.
    """
    path = os.path.join(directory, "system.pt")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"{path} was written by an incompatible version of this code")
    stored = Config.from_dict(payload["config"])
    if config is None:
        config = stored
    else:
        config.tokenizer = stored.tokenizer
        config.backbone = stored.backbone
        config.verifier = stored.verifier
    config.device = resolve_device(device or config.device)
    device = config.device
    identifiers = np.asarray(payload["identifiers"])
    if identifiers.shape[0] != dataset.num_items:
        raise ValueError(f"checkpoint has {identifiers.shape[0]} items, dataset has "
                         f"{dataset.num_items}; was it trained on another dataset?")
    space = SemanticIdSpace(stored.tokenizer.semantic_levels, stored.tokenizer.codebook_size,
                            int(payload["disambiguation_size"]))
    trie = IdentifierTrie(identifiers, space, dataset.item_popularity)
    menu = ComputeMenu(config.menu)
    if len(menu) != len(stored.menu):
        raise ValueError("the router was trained for a menu of a different size")
    codebooks = [table.to(device) for table in payload["codebooks"]]
    content = payload["content"].to(device)

    def restore(module, key):
        module.load_state_dict(payload[key])
        module.eval()
        return module

    generator = restore(build_generator(stored, space, device), "generator")
    sft_generator = restore(build_generator(stored, space, device), "sft_generator")
    level_verifier, terminal_verifier = build_verifiers(stored, space, dataset.num_items, device)
    restore(level_verifier, "level_verifier")
    restore(terminal_verifier, "terminal_verifier")
    sft_level, sft_terminal = build_verifiers(stored, space, dataset.num_items, device)
    restore(sft_level, "sft_level_verifier")
    restore(sft_terminal, "sft_terminal_verifier")
    router = restore(build_router(stored, menu, device), "router")
    pretrained_router = restore(build_router(stored, menu, device), "pretrained_router")
    dual = DualVariable(float(payload["price"]), stored.grpo.dual_step_size,
                        menu.normalized_target(config.grpo.target_latency_ms))
    dual.history = list(payload.get("dual_history", []))
    engine = build_engine(config, trie, space, generator, codebooks, content,
                          dataset.item_popularity, menu, level_verifier, terminal_verifier,
                          router)
    return TrainedSystem(
        config=config, dataset=dataset, space=space, identifiers=identifiers, trie=trie,
        generator=generator, level_verifier=level_verifier, terminal_verifier=terminal_verifier,
        router=router, menu=menu, engine=engine, dual=dual, content=content,
        codebooks=codebooks, sft_generator=sft_generator, sft_level_verifier=sft_level,
        sft_terminal_verifier=sft_terminal, pretrained_router=pretrained_router,
        pretrained_price=float(payload["pretrained_price"]), log=dict(payload.get("log", {})),
    )
