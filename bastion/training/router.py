from __future__ import annotations

import random
from typing import List, Optional, Sequence

import numpy as np
import torch

from ..config import RouterConfig
from ..inference.engine import BastionEngine
from ..inference.menu import ComputeMenu
from .ladder import LadderRecord, LoggedRecord, collect_logged, configuration_weights


def anneal_temperature(epoch: int, config: RouterConfig) -> float:
    if epoch >= config.tau_anneal_epochs:
        return config.tau_end
    span = max(1, config.tau_anneal_epochs)
    ratio = epoch / span
    return config.tau_start + ratio * (config.tau_end - config.tau_start)


def utility_loss(router, features: torch.Tensor, utilities: torch.Tensor,
                 reference: int, weights: torch.Tensor) -> torch.Tensor:
    predicted = router(features)
    gains = utilities - utilities[:, reference].unsqueeze(-1)
    return (weights.unsqueeze(0) * (predicted - gains) ** 2).mean()


def propensity_value(router, features: torch.Tensor, actions: torch.Tensor,
                     propensities: torch.Tensor, utilities: torch.Tensor,
                     normalized_costs: torch.Tensor, price: float, temperature: float,
                     floor: float) -> torch.Tensor:
    selection, _ = router.relaxed_select(features, normalized_costs, price, temperature)
    chosen = selection.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    reward = utilities - price * normalized_costs[actions]
    weight = chosen / propensities.clamp_min(floor)
    return (weight * reward).mean()


def train_router(engine: BastionEngine, router, menu: ComputeMenu,
                 ladder_records: Sequence[LadderRecord],
                 logged_requests: Sequence,
                 config: RouterConfig, price: float, device: str,
                 seed: int = 0, cutoff: int = 10, log_every: int = 0,
                 cached_logged: Optional[List[LoggedRecord]] = None) -> List[LoggedRecord]:
    optimizer = torch.optim.Adam(router.parameters(), lr=config.learning_rate)
    normalized_costs = torch.tensor(menu.normalized_costs, dtype=torch.float32, device=device)
    reference = menu.reference_index
    rng = random.Random(seed)

    ladder_features = torch.tensor(
        np.stack([record.features for record in ladder_records]), dtype=torch.float32,
        device=device) if ladder_records else torch.zeros(0, router.input_dim, device=device)
    ladder_utilities = torch.tensor(
        np.stack([record.utilities for record in ladder_records]), dtype=torch.float32,
        device=device) if ladder_records else torch.zeros(0, len(menu), device=device)

    logged_records = list(cached_logged) if cached_logged else []
    for epoch in range(config.epochs):
        temperature = anneal_temperature(epoch, config)
        if config.recollect_logged_each_epoch or not logged_records:
            router.eval()
            logged_records = collect_logged(
                engine=engine, requests=logged_requests, menu=menu, price=price,
                epsilon=config.behaviour_epsilon, seed=seed + epoch, cutoff=cutoff,
                max_requests=config.logged_max_requests)
        router.train()
        choices = [record.action for record in logged_records]
        weights = torch.tensor(configuration_weights(ladder_records, len(menu), choices),
                               dtype=torch.float32, device=device)
        logged_features = torch.tensor(
            np.stack([record.features for record in logged_records]), dtype=torch.float32,
            device=device) if logged_records else torch.zeros(0, router.input_dim, device=device)
        logged_actions = torch.tensor([record.action for record in logged_records],
                                      dtype=torch.long, device=device)
        logged_propensity = torch.tensor([record.propensity for record in logged_records],
                                         dtype=torch.float32, device=device)
        logged_utility = torch.tensor([record.utility for record in logged_records],
                                      dtype=torch.float32, device=device)

        order = list(range(ladder_features.shape[0]))
        rng.shuffle(order)
        steps = max(1, len(order) // max(1, config.batch_size))
        for step in range(steps):
            start = step * config.batch_size
            index = torch.tensor(order[start:start + config.batch_size], dtype=torch.long,
                                 device=device)
            if index.numel() == 0:
                continue
            loss = utility_loss(router, ladder_features[index], ladder_utilities[index],
                                reference, weights)
            if logged_features.shape[0] > 0:
                sample = torch.randint(0, logged_features.shape[0],
                                       (min(config.batch_size, logged_features.shape[0]),),
                                       device=device)
                estimate = propensity_value(
                    router, logged_features[sample], logged_actions[sample],
                    logged_propensity[sample], logged_utility[sample], normalized_costs,
                    price, temperature, config.propensity_floor)
                loss = loss - config.ips_weight * estimate
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if log_every and step % log_every == 0:
                print(f"[router] epoch {epoch} step {step} loss {float(loss.item()):.4f}")
    router.eval()
    return logged_records
