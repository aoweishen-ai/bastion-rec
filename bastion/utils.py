from __future__ import annotations

import json
import os
import random
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def save_json(payload: Dict[str, Any], path: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=float)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def inverse_sqrt_schedule(optimizer, warmup_steps: int):
    def fn(step: int) -> float:
        step = max(1, step)
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return (warmup_steps ** 0.5) / (step ** 0.5)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def gumbel_like(reference: torch.Tensor,
                generator: "torch.Generator | None" = None) -> torch.Tensor:
    uniform = torch.rand(reference.shape, device=reference.device, dtype=reference.dtype,
                         generator=generator).clamp(min=1e-20, max=1.0 - 1e-7)
    return -torch.log((-torch.log(uniform)).clamp_min(1e-20))


def torch_generator(seed: int, device: str) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator
