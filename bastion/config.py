"""Configuration dataclasses.

Every default below is the value stated in the paper (Section 5.4 and Table 5) unless the
comment next to it says otherwise. ``docs/differences_from_paper.md`` lists every place where
this release deliberately departs from the text of the paper.
"""
from __future__ import annotations

import json
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TokenizerConfig:
    content_dim: int = 768
    encoder_widths: Tuple[int, ...] = (512, 256, 128)
    latent_dim: int = 32
    semantic_levels: int = 3
    codebook_size: int = 256
    disambiguation_size: int = 64
    # If a semantic prefix holds more items than ``disambiguation_size``, identifiers would no
    # longer be unique. With ``grow_disambiguation`` the size is raised to the next power of two
    # (with a warning); without it, tokenization fails with an explicit error.
    grow_disambiguation: bool = True
    commitment_weight: float = 0.25
    steps: int = 20000
    batch_size: int = 256
    learning_rate: float = 1e-3
    kmeans_iters: int = 25
    # The paper initializes the codebooks by k-means on the first training batch (256 items).
    # With 256 codewords that places one centroid on every item, so the level-1 residuals are
    # zero and the level-2/3 codebooks start as all-zero vectors. A larger random sample avoids
    # this. Set to ``batch_size`` to recover the behaviour described in the paper.
    kmeans_init_size: int = 8192

    @property
    def num_levels(self) -> int:
        return self.semantic_levels + 1


@dataclass
class BackboneConfig:
    model_dim: int = 128
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    num_heads: int = 6
    head_dim: int = 64
    ffn_dim: int = 1024
    dropout: float = 0.1
    max_history_items: int = 20
    steps: int = 200000
    batch_size: int = 256
    learning_rate: float = 3e-3
    warmup_steps: int = 10000
    label_smoothing: float = 0.05
    weight_decay: float = 0.01


@dataclass
class RouterConfig:
    hidden_dim: int = 128
    num_stat_features: int = 4
    epochs: int = 10
    batch_size: int = 256
    learning_rate: float = 1e-3
    ladder_fraction: float = 0.2
    behaviour_epsilon: float = 0.2
    propensity_floor: float = 0.05
    ips_weight: float = 0.3          # 0 gives the "router w/o propensity term" ablation
    tau_start: float = 1.0
    tau_end: float = 0.2
    tau_anneal_epochs: int = 3
    ladder_max_requests: Optional[int] = None
    logged_max_requests: Optional[int] = None
    recollect_logged_each_epoch: bool = True


@dataclass
class VerifierConfig:
    level_hidden_dim: int = 256
    terminal_hidden_dim: int = 512
    collaborative_dim: int = 64
    prefix_rollouts: int = 8
    prefix_alpha: float = 0.5
    listwise_temperature: float = 1.0
    steps: int = 30000
    refresh_steps: int = 8000
    batch_size: int = 64
    learning_rate: float = 1e-3
    mf_steps: int = 2000
    mf_learning_rate: float = 1e-2
    max_requests: Optional[int] = None
    fitting_beam: int = 48


@dataclass
class SearchConfig:
    contraction: float = 0.55
    min_beam: int = 5
    fusion_weight: float = 0.5
    rerank_mix: float = 0.4
    sampling_temperature: float = 1.2
    vote_sharpness: float = 2.0
    pool_floor: int = 20
    vote_pool_size: int = 10
    vote_epsilon: float = 1e-9
    exact_vote_projection: bool = False
    list_length: int = 10
    # Ablation switches (Table 10). Defaults give the full system.
    level_verifier_enabled: bool = True
    terminal_verifier_enabled: bool = True
    voting_mode: str = "codeword"     # codeword | identifier | pool | off
    pool_mode: str = "pool"           # pool | truncated


@dataclass
class MenuEntry:
    name: str
    beam: int
    samples: int
    verification: int
    cost_ms: float


def default_menu() -> List[MenuEntry]:
    """Table 5 of the paper (Amazon-Beauty, one A100, batch size 1).

    These costs are reference values from the paper's hardware. The router prices them and the
    dual variable targets their mean, so on any other machine they should be re-measured with
    ``bastion-measure-costs`` and passed with ``--menu``.
    """
    return [
        MenuEntry("a1", 5, 1, 0, 7.2),
        MenuEntry("a2", 5, 1, 1, 8.3),
        MenuEntry("a3", 10, 1, 1, 9.5),
        MenuEntry("a4", 10, 1, 2, 11.0),
        MenuEntry("a5", 20, 1, 1, 12.1),
        MenuEntry("a6", 20, 1, 2, 13.6),
        MenuEntry("a7", 20, 4, 2, 17.0),
        MenuEntry("a8", 32, 1, 2, 15.3),
        MenuEntry("a9", 32, 4, 2, 18.7),
        MenuEntry("a10", 48, 1, 2, 19.8),
        MenuEntry("a11", 48, 4, 2, 23.2),
        MenuEntry("a12", 48, 8, 2, 27.9),
    ]


@dataclass
class GRPOConfig:
    group_size: int = 8
    router_temperature: float = 0.5
    clip_range: float = 0.2
    kl_weight: float = 0.02
    learning_rate: float = 5e-5
    first_phase_steps: int = 12000
    second_phase_steps: int = 4000
    dual_interval: int = 200
    dual_lambda_init: float = 0.5
    dual_step_size: float = 0.05
    advantage_epsilon: float = 1e-8
    target_latency_ms: float = 14.5
    batch_requests: int = 4
    # Number of validation requests on which the achieved mean cost is measured at each dual
    # update. ``None`` uses the whole validation split, as the original release did.
    dual_holdout_size: Optional[int] = 4096
    # Keep the router's policy-gradient term from flowing into the generator encoder, so that
    # the router parameters receive exactly the three gradients listed in Section 4.2.
    detach_router_features: bool = True


@dataclass
class DataConfig:
    name: str = "synthetic"
    root: str = "data"
    core: int = 5
    min_rating: Optional[float] = None
    max_history: int = 20
    description_words: int = 128
    amazon_category: Optional[str] = None
    # sentence-t5 (paper) or hashing (deterministic, offline; used by the smoke test)
    text_encoder: str = "sentence-t5"
    sentence_encoder: str = "sentence-transformers/sentence-t5-base"
    allow_encoder_fallback: bool = False


@dataclass
class Config:
    seed: int = 2021
    device: str = "cpu"
    output_dir: str = "runs/default"
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    menu: List[MenuEntry] = field(default_factory=default_menu)
    eval_cutoffs: Tuple[int, ...] = (5, 10)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "Config":
        return _build(cls, payload)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


def _build(cls, payload: Dict[str, Any]):
    # ``from __future__ import annotations`` turns field types into strings, so the real types
    # have to be resolved before nested dataclasses can be rebuilt.
    hints = typing.get_type_hints(cls)
    kwargs = {}
    known = {item.name for item in fields(cls)}
    unknown = set(payload) - known
    if unknown:
        raise KeyError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    for item in fields(cls):
        if item.name not in payload:
            continue
        value = payload[item.name]
        hint = hints.get(item.name)
        if is_dataclass(hint) and isinstance(value, dict):
            kwargs[item.name] = _build(hint, value)
        elif item.name == "menu":
            kwargs[item.name] = [MenuEntry(**entry) for entry in value]
        elif isinstance(value, list) and typing.get_origin(hint) is tuple:
            kwargs[item.name] = tuple(value)
        else:
            kwargs[item.name] = value
    return cls(**kwargs)


def load_menu(path: str) -> List[MenuEntry]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    entries = payload["menu"] if isinstance(payload, dict) else payload
    return [MenuEntry(**{key: entry[key] for key in ("name", "beam", "samples",
                                                     "verification", "cost_ms")})
            for entry in entries]


AMAZON_CATEGORIES = {
    # Section 5.1 names "Beauty and Personal Care" and "Video Games".
    "amazon-beauty": "Beauty_and_Personal_Care",
    "amazon-games": "Video_Games",
    # The original release loaded All_Beauty for amazon-beauty; kept available under its own name.
    "amazon-all-beauty": "All_Beauty",
}


def dataset_config(name: str, root: str = "data") -> DataConfig:
    if name.startswith("amazon:"):
        category = name.split(":", 1)[1]
        return DataConfig(name=name, root=root, core=5, max_history=20, amazon_category=category)
    presets = {
        "ml-1m": DataConfig(name="ml-1m", root=root, core=5, max_history=50),
        "ml-25m": DataConfig(name="ml-25m", root=root, core=5, min_rating=4.0, max_history=50),
        "microlens-100k": DataConfig(name="microlens-100k", root=root, core=5, max_history=20),
        "synthetic": DataConfig(name="synthetic", root=root, core=5, max_history=20,
                                text_encoder="hashing"),
    }
    for key, category in AMAZON_CATEGORIES.items():
        presets[key] = DataConfig(name=key, root=root, core=5, max_history=20,
                                  amazon_category=category)
    if name not in presets:
        raise KeyError(f"unknown dataset: {name} (choose from {sorted(presets)} or amazon:<Category>)")
    return presets[name]


def paper_config(dataset: str, root: str = "data", output_dir: str = "runs/default") -> Config:
    cfg = Config(output_dir=output_dir)
    cfg.data = dataset_config(dataset, root)
    cfg.backbone.max_history_items = cfg.data.max_history
    return cfg


def smoke_config(output_dir: str = "runs/smoke") -> Config:
    """A reduced configuration that runs end to end on CPU in well under a minute."""
    cfg = Config(output_dir=output_dir)
    cfg.device = "cpu"
    cfg.data = dataset_config("synthetic")
    cfg.tokenizer.content_dim = 64
    cfg.tokenizer.encoder_widths = (64, 48, 32)
    cfg.tokenizer.latent_dim = 16
    cfg.tokenizer.codebook_size = 16
    cfg.tokenizer.disambiguation_size = 8
    cfg.tokenizer.steps = 400
    cfg.tokenizer.batch_size = 32
    cfg.tokenizer.kmeans_iters = 5
    cfg.tokenizer.kmeans_init_size = 160
    cfg.backbone.model_dim = 32
    cfg.backbone.num_encoder_layers = 2
    cfg.backbone.num_decoder_layers = 2
    cfg.backbone.num_heads = 2
    cfg.backbone.head_dim = 16
    cfg.backbone.ffn_dim = 64
    cfg.backbone.steps = 60
    cfg.backbone.batch_size = 16
    cfg.backbone.warmup_steps = 10
    cfg.backbone.max_history_items = 8
    cfg.router.epochs = 2
    cfg.router.batch_size = 16
    cfg.router.tau_anneal_epochs = 1
    cfg.router.ladder_max_requests = 12
    cfg.router.logged_max_requests = 16
    cfg.verifier.level_hidden_dim = 32
    cfg.verifier.terminal_hidden_dim = 32
    cfg.verifier.collaborative_dim = 8
    cfg.verifier.prefix_rollouts = 2
    cfg.verifier.steps = 20
    cfg.verifier.refresh_steps = 10
    cfg.verifier.batch_size = 8
    cfg.verifier.mf_steps = 50
    cfg.verifier.max_requests = 16
    cfg.verifier.fitting_beam = 8
    cfg.search.pool_floor = 12
    cfg.search.vote_pool_size = 6
    cfg.grpo.group_size = 3
    cfg.grpo.first_phase_steps = 6
    cfg.grpo.second_phase_steps = 3
    cfg.grpo.dual_interval = 2
    cfg.grpo.batch_requests = 2
    cfg.grpo.dual_holdout_size = 32
    return cfg


def apply_overrides(cfg: Config, overrides: List[str]) -> Config:
    """Apply ``section.field=value`` overrides, e.g. ``search.voting_mode=off``."""
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"override must look like section.field=value: {override}")
        path, raw = override.split("=", 1)
        target: Any = cfg
        parts = path.split(".")
        for part in parts[:-1]:
            target = getattr(target, part)
        name = parts[-1]
        if not any(item.name == name for item in fields(target)):
            raise KeyError(f"unknown config field: {path}")
        current = getattr(target, name)
        setattr(target, name, _coerce(raw, current))
    return cfg


def _coerce(raw: str, current: Any) -> Any:
    if raw.lower() in {"none", "null"}:
        return None
    if isinstance(current, bool):
        if raw.lower() in {"1", "true", "yes"}:
            return True
        if raw.lower() in {"0", "false", "no"}:
            return False
        raise ValueError(f"expected a boolean, got {raw}")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, tuple):
        return tuple(int(part) for part in raw.split(","))
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw
