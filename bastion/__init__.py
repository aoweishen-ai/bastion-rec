"""BASTION: budget-aware adaptive test-time compute for semantic-ID generative recommendation,
with a model-agnostic benchmark (``bastion.bench``)."""
from .config import Config, dataset_config, paper_config, smoke_config

__version__ = "0.2.0"

__all__ = ["Config", "dataset_config", "paper_config", "smoke_config", "__version__"]
