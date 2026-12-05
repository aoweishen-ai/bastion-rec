"""FLOP counting for one request (Table 8, "GFLOPs")."""
from __future__ import annotations


class FlopCounter:
    """Thin wrapper around ``torch.utils.flop_counter.FlopCounterMode`` (PyTorch >= 2.1)."""

    def __init__(self):
        self._mode = None
        try:
            from torch.utils.flop_counter import FlopCounterMode

            self._factory = FlopCounterMode
        except Exception:  # pragma: no cover - very old PyTorch
            self._factory = None

    def available(self) -> bool:
        return self._factory is not None

    def __enter__(self):
        if self._factory is None:
            return self
        self._mode = self._factory(display=False)
        self._mode.__enter__()
        return self

    def __exit__(self, *args):
        if self._mode is not None:
            self._mode.__exit__(*args)

    def total(self) -> float:
        if self._mode is None:
            return 0.0
        return float(self._mode.get_total_flops())
