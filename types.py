"""
Core data types for the scaled-up SSN.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Conn:
    """Stores the full weight matrix and RF metadata."""
    W: np.ndarray                   # (N_total, N_total) weight matrix
    C_raw: np.ndarray               # (N_per_type, N_per_type) raw correlation matrix
    n_per_type: int                 # neurons per population type
    pop_names: tuple[str, ...]      # ("E", "I") or ("E", "P", "S", "V")
    rfs: np.ndarray                 # (N_per_type, H, W) receptive field bank
    rf_index: dict                  # index_map from build_rf_bank

    def pop_slice(self, pop: str) -> slice:
        idx = self.pop_names.index(pop)
        return slice(idx * self.n_per_type, (idx + 1) * self.n_per_type)


@dataclass(frozen=True)
class SimResult:
    """Stores simulation output."""
    rates: dict[str, np.ndarray]        # pop_name -> (N_per_type,) steady-state rates
    membrane: dict[str, np.ndarray]     # pop_name -> (N_per_type,) membrane potentials
    rates_history: dict[str, np.ndarray] | None = None  # pop_name -> (T, N_per_type)

    def pop_rate(self, pop: str) -> np.ndarray:
        return self.rates[pop]

    def pop_membrane(self, pop: str) -> np.ndarray:
        return self.membrane[pop]
