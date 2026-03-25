"""
Configuration dataclasses for the scaled-up SSN.

Population naming matches ssn_core:
  E = Excitatory (PYR)
  P = PV  (inhibitory)
  S = SOM (inhibitory)
  V = VIP (inhibitory)

Weight convention: w_{post}{pre} is the scalar multiplier for the
correlation-based connectivity from pre → post.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PopParams:
    """Per-population dynamics: gain k, exponent n, time constant eps."""

    k: float = 0.04
    n: float = 2.0
    eps: float = 0.05


def _default_pop() -> dict[str, PopParams]:
    """All 4 populations — k values matching ssn_core."""
    return {
        "E": PopParams(k=0.04, n=2.0, eps=1 / 20),
        "P": PopParams(k=0.04, n=2.0, eps=1 / 15),
        "S": PopParams(k=0.008, n=2.0, eps=1 / 12),
        "V": PopParams(k=0.183, n=2.0, eps=1 / 10),
    }


@dataclass(frozen=True)
class Config:
    # ── Receptive field geometry ──
    image_size: int = 28
    n_locations: int = 9
    location_spacing: float = 7.0
    n_orientations: int = 60
    n_phases: int = 7
    gabor_sigma: float = 3.5
    gabor_freq: float = 0.25
    gabor_gamma: float = 1.0

    # ── SSN dynamics ──
    trial_length: int = 2000
    dt: float = 1.0

    # ── Population parameters ──
    pop: dict[str, PopParams] = field(default_factory=_default_pop)

    # ── Connectivity weight scalars ──
    # Tuned for correlation-based connectivity with per-block spatial kernels.
    # Convention: w_{post}{pre} — the scalar for pre → post block.
    # E-P (2D core)
    w_EE: float = 15.0
    w_EP: float = 12.0
    w_PE: float = 15.0
    w_PP: float = 5.0
    # SOM related — w_SE high to drive SOM via recurrent E (no direct feedforward)
    w_SE: float = 200.0
    w_ES: float = 7.0
    w_PS: float = 7.0
    w_SP: float = 0.0
    w_SS: float = 0.0
    # VIP related
    w_VE: float = 20.0
    w_SV: float = 8.0
    w_VS: float = 0.5
    w_EV: float = 0.0
    w_PV: float = 0.0
    w_VP: float = 0.0
    w_VV: float = 0.0

    # ── Spatial profiles (Gaussian width in pixels) ──
    # Per-block spatial kernel: SOM-involved connections use sd_S (broad),
    # VIP-involved use sd_V (narrow), E-P use sd_E (moderate).
    sd_E_px: float = 7.0     # E/P spatial width (~1 location spacing)
    sd_S_px: float = 20.0    # SOM broad (~2.9 spacings, nearly uniform)
    sd_V_px: float = 2.8     # VIP narrow (~0.4 spacing, mostly same location)

    # ── Feedforward gains ──
    # Scaled to reflect the ssn_core population-size ratio (S,V : E,P ≈ 11:121).
    # Each SOM/VIP neuron receives full per-neuron drive, but there are ~11×
    # fewer of them in ssn_core, so the per-neuron gain is scaled by the ratio.
    ff_gain_E: float = 1.0
    ff_gain_P: float = 1.0
    ff_gain_S: float = 0.091  # 11/121 ≈ 0.091
    ff_gain_V: float = 0.091  # 11/121 ≈ 0.091

    @property
    def n_per_type(self) -> int:
        return self.n_locations * self.n_orientations * self.n_phases

    @property
    def pop_names(self) -> tuple[str, ...]:
        return tuple(self.pop.keys())

    @property
    def n_types(self) -> int:
        return len(self.pop)

    @property
    def N_total(self) -> int:
        return self.n_per_type * self.n_types

    def weight(self, post: str, pre: str) -> float:
        """Look up weight scalar w_{post}{pre}, defaulting to 0."""
        return getattr(self, f"w_{post}{pre}", 0.0)

    def ff_gain(self, pop: str) -> float:
        """Look up feedforward gain for population, defaulting to 1."""
        return getattr(self, f"ff_gain_{pop}", 1.0)


def default_config() -> Config:
    """Default model parameters (alias for Config())."""
    return Config()
