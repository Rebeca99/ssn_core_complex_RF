"""
Grating experiments for validating the scaled-up SSN before natural images.

Experiments bridge ssn_core → ssn_core_complex_RF:

1. Orientation tuning: sweep grating angle → sharp tuning at centre neuron
2. Size tuning: sweep aperture diameter → surround suppression
3. Dimensionality comparison: 2D / 3D / 4D size tuning → SOM/VIP modulation
4. Surround coherence: firing rates vs centre–surround correlation,
   providing a stimulus-size proxy that generalises to natural images
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from tqdm import tqdm

from ssn_core_complex_RF.config import Config, PopParams
from ssn_core_complex_RF.model import (
    build_connectivity,
    make_center_surround_grating,
    make_grating_stimulus,
    make_sized_grating_stimulus,
    run_simulation,
)
from ssn_core_complex_RF.receptive_fields import flat_index
from ssn_core_complex_RF.types import Conn, SimResult

log = logging.getLogger(__name__)


# ── Result containers ─────────────────────────────────────────


@dataclass
class OrientationTuningResult:
    """Orientation tuning curves for all populations."""
    orientations_deg: np.ndarray             # (n_ori,) stimulus orientations
    responses: dict[str, np.ndarray]         # pop → (n_ori,) centre-neuron rate
    membrane: dict[str, np.ndarray]          # pop → (n_ori,) centre-neuron membrane
    target_loc: int = 0
    target_phase: int = 0


@dataclass
class SizeTuningResult:
    """Size (aperture diameter) tuning for all populations."""
    diameters_px: np.ndarray                 # (n_sizes,) aperture diameters
    responses: dict[str, np.ndarray]         # pop → (n_sizes,) centre-neuron rate
    membrane: dict[str, np.ndarray]          # pop → (n_sizes,) centre-neuron membrane
    orientation_deg: float = 0.0
    target_loc: int = 0
    target_phase: int = 0
    surround_coherence: np.ndarray | None = None  # (n_sizes,) centre–surround corr

    def suppression_index(self, pop: str) -> float:
        """SI = 1 - y_largest / y_peak, matching ssn_core convention."""
        r = self.responses[pop]
        peak = r.max()
        if peak < 1e-12:
            return 0.0
        return 1.0 - r[-1] / peak


@dataclass
class DimensionalityResult:
    """Size tuning compared across 2D / 3D / 4D models."""
    dims: dict[str, SizeTuningResult] = field(default_factory=dict)


# ── Surround coherence ────────────────────────────────────────


def compute_surround_coherence(
    cfg: Config,
    rf_response: np.ndarray,
    center_loc: int = 0,
) -> float:
    """
    Pearson correlation between centre and mean-surround RF response vectors.

    For each stimulus, the RF responses at location 0 (centre) form a vector
    of length (n_ori * n_phase). The surround is the mean response across all
    other locations. The correlation between these two vectors measures how
    coherently the surround is driven relative to the centre — a proxy for
    stimulus size that generalises from gratings to natural images.

    Returns 0 when the surround is silent and ~1 when centre and surround
    are driven identically (full-field grating).
    """
    n_per_loc = cfg.n_orientations * cfg.n_phases
    n_loc = cfg.n_locations

    c_start = center_loc * n_per_loc
    r_center = rf_response[c_start : c_start + n_per_loc]

    surround = []
    for loc in range(n_loc):
        if loc == center_loc:
            continue
        s = loc * n_per_loc
        surround.append(rf_response[s : s + n_per_loc])
    r_surround = np.mean(surround, axis=0)

    std_c, std_s = np.std(r_center), np.std(r_surround)
    if std_c < 1e-12 or std_s < 1e-12:
        return 0.0
    return float(np.corrcoef(r_center, r_surround)[0, 1])


# ── Experiments ───────────────────────────────────────────────


def find_preferred_orientation(
    cfg: Config,
    conn: Conn,
    loc: int = 0,
    phase: int = 0,
) -> float:
    """Quick sweep to find the orientation that maximises E centre neuron."""
    n_ori = cfg.n_orientations
    n_phase = cfg.n_phases
    orientations = np.linspace(0, 180, 37, endpoint=False)
    best_ori, best_rate = 0.0, -1.0

    e_offset = flat_index(loc, 0, phase, n_ori, n_phase)

    for ori in orientations:
        stim = make_grating_stimulus(cfg, conn, orientation_deg=ori)
        e_drive = stim[e_offset : e_offset + n_ori * n_phase : n_phase]
        peak_drive = e_drive.max()
        if peak_drive > best_rate:
            best_rate = peak_drive
            best_ori = ori

    return best_ori


def run_orientation_tuning(
    cfg: Config,
    conn: Conn,
    n_orientations: int = 37,
    loc: int = 0,
    phase: int = 0,
) -> OrientationTuningResult:
    """
    Sweep grating orientation at full field, measure centre neuron response.
    """
    orientations = np.linspace(0, 180, n_orientations, endpoint=False)
    n_ori = cfg.n_orientations
    n_phase = cfg.n_phases
    pop_names = cfg.pop_names

    responses = {p: np.zeros(n_orientations) for p in pop_names}
    membranes = {p: np.zeros(n_orientations) for p in pop_names}

    for i, ori_deg in enumerate(tqdm(orientations, desc="Orientation sweep", leave=False)):
        stim = make_grating_stimulus(cfg, conn, orientation_deg=ori_deg)
        result = run_simulation(cfg, conn, stim, label="")

        for pi, pname in enumerate(pop_names):
            # Centre neuron: loc=loc, preferred ori closest to stimulus, phase=phase
            # Actually we want the neuron at a fixed (loc, ori, phase) — the one
            # tuned to 0° — and we sweep stimulus orientation. Its response
            # peaks when stimulus matches its preferred orientation.
            # But to see the full tuning curve, we record the BEST-responding
            # neuron at this location and phase across all orientations.
            # Better: record the neuron tuned to 0° and see how it responds.
            # For a clean tuning curve, pick neuron tuned to ~90° (middle)
            # and sweep. Let's pick ori_idx=0 (tuned to 0°) for simplicity.
            target_ori_idx = 0
            nidx = flat_index(loc, target_ori_idx, phase, n_ori, n_phase)
            responses[pname][i] = result.rates[pname][nidx]
            membranes[pname][i] = result.membrane[pname][nidx]

    return OrientationTuningResult(
        orientations_deg=orientations,
        responses=responses,
        membrane=membranes,
        target_loc=loc,
        target_phase=phase,
    )


def run_size_tuning(
    cfg: Config,
    conn: Conn,
    orientation_deg: float | None = None,
    n_sizes: int = 20,
    loc: int = 0,
    phase: int = 0,
    diameter_range: tuple[float, float] | None = None,
) -> SizeTuningResult:
    """
    Sweep grating aperture diameter, measure centre neuron response.

    This is the scaled-model analog of ssn_core's stimulus-size experiment.
    Small aperture → only centre RFs; large → all locations recruited.
    """
    if orientation_deg is None:
        log.info("Finding preferred orientation for centre E neuron ...")
        orientation_deg = find_preferred_orientation(cfg, conn, loc, phase)
        log.info(f"  Preferred orientation: {orientation_deg:.1f}°")

    if diameter_range is None:
        diameter_range = (2.0, cfg.image_size * 1.4)

    diameters = np.linspace(diameter_range[0], diameter_range[1], n_sizes)
    n_ori = cfg.n_orientations
    n_phase = cfg.n_phases
    pop_names = cfg.pop_names

    # Target neuron: closest ori to stimulus orientation
    ori_rad = np.deg2rad(orientation_deg)
    all_oris = np.linspace(0, np.pi, n_ori, endpoint=False)
    target_ori_idx = int(np.argmin(np.abs(all_oris - ori_rad)))

    responses = {p: np.zeros(n_sizes) for p in pop_names}
    membranes = {p: np.zeros(n_sizes) for p in pop_names}
    coherence = np.zeros(n_sizes)

    for i, diam in enumerate(tqdm(diameters, desc="Size sweep", leave=False)):
        stim = make_sized_grating_stimulus(
            cfg, conn, orientation_deg=orientation_deg, diameter_px=diam,
        )

        # Surround coherence: correlation between centre and surround RF drives.
        # Use the E-population slice (first n_per_type) of the feedforward drive.
        coherence[i] = compute_surround_coherence(
            cfg, stim[: cfg.n_per_type], center_loc=loc,
        )

        result = run_simulation(cfg, conn, stim, label="")

        for pname in pop_names:
            nidx = flat_index(loc, target_ori_idx, phase, n_ori, n_phase)
            responses[pname][i] = result.rates[pname][nidx]
            membranes[pname][i] = result.membrane[pname][nidx]

    return SizeTuningResult(
        diameters_px=diameters,
        responses=responses,
        membrane=membranes,
        orientation_deg=orientation_deg,
        target_loc=loc,
        target_phase=phase,
        surround_coherence=coherence,
    )


def run_dimensionality_experiment(
    cfg: Config,
    n_sizes: int = 20,
    n_synthetic: int = 5000,
    seed: int | None = None,
) -> DimensionalityResult:
    """
    Run size tuning for 2D (E+P), 3D (E+P+S), and 4D (E+P+S+V),
    each building its own connectivity (as in ssn_core).
    """
    from dataclasses import replace

    base_pop = cfg.pop
    all_pops = list(base_pop.keys())

    dim_configs = {}
    if len(all_pops) >= 4 and "V" in base_pop:
        dim_configs["4D"] = {k: base_pop[k] for k in ("E", "P", "S", "V")}
    if len(all_pops) >= 3 and "S" in base_pop:
        dim_configs["3D"] = {k: base_pop[k] for k in ("E", "P", "S")}
    dim_configs["2D"] = {k: base_pop[k] for k in ("E", "P")}

    result = DimensionalityResult()

    for dim_label, pop_dict in dim_configs.items():
        log.info(f"── {dim_label}: populations {list(pop_dict.keys())} ──")
        dim_cfg = replace(cfg, pop=pop_dict)

        log.info(f"  Building connectivity ({dim_cfg.N_total} neurons) ...")
        conn = build_connectivity(dim_cfg, n_synthetic=n_synthetic, seed=seed)

        log.info("  Running size tuning ...")
        st = run_size_tuning(dim_cfg, conn, n_sizes=n_sizes)
        result.dims[dim_label] = st

        for pname in dim_cfg.pop_names:
            si = st.suppression_index(pname)
            peak = st.responses[pname].max()
            log.info(f"    {pname}: peak={peak:.4f}, SI={si:.3f}")

    return result


# ── Surround contrast experiment ──────────────────────────────


@dataclass
class SurroundContrastResult:
    """Firing rate vs surround contrast for iso- and cross-orientation."""
    contrasts: np.ndarray                     # (n_contrasts,)
    iso_responses: dict[str, np.ndarray]      # pop → (n_contrasts,) rates
    cross_responses: dict[str, np.ndarray]    # pop → (n_contrasts,) rates
    center_ori_deg: float = 0.0
    label: str = ""


def run_surround_contrast(
    cfg: Config,
    conn: Conn,
    center_ori_deg: float = 0.0,
    n_contrasts: int = 8,
    loc: int = 0,
    phase: int = 0,
) -> SurroundContrastResult:
    """
    Sweep surround contrast for iso- and cross-orientation surrounds.

    For each surround contrast level (0% → 100%), present:
      - Iso: center and surround at same orientation
      - Cross: surround at center_ori + 90°

    Record firing rate of the centre neuron tuned to center_ori.
    """
    contrasts = np.linspace(0, 1.0, n_contrasts)
    cross_ori_deg = (center_ori_deg + 90.0) % 180.0

    n_ori = cfg.n_orientations
    n_phase = cfg.n_phases
    pop_names = cfg.pop_names

    ori_rad = np.deg2rad(center_ori_deg)
    all_oris = np.linspace(0, np.pi, n_ori, endpoint=False)
    target_ori_idx = int(np.argmin(np.abs(all_oris - ori_rad)))
    nidx = flat_index(loc, target_ori_idx, phase, n_ori, n_phase)

    iso_resp = {p: np.zeros(n_contrasts) for p in pop_names}
    cross_resp = {p: np.zeros(n_contrasts) for p in pop_names}

    for i, sc in enumerate(tqdm(contrasts, desc="Surround contrast", leave=False)):
        # Iso condition
        stim_iso = make_center_surround_grating(
            cfg, conn,
            center_ori_deg=center_ori_deg,
            surround_ori_deg=center_ori_deg,
            surround_contrast=sc,
        )
        result_iso = run_simulation(cfg, conn, stim_iso, label="")
        for p in pop_names:
            iso_resp[p][i] = result_iso.rates[p][nidx]

        # Cross condition
        stim_cross = make_center_surround_grating(
            cfg, conn,
            center_ori_deg=center_ori_deg,
            surround_ori_deg=cross_ori_deg,
            surround_contrast=sc,
        )
        result_cross = run_simulation(cfg, conn, stim_cross, label="")
        for p in pop_names:
            cross_resp[p][i] = result_cross.rates[p][nidx]

    return SurroundContrastResult(
        contrasts=contrasts * 100,  # store as percentage
        iso_responses=iso_resp,
        cross_responses=cross_resp,
        center_ori_deg=center_ori_deg,
    )
