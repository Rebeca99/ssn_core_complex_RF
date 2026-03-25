"""
Diagnostics for comparing correlation structures across image sources.

The scalar weights (w_SE, w_SV, w_ES, …) were tuned for the correlation
matrix C_norm derived from synthetic (pink noise) patches.  With natural
image statistics, C_norm will have different off-diagonal structure (richer
orientation correlations, stronger cross-location coupling) and the same
scalar weights may no longer produce the desired qualitative regime.

This module provides tools to:

1. ``compare_c_norm``: Quantify structural differences between two C_norm
   matrices (e.g. synthetic vs natural) and flag potential issues.
2. ``diagnose_weight_regime``: Run a quick sanity check on the steady-state
   dynamics to verify the parameter regime still produces surround suppression.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ssn_core_complex_RF.config import Config

log = logging.getLogger(__name__)


@dataclass
class CnormComparison:
    """Summary statistics comparing two correlation matrices."""
    # Per-block (location × location) mean correlations
    ref_block_means: np.ndarray       # (n_loc, n_loc)
    test_block_means: np.ndarray      # (n_loc, n_loc)
    # Scalar summaries
    ref_mean: float
    test_mean: float
    ref_diag_mean: float              # mean of same-location blocks
    test_diag_mean: float
    ref_offdiag_mean: float           # mean of cross-location blocks
    test_offdiag_mean: float
    frobenius_diff: float             # ‖C_test − C_ref‖_F / ‖C_ref‖_F
    max_block_ratio: float            # max ratio of block means (test/ref)
    warnings: list[str]


def compare_c_norm(
    C_ref: np.ndarray,
    C_test: np.ndarray,
    cfg: Config,
    ref_label: str = "synthetic",
    test_label: str = "natural",
    ratio_warn_threshold: float = 2.0,
) -> CnormComparison:
    """
    Compare two correlation matrices and flag structural differences.

    Parameters
    ----------
    C_ref : (N, N) reference (e.g. synthetic pink noise)
    C_test : (N, N) test (e.g. natural images)
    cfg : Config (for extracting n_locations, n_per_loc)
    ratio_warn_threshold : flag block-mean ratios exceeding this value

    Returns
    -------
    CnormComparison with per-block statistics and warnings.
    """
    n_loc = cfg.n_locations
    n_per_loc = cfg.n_orientations * cfg.n_phases

    def _block_means(C: np.ndarray) -> np.ndarray:
        bm = np.zeros((n_loc, n_loc))
        for i in range(n_loc):
            for j in range(n_loc):
                si = slice(i * n_per_loc, (i + 1) * n_per_loc)
                sj = slice(j * n_per_loc, (j + 1) * n_per_loc)
                bm[i, j] = C[si, sj].mean()
        return bm

    bm_ref = _block_means(C_ref)
    bm_test = _block_means(C_test)

    diag_idx = np.arange(n_loc)
    offdiag_mask = ~np.eye(n_loc, dtype=bool)

    frob_diff = np.linalg.norm(C_test - C_ref) / max(np.linalg.norm(C_ref), 1e-12)

    safe_ref = np.where(np.abs(bm_ref) < 1e-12, 1e-12, bm_ref)
    block_ratios = bm_test / safe_ref
    max_ratio = float(np.max(np.abs(block_ratios)))

    warnings = []

    if frob_diff > 0.5:
        warnings.append(
            f"Large Frobenius distance ({frob_diff:.2f}): C_norm structure "
            f"differs substantially between {ref_label} and {test_label}. "
            f"Scalar weights likely need re-tuning."
        )

    if max_ratio > ratio_warn_threshold:
        i, j = np.unravel_index(np.argmax(np.abs(block_ratios)), block_ratios.shape)
        warnings.append(
            f"Block ({i},{j}) mean ratio = {block_ratios[i,j]:.2f}× "
            f"(threshold {ratio_warn_threshold}×). Cross-location coupling "
            f"is much stronger in {test_label}; consider reducing spatial "
            f"weight scalars or increasing inhibition."
        )

    offdiag_ref = bm_ref[offdiag_mask].mean()
    offdiag_test = bm_test[offdiag_mask].mean()
    if offdiag_ref > 1e-12 and offdiag_test / offdiag_ref > 1.5:
        warnings.append(
            f"Cross-location mean correlation is {offdiag_test/offdiag_ref:.1f}× "
            f"higher in {test_label}. This will strengthen effective surround "
            f"drive and may increase surround suppression beyond the desired regime."
        )

    result = CnormComparison(
        ref_block_means=bm_ref,
        test_block_means=bm_test,
        ref_mean=float(C_ref.mean()),
        test_mean=float(C_test.mean()),
        ref_diag_mean=float(bm_ref[diag_idx, diag_idx].mean()),
        test_diag_mean=float(bm_test[diag_idx, diag_idx].mean()),
        ref_offdiag_mean=float(offdiag_ref),
        test_offdiag_mean=float(offdiag_test),
        frobenius_diff=float(frob_diff),
        max_block_ratio=max_ratio,
        warnings=warnings,
    )

    log.info(f"C_norm comparison ({ref_label} vs {test_label}):")
    log.info(f"  {ref_label}: mean={result.ref_mean:.4f}, "
             f"diag={result.ref_diag_mean:.4f}, "
             f"offdiag={result.ref_offdiag_mean:.4f}")
    log.info(f"  {test_label}: mean={result.test_mean:.4f}, "
             f"diag={result.test_diag_mean:.4f}, "
             f"offdiag={result.test_offdiag_mean:.4f}")
    log.info(f"  Frobenius distance: {result.frobenius_diff:.4f}")
    log.info(f"  Max block-mean ratio: {result.max_block_ratio:.2f}×")
    for w in warnings:
        log.warning(f"  ⚠ {w}")
    if not warnings:
        log.info("  No structural warnings — current weights likely OK.")

    return result


def diagnose_weight_regime(
    cfg: Config,
    conn,
    n_sizes: int = 5,
) -> dict[str, float]:
    """
    Quick sanity check: run a coarse size-tuning sweep and verify
    the expected qualitative regime (E suppression, SOM monotonic, VIP
    peaks early). Returns a dict of SI values per population.

    This is useful after switching image sources or modifying weights.
    """
    from ssn_core_complex_RF.experiments import run_size_tuning

    log.info("Running quick regime diagnostic (5 sizes) ...")
    st = run_size_tuning(cfg, conn, n_sizes=n_sizes)

    sis = {}
    for pname in cfg.pop_names:
        si = st.suppression_index(pname)
        sis[pname] = si
        peak = st.responses[pname].max()
        log.info(f"  {pname}: peak={peak:.4f}, SI={si:.3f}")

    ok = True
    if "E" in sis and sis["E"] < 0.1:
        log.warning("  ⚠ E suppression too weak (SI < 0.1). "
                     "Consider increasing w_ES or w_SE.")
        ok = False
    if "S" in sis and sis["S"] > 0.3:
        log.warning("  ⚠ SOM not monotonic (SI > 0.3). "
                     "Consider increasing w_SE or sd_S_px.")
        ok = False
    if "V" in sis and sis["V"] < 0.3:
        log.warning("  ⚠ VIP not peaking early (SI < 0.3). "
                     "Consider decreasing ff_gain_V or increasing w_SV.")
        ok = False

    if ok:
        log.info("  Regime check passed: curves qualitatively correct.")
    return sis
