"""
Plotting utilities for the scaled-up SSN.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

if TYPE_CHECKING:
    from ssn_core_complex_RF.experiments import (
        DimensionalityResult,
        OrientationTuningResult,
        SizeTuningResult,
        SurroundContrastResult,
    )

# Population display config: (short key, full name, colour)
_POP_STYLE = {
    "E": ("PYR", "#2277cc"),
    "P": ("PV",  "#cc2222"),
    "S": ("SOM", "#228822"),
    "V": ("VIP", "#ee9922"),
}


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="major", labelsize=11)


# ── RF visualisation ──────────────────────────────────────────


def plot_rf_mosaic(
    rfs: np.ndarray,
    rf_index: dict,
    n_ori_show: int = 8,
    n_phase_show: int = 4,
    loc: int = 0,
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    Show a grid of RFs for one location: orientations × phases.
    """
    n_ori = rf_index["n_orientations"]
    n_phase = rf_index["n_phases"]
    ori_step = max(1, n_ori // n_ori_show)
    phase_step = max(1, n_phase // n_phase_show)

    ori_indices = list(range(0, n_ori, ori_step))[:n_ori_show]
    phase_indices = list(range(0, n_phase, phase_step))[:n_phase_show]

    fig, axs = plt.subplots(
        len(ori_indices), len(phase_indices),
        figsize=(2 * len(phase_indices), 2 * len(ori_indices)),
    )
    if len(ori_indices) == 1:
        axs = axs[np.newaxis, :]
    if len(phase_indices) == 1:
        axs = axs[:, np.newaxis]

    orientations = rf_index["orientations"]
    phases = rf_index["phases"]

    vmax = np.max(np.abs(rfs))

    for r, oi in enumerate(ori_indices):
        for c, pi in enumerate(phase_indices):
            idx = rf_index.get((loc, oi, pi))
            ax = axs[r, c]
            if idx is not None:
                ax.imshow(rfs[idx], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                          origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"φ={phases[pi]:.1f}", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"θ={np.rad2deg(orientations[oi]):.0f}°", fontsize=9)

    fig.suptitle(f"Location {loc + 1} — Gabor RFs", fontsize=14)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()


def plot_rf_locations(
    rf_index: dict,
    image_size: int = 28,
    sigma: float = 3.5,
    rfs: np.ndarray | None = None,
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    Show the 9 RF positions on the image grid as overlapping rectangular
    patches with the actual Gabor filter rendered inside (one per location,
    using the first orientation and phase).  Falls back to dashed rectangles
    if *rfs* is not supplied.
    """
    from matplotlib.patches import Rectangle
    centers = rf_index["centers"]
    n_ori = rf_index["n_orientations"]
    n_phase = rf_index["n_phases"]
    n_loc = rf_index["n_locations"]

    half = 2.0 * sigma
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-0.5, image_size - 0.5)
    ax.set_ylim(-0.5, image_size - 0.5)
    ax.set_aspect("equal")
    ax.set_facecolor("#f0f0f0")

    for loc in range(n_loc):
        cx, cy = centers[loc]
        ori_idx = np.random.RandomState(loc).randint(0, n_ori)
        phase_idx = 0

        if rfs is not None:
            flat_idx = loc * (n_ori * n_phase) + ori_idx * n_phase + phase_idx
            gabor = rfs[flat_idx]
            extent = [cx - half, cx + half, cy - half, cy + half]
            ax.imshow(
                gabor, extent=extent, origin="lower",
                cmap="gray", alpha=0.55, interpolation="bilinear",
            )

        rect = Rectangle(
            (cx - half, cy - half), 2 * half, 2 * half,
            fill=False, edgecolor="navy", linewidth=1.8, linestyle="--",
        )
        ax.add_patch(rect)
        ax.text(cx, cy, str(loc + 1), ha="center", va="center",
                fontsize=11, fontweight="bold", color="navy")

    ax.set_xlabel("x (pixels)", fontsize=13)
    ax.set_ylabel("y (pixels)", fontsize=13)
    ax.set_title("Receptive field locations", fontsize=15)
    _style_ax(ax)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()


# ── Correlation matrix ────────────────────────────────────────


def plot_correlation_matrix(
    C: np.ndarray,
    rf_index: dict,
    title: str = "RF response correlation",
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    Plot the (N_per_type, N_per_type) correlation matrix with
    location-block boundaries overlaid.
    """
    n_loc = rf_index["n_locations"]
    n_ori = rf_index["n_orientations"]
    n_phase = rf_index["n_phases"]
    block_size = n_ori * n_phase

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(C, cmap="gray_r", vmin=0, vmax=1, origin="upper",
                   aspect="equal", interpolation="none")

    for b in range(1, n_loc):
        pos = b * block_size - 0.5
        ax.axhline(pos, color="white", linewidth=0.5, alpha=0.6)
        ax.axvline(pos, color="white", linewidth=0.5, alpha=0.6)

    ticks = [(b + 0.5) * block_size for b in range(n_loc)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(i + 1) for i in range(n_loc)], fontsize=10)
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(i + 1) for i in range(n_loc)], fontsize=10)
    ax.set_xlabel("Location", fontsize=13)
    ax.set_ylabel("Location", fontsize=13)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("[correlation]$_+$", fontsize=12)

    ax.set_title(title, fontsize=15)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()


# ── Orientation tuning ────────────────────────────────────────


def plot_orientation_tuning(
    rates: np.ndarray,
    rf_index: dict,
    loc: int = 0,
    phase: int = 0,
    title: str = "Orientation tuning",
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    Plot firing rate vs preferred orientation for neurons at one
    location and phase.
    """
    n_ori = rf_index["n_orientations"]
    n_phase = rf_index["n_phases"]
    orientations = rf_index["orientations"]

    indices = [loc * (n_ori * n_phase) + oi * n_phase + phase
               for oi in range(n_ori)]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.rad2deg(orientations), rates[indices], linewidth=2, color="#0066cc")
    ax.set_xlabel("Preferred orientation (°)", fontsize=13)
    ax.set_ylabel("Firing rate", fontsize=13)
    ax.set_title(title, fontsize=15)
    _style_ax(ax)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()


# ── Grating experiment plots ─────────────────────────────────


def plot_orientation_tuning_curves(
    result: OrientationTuningResult,
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    All-population orientation tuning curves on one figure.
    Shows response of a neuron tuned to 0° as the stimulus sweeps 0–180°.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for pname, rates in result.responses.items():
        label, colour = _POP_STYLE.get(pname, (pname, "gray"))
        ax.plot(result.orientations_deg, rates, linewidth=2.5,
                color=colour, label=label)

    ax.set_xlabel("Stimulus orientation (°)", fontsize=13)
    ax.set_ylabel("Firing rate (centre neuron)", fontsize=13)
    ax.set_title("Orientation tuning — all populations", fontsize=15)
    ax.legend(fontsize=12, frameon=False)
    _style_ax(ax)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()


def plot_size_tuning_raw(
    result: SizeTuningResult,
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    Firing rate vs grating diameter for each population (raw rates).
    Analogous to ssn_core's plot_suppression_raw.
    """
    pop_names = list(result.responses.keys())
    n_pops = len(pop_names)
    fig, axes = plt.subplots(1, n_pops, figsize=(4.5 * n_pops, 4), sharey=False)
    if n_pops == 1:
        axes = [axes]

    for i, pname in enumerate(pop_names):
        ax = axes[i]
        label, colour = _POP_STYLE.get(pname, (pname, "gray"))
        ax.plot(result.diameters_px, result.responses[pname],
                linewidth=2.5, color=colour)
        si = result.suppression_index(pname)
        ax.set_title(f"{label}  (SI = {si:.2f})", fontsize=14)
        ax.set_xlabel("Aperture diameter (px)", fontsize=12)
        if i == 0:
            ax.set_ylabel("Firing rate", fontsize=12)
        _style_ax(ax)

    fig.suptitle(
        f"Size tuning — grating at {result.orientation_deg:.0f}°",
        fontsize=15, y=1.02,
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()


def plot_size_tuning_normalised(
    result: SizeTuningResult,
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    Normalised firing rate (peak = 1) vs grating diameter, all pops overlaid.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    for pname, rates in result.responses.items():
        label, colour = _POP_STYLE.get(pname, (pname, "gray"))
        peak = rates.max()
        norm = rates / peak if peak > 1e-12 else rates
        si = result.suppression_index(pname)
        ax.plot(result.diameters_px, norm, linewidth=2.5, color=colour,
                label=f"{label} (SI={si:.2f})")

    ax.set_xlabel("Aperture diameter (px)", fontsize=13)
    ax.set_ylabel("Normalised firing rate", fontsize=13)
    ax.set_title(
        f"Size tuning (normalised) — grating at {result.orientation_deg:.0f}°",
        fontsize=15,
    )
    ax.legend(fontsize=12, frameon=False)
    ax.set_ylim(bottom=0)
    _style_ax(ax)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()


def plot_dimensionality_grating(
    result: DimensionalityResult,
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    Dimensionality comparison: 2D / 3D / 4D size tuning for each population.
    Mirrors ssn_core's plot_dimensionality.

    Layout: one row per population (E, P, S, V as available in 4D),
    each subplot overlays curves from 2D, 3D, 4D.
    """
    # Determine which populations to show (union of all dims, ordered)
    all_pops_ordered = [p for p in ("E", "P", "S", "V")
                        if any(p in result.dims[d].responses for d in result.dims)]
    n_pops = len(all_pops_ordered)

    # Colour/style per dimensionality (matches ssn_core plot_dimensionality)
    dim_style = {
        "4D": dict(linewidth=3.5, linestyle="-", zorder=1, alpha=1.0),
        "2D": dict(linewidth=1.2, linestyle="-", zorder=2, alpha=1.0),
        "3D": dict(linewidth=2.0, linestyle="--", zorder=3, alpha=1.0),
    }
    # Per-pop colour shades: (4D, 3D, 2D)
    pop_palettes = {
        "E": ("#2277cc", "#7bbcf0", "#0a1a5c"),
        "P": ("#cc2222", "#f0a0a0", "#5c0a0a"),
        "S": ("#228822", "#a0d8a0", "#0a3c0a"),
        "V": ("#ee9922", "#f5cc88", "#aa6600"),
    }
    dim_colour_idx = {"4D": 0, "3D": 1, "2D": 2}

    fig, axes = plt.subplots(n_pops, 1, figsize=(8, 3.5 * n_pops), sharex=True)
    if n_pops == 1:
        axes = [axes]

    draw_order = [d for d in ("4D", "2D", "3D") if d in result.dims]

    for row, pname in enumerate(all_pops_ordered):
        ax = axes[row]
        label, _ = _POP_STYLE.get(pname, (pname, "gray"))
        palette = pop_palettes.get(pname, ("#888", "#bbb", "#444"))

        # Normalise to max across all dimensionalities
        peaks = []
        for d in result.dims:
            r = result.dims[d].responses.get(pname)
            if r is not None:
                peaks.append(r.max())
        ref_peak = max(peaks) if peaks and max(peaks) > 1e-12 else 1.0

        for dim_label in draw_order:
            st = result.dims[dim_label]
            r = st.responses.get(pname)
            if r is None:
                continue
            colour = palette[dim_colour_idx[dim_label]]
            style = dim_style[dim_label]
            ax.plot(st.diameters_px, r / ref_peak, color=colour,
                    label=dim_label, **style)

        ax.set_ylabel(f"{label}\n(norm. rate)", fontsize=12)
        ax.set_ylim(bottom=0)
        _style_ax(ax)

        # Legend in order 4D, 3D, 2D
        handles, labels = ax.get_legend_handles_labels()
        order_map = {l: h for h, l in zip(handles, labels)}
        sorted_handles = [order_map[k] for k in ("4D", "3D", "2D") if k in order_map]
        ax.legend(handles=sorted_handles, fontsize=11, frameon=False)

    axes[-1].set_xlabel("Aperture diameter (px)", fontsize=13)
    fig.suptitle("Dimensionality comparison — grating size tuning", fontsize=15)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()


def plot_surround_coherence(
    result: SizeTuningResult,
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    Firing rate vs surround coherence (centre–surround RF correlation).

    This replots size-tuning data with the x-axis as the surround coherence
    metric instead of aperture diameter. The qualitative curve shapes should
    be preserved, validating that surround coherence is a faithful proxy for
    stimulus size — one that generalises to natural images.
    """
    coh = result.surround_coherence
    if coh is None:
        return

    pop_names = list(result.responses.keys())
    n_pops = len(pop_names)
    fig, axes = plt.subplots(1, n_pops, figsize=(4.5 * n_pops, 4), sharey=False)
    if n_pops == 1:
        axes = [axes]

    for i, pname in enumerate(pop_names):
        ax = axes[i]
        label, colour = _POP_STYLE.get(pname, (pname, "gray"))
        rates = result.responses[pname]
        si = result.suppression_index(pname)
        ax.plot(coh, rates, linewidth=2.5, color=colour, marker="o",
                markersize=4, markeredgecolor="white", markeredgewidth=0.5)
        ax.set_title(f"{label}  (SI = {si:.2f})", fontsize=14)
        ax.set_xlabel("Surround coherence", fontsize=12)
        if i == 0:
            ax.set_ylabel("Firing rate", fontsize=12)
        _style_ax(ax)

    fig.suptitle("Firing rate vs surround coherence", fontsize=15, y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()


def plot_surround_coherence_normalised(
    result: SizeTuningResult,
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    Normalised firing rate (peak = 1) vs surround coherence, all pops overlaid.
    """
    coh = result.surround_coherence
    if coh is None:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    for pname, rates in result.responses.items():
        label, colour = _POP_STYLE.get(pname, (pname, "gray"))
        peak = rates.max()
        norm = rates / peak if peak > 1e-12 else rates
        si = result.suppression_index(pname)
        ax.plot(coh, norm, linewidth=2.5, color=colour, marker="o",
                markersize=4, markeredgecolor="white", markeredgewidth=0.5,
                label=f"{label} (SI={si:.2f})")

    ax.set_xlabel("Surround coherence", fontsize=13)
    ax.set_ylabel("Normalised firing rate", fontsize=13)
    ax.set_title("Normalised rate vs surround coherence", fontsize=15)
    ax.legend(fontsize=12, frameon=False)
    ax.set_ylim(bottom=0)
    _style_ax(ax)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()


def plot_si_bar_chart(
    result: DimensionalityResult,
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    Suppression Index bar chart comparing 2D / 3D / 4D for E and P.
    """
    dim_labels = [d for d in ("2D", "3D", "4D") if d in result.dims]
    pops = ["E", "P"]
    pop_colours = {"E": "#2277cc", "P": "#cc2222"}

    x = np.arange(len(dim_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, pname in enumerate(pops):
        sis = []
        for d in dim_labels:
            st = result.dims[d]
            sis.append(st.suppression_index(pname) if pname in st.responses else 0)
        label, _ = _POP_STYLE.get(pname, (pname, "gray"))
        ax.bar(x + i * width, sis, width, label=label,
               color=pop_colours[pname], alpha=0.85)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(dim_labels, fontsize=13)
    ax.set_ylabel("Suppression Index", fontsize=13)
    ax.set_title("SI comparison across dimensionalities", fontsize=15)
    ax.legend(fontsize=12, frameon=False)
    ax.set_ylim(0, 1)
    _style_ax(ax)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()


# ── Surround contrast (iso vs cross) ─────────────────────────


def plot_surround_contrast(
    results: dict[str, "SurroundContrastResult"],
    pop: str = "E",
    save_path: str | None = None,
    interactive: bool = True,
):
    """
    Plot normalised firing rate vs surround contrast for iso/cross conditions,
    comparing multiple networks (e.g., upper vs lower visual field).

    Parameters
    ----------
    results : dict mapping label → SurroundContrastResult
        e.g. {"Upper": result_upper, "Lower": result_lower}
    pop : population to plot (default "E" for excitatory)
    """
    style_map = {
        "Upper": ("#2277cc", "-", "--"),
        "Lower": ("#228822", "-", "--"),
    }
    fallback_colours = ["#cc2222", "#ee9922", "#884488", "#cc8800"]

    fig, ax = plt.subplots(figsize=(7, 5))

    for idx, (label, res) in enumerate(results.items()):
        colour, iso_ls, cross_ls = style_map.get(
            label, (fallback_colours[idx % len(fallback_colours)], "-", "--")
        )

        iso_r = res.iso_responses[pop]
        cross_r = res.cross_responses[pop]

        if iso_r[0] > 1e-12:
            iso_norm = iso_r / iso_r[0]
            cross_norm = cross_r / cross_r[0]
        else:
            iso_norm = iso_r
            cross_norm = cross_r

        ax.plot(res.contrasts, iso_norm, color=colour, linestyle=iso_ls,
                linewidth=2.2, label=f"{label}, iso")
        ax.plot(res.contrasts, cross_norm, color=colour, linestyle=cross_ls,
                linewidth=2.2, label=f"{label}, cross")

    ax.set_xlabel("Surround contrast (%)", fontsize=13)
    ax.set_ylabel("Firing rate (norm.)", fontsize=13)
    ax.set_title("Region-specific surround suppression", fontsize=15)
    ax.legend(fontsize=11, frameon=False)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.1)
    _style_ax(ax)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if interactive:
        plt.show()
    plt.close()
