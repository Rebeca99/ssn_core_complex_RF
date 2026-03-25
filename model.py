"""
SSN dynamics and connectivity for the scaled-up network.

The connectivity is derived from the correlation structure of Gabor RF
responses to natural image patches, following the approach of Festa et al.

Population naming matches ssn_core:
  E = Excitatory (PYR)   — excitatory
  P = PV                 — inhibitory
  S = SOM                — inhibitory
  V = VIP                — inhibitory

Key differences from ssn_core:
  - Neurons are indexed by (type, location, orientation, phase)
  - Weight matrix is built from image-driven correlations, not 1D tuning curves
  - Supports 2D (E+P), 3D (E+P+S), or 4D (E+P+S+V) via Config.pop
  - Much larger state vector (3780 per type × n_types)
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from tqdm import tqdm

from ssn_core_complex_RF.config import Config
from ssn_core_complex_RF.receptive_fields import (
    build_rf_bank,
    compute_correlation_matrix,
    generate_synthetic_patches,
    location_centers,
)
from ssn_core_complex_RF.types import Conn, SimResult


# ── Connectivity ──────────────────────────────────────────────


def build_connectivity(
    cfg: Config,
    images: np.ndarray | None = None,
    n_synthetic: int = 5000,
    seed: int | None = None,
) -> Conn:
    """
    Build the full weight matrix from image-driven correlations.

    Steps:
      1. Generate Gabor RF bank
      2. Compute RF responses to images → correlation matrix C
      3. Normalise C columns
      4. Assemble full W by tiling C with per-block weight scalars
      5. Apply sign convention: E columns positive, I columns negative

    Parameters
    ----------
    cfg : Config
    images : (N_images, H, W) array, or None to use synthetic pink noise
    n_synthetic : number of synthetic patches if images is None
    seed : random seed for synthetic patches
    """
    rfs, rf_index = build_rf_bank(
        image_size=cfg.image_size,
        n_locations=cfg.n_locations,
        location_spacing=cfg.location_spacing,
        n_orientations=cfg.n_orientations,
        n_phases=cfg.n_phases,
        sigma=cfg.gabor_sigma,
        freq=cfg.gabor_freq,
        gamma=cfg.gabor_gamma,
    )

    if images is None:
        images = generate_synthetic_patches(
            n_patches=n_synthetic,
            image_size=cfg.image_size,
            noise_type="pink",
            seed=seed,
        )

    C_raw = compute_correlation_matrix(rfs, images, rectify=True)

    # Column-normalise
    C_norm = C_raw.copy()
    col_sums = C_norm.sum(axis=0, keepdims=True)
    col_sums[col_sums == 0] = 1.0
    C_norm /= col_sums

    # Assemble full W: block structure (n_types * N_per_type) × (n_types * N_per_type)
    pop_names = cfg.pop_names
    n_types = cfg.n_types
    N = cfg.n_per_type

    # Weight scalar map: W_SCALARS[(src_type, tgt_type)] = scalar
    # src = presynaptic, tgt = postsynaptic
    W_SCALARS = _build_weight_scalar_map(cfg)

    # Spatial profile kernels keyed by POSTSYNAPTIC type.
    # Mirrors ssn_core: SOM receives from broad area (sd_S), VIP from narrow (sd_V).
    # No re-normalization — broad profiles naturally accumulate more input,
    # which is exactly the mechanism that makes SOM grow with stimulus size.
    spatial_kernels = _build_spatial_kernels(cfg)

    W = np.zeros((n_types * N, n_types * N))
    for si, src in enumerate(pop_names):
        for ti, tgt in enumerate(pop_names):
            scale = W_SCALARS.get((src, tgt), 0.0)
            src_sl = slice(si * N, (si + 1) * N)
            tgt_sl = slice(ti * N, (ti + 1) * N)
            # Convention: W[post, pre] so that dx/dt = W @ y + input
            # Kernel width depends on the connection type: SOM-involved
            # connections are broad, VIP-involved are narrow.
            W[tgt_sl, src_sl] = scale * C_norm * spatial_kernels[(src, tgt)]

    # Sign convention: inhibitory populations (P, S, V) get negative columns
    for si, src in enumerate(pop_names):
        if src != "E":
            src_sl = slice(si * N, (si + 1) * N)
            W[:, src_sl] *= -1

    return Conn(
        W=W,
        C_raw=C_raw,
        n_per_type=N,
        pop_names=pop_names,
        rfs=rfs,
        rf_index=rf_index,
    )


def _build_spatial_kernels(cfg: Config) -> dict[tuple[str, str], np.ndarray]:
    """
    Build per-block spatial Gaussian kernels (N_per_type × N_per_type).

    The spatial width for each (pre, post) block follows ssn_core:
    - Any connection involving SOM uses sd_S (broad) — SOM accumulates
      broadly and projects broadly (surround suppression).
    - Connections involving VIP (but not SOM) use sd_V (narrow) — VIP
      only receives from / projects to nearby neurons.
    - E-P connections use sd_E (moderate).
    """
    centers = location_centers(cfg.n_locations, cfg.location_spacing, cfg.image_size)
    n_loc = cfg.n_locations
    n_per_loc = cfg.n_orientations * cfg.n_phases

    sigma_pop = {
        "E": cfg.sd_E_px,
        "P": cfg.sd_E_px,
        "S": cfg.sd_S_px,
        "V": cfg.sd_V_px,
    }

    # Precompute location-pair squared distances
    loc_dist_sq = np.zeros((n_loc, n_loc))
    for i in range(n_loc):
        for j in range(n_loc):
            dy = centers[i][0] - centers[j][0]
            dx = centers[i][1] - centers[j][1]
            loc_dist_sq[i, j] = dy * dy + dx * dx

    # Cache unique sigma→kernel so identical kernels are shared
    _cache: dict[float, np.ndarray] = {}

    def _kernel_for_sigma(sigma: float) -> np.ndarray:
        if sigma in _cache:
            return _cache[sigma]
        loc_k = np.exp(-loc_dist_sq / (2.0 * sigma * sigma))
        N = cfg.n_per_type
        k = np.zeros((N, N))
        for i in range(n_loc):
            for j in range(n_loc):
                si = slice(i * n_per_loc, (i + 1) * n_per_loc)
                sj = slice(j * n_per_loc, (j + 1) * n_per_loc)
                k[si, sj] = loc_k[i, j]
        _cache[sigma] = k
        return k

    kernels: dict[tuple[str, str], np.ndarray] = {}
    for pre in cfg.pop_names:
        for post in cfg.pop_names:
            if "S" in (pre, post):
                sigma = cfg.sd_S_px
            elif "V" in (pre, post):
                sigma = cfg.sd_V_px
            else:
                sigma = cfg.sd_E_px
            kernels[(pre, post)] = _kernel_for_sigma(sigma)

    return kernels


def _build_weight_scalar_map(cfg: Config) -> dict[tuple[str, str], float]:
    """Extract weight scalars from config for all (pre, post) pairs."""
    mapping = {}
    for pre in cfg.pop_names:
        for post in cfg.pop_names:
            val = cfg.weight(post, pre)
            if val != 0.0:
                mapping[(pre, post)] = val
    return mapping


# ── SSN Dynamics ──────────────────────────────────────────────


def activation(x: np.ndarray, k: float, n: float) -> np.ndarray:
    """Power-law activation: y = k * [x]_+^n"""
    return k * np.power(np.maximum(x, 0.0), n)


def run_simulation(
    cfg: Config,
    conn: Conn,
    stimulus: np.ndarray,
    label: str = "",
    record_history: bool = False,
) -> SimResult:
    """
    Run SSN dynamics to steady state.

    Parameters
    ----------
    cfg : Config
    conn : Conn
    stimulus : (N_total,) external input current to all neurons
    label : str, progress bar label
    record_history : if True, store full time course

    Returns
    -------
    SimResult with steady-state rates and membrane potentials.
    """
    N_total = cfg.N_total
    pop_names = cfg.pop_names
    n_types = cfg.n_types
    N = cfg.n_per_type
    dt = cfg.dt

    X = np.zeros(N_total)   # membrane potential
    Y = np.zeros(N_total)   # firing rate

    # Per-neuron time constants and activation params
    eps = np.zeros(N_total)
    k_arr = np.zeros(N_total)
    n_arr = np.zeros(N_total)

    for ti, pname in enumerate(pop_names):
        sl = slice(ti * N, (ti + 1) * N)
        p = cfg.pop[pname]
        eps[sl] = p.eps
        k_arr[sl] = p.k
        n_arr[sl] = p.n

    history = [] if record_history else None

    for t in tqdm(range(cfg.trial_length), desc=label, leave=False):
        input_current = conn.W @ Y + stimulus
        X += dt * (-X + input_current) * eps
        Y = activation(X, k_arr, n_arr)
        if record_history:
            history.append(Y.copy())

    # Extract per-population results
    rates = {}
    membrane = {}
    for ti, pname in enumerate(pop_names):
        sl = slice(ti * N, (ti + 1) * N)
        rates[pname] = Y[sl].copy()
        membrane[pname] = X[sl].copy()

    hist_dict = None
    if record_history:
        H = np.array(history)  # (T, N_total)
        hist_dict = {}
        for ti, pname in enumerate(pop_names):
            sl = slice(ti * N, (ti + 1) * N)
            hist_dict[pname] = H[:, sl]

    return SimResult(rates=rates, membrane=membrane, rates_history=hist_dict)


# ── Stimulus construction ─────────────────────────────────────


def make_grating_stimulus(
    cfg: Config,
    conn: Conn,
    orientation_deg: float,
    contrast: float = 1.0,
    spatial_freq: float | None = None,
    phase: float = 0.0,
) -> np.ndarray:
    """
    Create a drifting/static grating stimulus and compute the
    feedforward drive to all neurons.

    Parameters
    ----------
    orientation_deg : float
        Grating orientation in degrees [0, 180).
    contrast : float
        Grating contrast (amplitude).
    spatial_freq : float or None
        Cycles/pixel. Defaults to cfg.gabor_freq (matched to RFs).
    phase : float
        Grating spatial phase in radians.

    Returns
    -------
    drive : (N_total,) feedforward input to each neuron.
    """
    if spatial_freq is None:
        spatial_freq = cfg.gabor_freq

    theta = np.deg2rad(orientation_deg)
    size = cfg.image_size

    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    cx, cy = (size - 1) / 2, (size - 1) / 2
    x = x - cx
    y = y - cy

    x_theta = x * np.cos(theta) + y * np.sin(theta)
    grating = contrast * np.cos(2 * np.pi * spatial_freq * x_theta + phase)

    flat_rfs = conn.rfs.reshape(conn.n_per_type, -1)
    flat_grating = grating.ravel()
    rf_response = flat_rfs @ flat_grating  # (N_per_type,)
    rf_response = np.maximum(rf_response, 0.0)

    # Per-population feedforward gain (SOM/VIP get weaker direct drive)
    drive = np.concatenate(
        [cfg.ff_gain(p) * rf_response for p in cfg.pop_names]
    )
    return drive


def make_sized_grating_stimulus(
    cfg: Config,
    conn: Conn,
    orientation_deg: float,
    diameter_px: float,
    contrast: float = 1.0,
    spatial_freq: float | None = None,
    phase: float = 0.0,
) -> np.ndarray:
    """
    Create a grating viewed through a circular aperture of given diameter.

    This is the scaled-model analog of varying stimulus size in ssn_core:
    small diameter → only centre RFs respond; large → all locations respond.

    Parameters
    ----------
    orientation_deg : grating orientation in degrees [0, 180)
    diameter_px : diameter of the circular aperture in pixels,
                  centred on the image. Range [0, image_size*sqrt(2)].
    contrast : grating amplitude
    spatial_freq : cycles/pixel (default: matched to RFs)
    phase : grating spatial phase in radians

    Returns
    -------
    drive : (N_total,) feedforward input to each neuron.
    """
    if spatial_freq is None:
        spatial_freq = cfg.gabor_freq

    theta = np.deg2rad(orientation_deg)
    size = cfg.image_size
    radius = diameter_px / 2.0

    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    cx, cy = (size - 1) / 2, (size - 1) / 2
    x = x - cx
    y = y - cy

    x_theta = x * np.cos(theta) + y * np.sin(theta)
    grating = contrast * np.cos(2 * np.pi * spatial_freq * x_theta + phase)

    # Circular aperture mask (soft edge with 1-pixel cosine ramp)
    dist = np.sqrt(x ** 2 + y ** 2)
    mask = np.clip((radius - dist) / max(1.0, 0.05 * radius), 0, 1)
    windowed = grating * mask

    flat_rfs = conn.rfs.reshape(conn.n_per_type, -1)
    rf_response = flat_rfs @ windowed.ravel()
    rf_response = np.maximum(rf_response, 0.0)

    drive = np.concatenate(
        [cfg.ff_gain(p) * rf_response for p in cfg.pop_names]
    )
    return drive


def make_center_surround_grating(
    cfg: Config,
    conn: Conn,
    center_ori_deg: float,
    surround_ori_deg: float,
    surround_contrast: float,
    center_contrast: float = 1.0,
    center_loc: int = 0,
    spatial_freq: float | None = None,
    phase: float = 0.0,
) -> np.ndarray:
    """
    Create a center+surround grating stimulus for iso/cross suppression
    experiments (Festa et al. / Abballe & Asari style).

    To avoid RF-overlap contamination, the drive is computed per-location:
      - Center location neurons: respond to a full-field grating at center_ori
      - Surround location neurons: respond to a full-field grating at
        surround_ori, scaled by surround_contrast

    This ensures the center neuron's direct feedforward drive is constant
    regardless of surround contrast; only the recurrent input changes.

    Parameters
    ----------
    center_ori_deg : orientation of center grating (degrees)
    surround_ori_deg : orientation of surround grating (degrees)
    surround_contrast : contrast of the surround grating [0, 1]
    center_contrast : contrast of the center grating (default 1.0)
    center_loc : index of the center location (default 0)
    spatial_freq : cycles/pixel (default: matched to RFs)
    phase : grating spatial phase in radians

    Returns
    -------
    drive : (N_total,) feedforward input to each neuron.
    """
    if spatial_freq is None:
        spatial_freq = cfg.gabor_freq

    size = cfg.image_size
    n_per_loc = cfg.n_orientations * cfg.n_phases
    N = cfg.n_per_type
    flat_rfs = conn.rfs.reshape(N, -1)

    def _grating_image(ori_deg: float, contrast: float) -> np.ndarray:
        theta = np.deg2rad(ori_deg)
        y, x = np.mgrid[0:size, 0:size].astype(np.float64)
        cx, cy = (size - 1) / 2, (size - 1) / 2
        x_theta = (x - cx) * np.cos(theta) + (y - cy) * np.sin(theta)
        return contrast * np.cos(2 * np.pi * spatial_freq * x_theta + phase)

    center_img = _grating_image(center_ori_deg, center_contrast)
    surround_img = _grating_image(surround_ori_deg, surround_contrast)

    center_resp = flat_rfs @ center_img.ravel()
    surround_resp = flat_rfs @ surround_img.ravel()

    rf_response = np.zeros(N)
    for loc in range(cfg.n_locations):
        sl = slice(loc * n_per_loc, (loc + 1) * n_per_loc)
        if loc == center_loc:
            rf_response[sl] = center_resp[sl]
        else:
            rf_response[sl] = surround_resp[sl]

    rf_response = np.maximum(rf_response, 0.0)

    drive = np.concatenate(
        [cfg.ff_gain(p) * rf_response for p in cfg.pop_names]
    )
    return drive


def make_stimulus_from_image(
    cfg: Config,
    conn: Conn,
    image: np.ndarray,
) -> np.ndarray:
    """
    Compute feedforward drive from an arbitrary image patch.

    Parameters
    ----------
    image : (H, W) array, same size as cfg.image_size

    Returns
    -------
    drive : (N_total,) feedforward input.
    """
    flat_rfs = conn.rfs.reshape(conn.n_per_type, -1)
    flat_img = image.ravel()
    rf_response = flat_rfs @ flat_img
    rf_response = np.maximum(rf_response, 0.0)
    drive = np.concatenate(
        [cfg.ff_gain(p) * rf_response for p in cfg.pop_names]
    )
    return drive
