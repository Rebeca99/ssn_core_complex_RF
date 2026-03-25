"""
Gabor receptive field generation and natural image correlation computation.

RF structure (matching Festa et al.):
  - 9 spatial locations on a 3×3 grid with overlap
  - 60 orientations spanning 0°–180° (3° steps)
  - 7 spatial phases spanning 0–2π
  - Per neuron type (E, I, ...) → replicated identically

Neuron ordering within one type:
  flat_idx = loc_idx * (n_ori * n_phase) + ori_idx * n_phase + phase_idx

Location numbering (matching the paper):
      5  4  3
      6  1  2
      7  8  9
  i.e. center=0 internally, mapped to label 1; then clockwise from right.
"""

from __future__ import annotations

import numpy as np


# ── Location grid ─────────────────────────────────────────────

# Label order from the paper: center=1, then clockwise from right
_LABEL_ORDER = [
    (0, 0),    # 1 = center
    (1, 0),    # 2 = right
    (1, 1),    # 3 = upper-right
    (0, 1),    # 4 = top
    (-1, 1),   # 5 = upper-left
    (-1, 0),   # 6 = left
    (-1, -1),  # 7 = lower-left
    (0, -1),   # 8 = bottom
    (1, -1),   # 9 = lower-right
]


def location_centers(
    n_locations: int = 9,
    spacing: float = 7.0,
    image_size: int = 28,
) -> np.ndarray:
    """
    Return (n_locations, 2) array of (cx, cy) pixel coordinates.
    Centers are placed relative to the image center.
    """
    img_cx, img_cy = (image_size - 1) / 2, (image_size - 1) / 2
    centers = np.zeros((n_locations, 2))
    for i in range(n_locations):
        dx, dy = _LABEL_ORDER[i]
        centers[i] = (img_cx + dx * spacing, img_cy - dy * spacing)
    return centers


# ── Gabor filter ──────────────────────────────────────────────


def gabor_filter(
    size: int,
    cx: float,
    cy: float,
    theta: float,
    phi: float,
    sigma: float,
    freq: float,
    gamma: float = 1.0,
) -> np.ndarray:
    """
    Generate a 2D Gabor filter on a (size, size) grid.

    Parameters
    ----------
    size : int
        Image/patch side length in pixels.
    cx, cy : float
        Center of the Gabor in pixel coordinates.
    theta : float
        Orientation in radians.
    phi : float
        Spatial phase in radians.
    sigma : float
        Gaussian envelope width (pixels).
    freq : float
        Spatial frequency (cycles / pixel).
    gamma : float
        Aspect ratio of the Gaussian envelope.
    """
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    x = x - cx
    y = y - cy

    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)

    envelope = np.exp(-(x_theta ** 2 + gamma ** 2 * y_theta ** 2) / (2 * sigma ** 2))
    carrier = np.cos(2 * np.pi * freq * x_theta + phi)

    g = envelope * carrier
    norm = np.linalg.norm(g)
    if norm > 0:
        g /= norm
    return g


# ── Full RF bank ──────────────────────────────────────────────


def build_rf_bank(
    image_size: int = 28,
    n_locations: int = 9,
    location_spacing: float = 7.0,
    n_orientations: int = 60,
    n_phases: int = 7,
    sigma: float = 3.5,
    freq: float = 0.25,
    gamma: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """
    Build the full bank of Gabor receptive fields for one neuron type.

    Returns
    -------
    rfs : ndarray, shape (N_per_type, image_size, image_size)
        N_per_type = n_locations * n_orientations * n_phases
    index_map : dict
        Maps (loc, ori_idx, phase_idx) → flat neuron index.
        Also contains 'orientations' (rad), 'phases' (rad), 'centers' arrays.
    """
    centers = location_centers(n_locations, location_spacing, image_size)
    orientations = np.linspace(0, np.pi, n_orientations, endpoint=False)
    phases = np.linspace(0, 2 * np.pi, n_phases, endpoint=False)

    N = n_locations * n_orientations * n_phases
    rfs = np.zeros((N, image_size, image_size))
    index_map = {
        "centers": centers,
        "orientations": orientations,
        "phases": phases,
        "n_locations": n_locations,
        "n_orientations": n_orientations,
        "n_phases": n_phases,
    }

    idx = 0
    for loc in range(n_locations):
        cx, cy = centers[loc]
        for oi in range(n_orientations):
            for pi in range(n_phases):
                rfs[idx] = gabor_filter(
                    image_size, cx, cy, orientations[oi], phases[pi],
                    sigma, freq, gamma,
                )
                index_map[(loc, oi, pi)] = idx
                idx += 1

    return rfs, index_map


def flat_index(loc: int, ori: int, phase: int, n_ori: int, n_phase: int) -> int:
    """Convert (location, orientation, phase) tuple to flat index."""
    return loc * (n_ori * n_phase) + ori * n_phase + phase


# ── Correlation from images ───────────────────────────────────


def compute_response_matrix(
    rfs: np.ndarray,
    images: np.ndarray,
) -> np.ndarray:
    """
    Compute neuron responses to a batch of image patches.

    Parameters
    ----------
    rfs : (N_neurons, H, W)
    images : (N_images, H, W)

    Returns
    -------
    responses : (N_images, N_neurons)
    """
    flat_rfs = rfs.reshape(rfs.shape[0], -1)       # (N, H*W)
    flat_imgs = images.reshape(images.shape[0], -1)  # (M, H*W)
    return flat_imgs @ flat_rfs.T                     # (M, N)


def compute_correlation_matrix(
    rfs: np.ndarray,
    images: np.ndarray,
    rectify: bool = True,
) -> np.ndarray:
    """
    Compute pairwise correlation of RF responses across an image ensemble.

    Parameters
    ----------
    rfs : (N_neurons, H, W)
    images : (N_images, H, W)
    rectify : bool
        If True, take [correlation]+ (clamp negatives to 0).

    Returns
    -------
    C : (N_neurons, N_neurons) correlation matrix
    """
    responses = compute_response_matrix(rfs, images)
    C = np.corrcoef(responses.T)
    np.fill_diagonal(C, 0.0)
    if rectify:
        np.maximum(C, 0, out=C)
    return C


# ── Synthetic image patches (for testing without real data) ───


def generate_synthetic_patches(
    n_patches: int = 5000,
    image_size: int = 28,
    noise_type: str = "pink",
    seed: int | None = None,
) -> np.ndarray:
    """
    Generate synthetic image patches with spatial correlations.
    'pink' noise has 1/f power spectrum, mimicking natural image statistics.

    Returns
    -------
    patches : (n_patches, image_size, image_size)
    """
    rng = np.random.default_rng(seed)

    if noise_type == "white":
        return rng.standard_normal((n_patches, image_size, image_size))

    # 1/f (pink) noise via frequency-domain filtering
    freqs_x = np.fft.fftfreq(image_size)
    freqs_y = np.fft.fftfreq(image_size)
    FX, FY = np.meshgrid(freqs_x, freqs_y)
    radius = np.sqrt(FX ** 2 + FY ** 2)
    radius[0, 0] = 1.0  # avoid division by zero
    filt = 1.0 / radius
    filt[0, 0] = 0.0

    patches = np.zeros((n_patches, image_size, image_size))
    for i in range(n_patches):
        white = rng.standard_normal((image_size, image_size))
        ft = np.fft.fft2(white)
        pink = np.real(np.fft.ifft2(ft * filt))
        pink -= pink.mean()
        std = pink.std()
        if std > 0:
            pink /= std
        patches[i] = pink

    return patches
