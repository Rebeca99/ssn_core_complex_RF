"""
Image preprocessing pipeline: patch extraction and PCA whitening.

Typical workflow:
    1. Load natural images (grayscale)
    2. Extract random patches of size (patch_size × patch_size)
    3. Remove DC component (subtract patch mean)
    4. PCA whiten: decorrelate and equalise variance across components
    5. Save as .npy for the SSN pipeline

Usage as standalone script:
    python -m ssn_core_complex_RF.image_preprocessing \
        --image_dir /path/to/images \
        --output patches_whitened.npy \
        --patch_size 28 \
        --n_patches 10000
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


# ── Patch extraction ──────────────────────────────────────────


def load_images_from_dir(
    image_dir: str | Path,
    grayscale: bool = True,
    max_images: int | None = None,
) -> list[np.ndarray]:
    """
    Load images from a directory. Supports common formats via matplotlib.
    Returns list of 2D arrays (grayscale) or 3D arrays (RGB).
    """
    import matplotlib.pyplot as plt

    image_dir = Path(image_dir)
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in extensions)

    if max_images is not None:
        paths = paths[:max_images]

    images = []
    for p in paths:
        img = plt.imread(str(p))
        if grayscale and img.ndim == 3:
            img = np.mean(img[..., :3], axis=-1)
        img = img.astype(np.float64)
        images.append(img)

    log.info(f"Loaded {len(images)} images from {image_dir}")
    return images


def extract_patches(
    images: list[np.ndarray],
    patch_size: int = 28,
    n_patches: int = 10000,
    seed: int | None = None,
) -> np.ndarray:
    """
    Extract random square patches from a collection of images.

    Parameters
    ----------
    images : list of 2D arrays (grayscale images, possibly different sizes)
    patch_size : side length of square patches
    n_patches : total number of patches to extract
    seed : random seed

    Returns
    -------
    patches : (n_patches, patch_size, patch_size)
    """
    rng = np.random.default_rng(seed)

    # Weight sampling probability by image area
    areas = np.array([img.shape[0] * img.shape[1] for img in images], dtype=np.float64)
    probs = areas / areas.sum()

    patches = np.zeros((n_patches, patch_size, patch_size))
    count = 0
    attempts = 0
    max_attempts = n_patches * 20

    while count < n_patches and attempts < max_attempts:
        idx = rng.choice(len(images), p=probs)
        img = images[idx]
        h, w = img.shape[:2]

        if h < patch_size or w < patch_size:
            attempts += 1
            continue

        y = rng.integers(0, h - patch_size + 1)
        x = rng.integers(0, w - patch_size + 1)
        patch = img[y : y + patch_size, x : x + patch_size]

        # Skip near-constant patches (likely background)
        if patch.std() < 1e-6:
            attempts += 1
            continue

        patches[count] = patch
        count += 1
        attempts += 1

    if count < n_patches:
        log.warning(
            f"Only extracted {count}/{n_patches} patches "
            f"(images may be too small or too uniform)"
        )
        patches = patches[:count]

    log.info(f"Extracted {count} patches of size {patch_size}×{patch_size}")
    return patches


# ── PCA whitening ─────────────────────────────────────────────


def remove_dc(patches: np.ndarray) -> np.ndarray:
    """Subtract the mean of each patch (remove DC component)."""
    flat = patches.reshape(patches.shape[0], -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    return flat.reshape(patches.shape)


def pca_whiten(
    patches: np.ndarray,
    n_components: int | None = None,
    regularisation: float = 1e-5,
) -> tuple[np.ndarray, dict]:
    """
    PCA whiten a set of image patches.

    Steps:
      1. Centre (subtract global mean across patches)
      2. Compute covariance
      3. Eigendecompose
      4. Project onto top components and scale by 1/sqrt(eigenvalue)

    Parameters
    ----------
    patches : (N, H, W) array of patches (DC already removed per patch)
    n_components : number of PCA components to keep. None = keep all.
    regularisation : added to eigenvalues to avoid division by zero.

    Returns
    -------
    whitened : (N, H, W) whitened patches
    info : dict with keys 'mean', 'eigvals', 'eigvecs', 'n_components'
    """
    N = patches.shape[0]
    D = patches[0].size
    shape = patches.shape[1:]

    flat = patches.reshape(N, D).astype(np.float64)

    # Centre across the dataset
    mean = flat.mean(axis=0)
    centred = flat - mean

    # Covariance (D × D can be large; use SVD for efficiency if D > N)
    if D <= N:
        cov = (centred.T @ centred) / (N - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # eigh returns ascending order; reverse to descending
        eigvals = eigvals[::-1]
        eigvecs = eigvecs[:, ::-1]
    else:
        # Economy SVD: work in the N×N space
        U, S, Vt = np.linalg.svd(centred, full_matrices=False)
        eigvals = (S ** 2) / (N - 1)
        eigvecs = Vt.T  # columns are eigenvectors

    if n_components is None:
        n_components = min(N, D)
    n_components = min(n_components, len(eigvals))

    eigvals_k = eigvals[:n_components]
    eigvecs_k = eigvecs[:, :n_components]

    # ZCA whitening: project to PCA space, scale by 1/sqrt(λ), project back
    # Result: pixel-space images with approximately identity covariance
    scale = 1.0 / np.sqrt(eigvals_k + regularisation)
    whitened_flat = centred @ eigvecs_k  # project to PCA space
    whitened_flat *= scale               # whiten (scale each component)
    whitened_pixel = whitened_flat @ eigvecs_k.T  # back to pixel space
    whitened = whitened_pixel.reshape(N, *shape)

    info = {
        "mean": mean.reshape(shape),
        "eigvals": eigvals_k,
        "eigvecs": eigvecs_k,
        "n_components": n_components,
        "zca_eigvecs": eigvecs_k,
        "zca_scale": scale,
    }

    log.info(
        f"PCA whitened: {N} patches, {n_components}/{D} components, "
        f"top eigenvalue ratio: {eigvals[0]/eigvals[min(n_components-1, len(eigvals)-1)]:.1f}×"
    )

    return whitened, info


def preprocess_pipeline(
    images: list[np.ndarray],
    patch_size: int = 28,
    n_patches: int = 10000,
    n_components: int | None = None,
    regularisation: float = 1e-5,
    seed: int | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Full pipeline: extract patches → remove DC → PCA whiten.

    Returns
    -------
    whitened : (n_patches, patch_size, patch_size)
    info : dict with PCA info
    """
    patches = extract_patches(images, patch_size, n_patches, seed)
    patches = remove_dc(patches)
    whitened, info = pca_whiten(patches, n_components, regularisation)
    return whitened, info


# ── CLI entry point ───────────────────────────────────────────


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(
        description="Extract and PCA-whiten image patches for SSN"
    )
    parser.add_argument("--image_dir", type=str, required=True,
                        help="Directory containing natural images")
    parser.add_argument("--output", type=str, default="patches_whitened.npy",
                        help="Output .npy file path")
    parser.add_argument("--patch_size", type=int, default=28)
    parser.add_argument("--n_patches", type=int, default=10000)
    parser.add_argument("--n_components", type=int, default=None,
                        help="PCA components to keep (default: all)")
    parser.add_argument("--regularisation", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save_info", action="store_true",
                        help="Also save PCA info as .npz")
    args = parser.parse_args()

    images = load_images_from_dir(args.image_dir)
    whitened, info = preprocess_pipeline(
        images,
        patch_size=args.patch_size,
        n_patches=args.n_patches,
        n_components=args.n_components,
        regularisation=args.regularisation,
        seed=args.seed,
    )

    np.save(args.output, whitened)
    log.info(f"Saved {whitened.shape[0]} whitened patches to {args.output}")

    if args.save_info:
        info_path = args.output.replace(".npy", "_pca_info.npz")
        np.savez(
            info_path,
            mean=info["mean"],
            eigvals=info["eigvals"],
            n_components=info["n_components"],
        )
        log.info(f"Saved PCA info to {info_path}")


if __name__ == "__main__":
    main()
