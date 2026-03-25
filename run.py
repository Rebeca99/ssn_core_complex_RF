"""
Orchestrator: builds connectivity from images, runs SSN, generates figures.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ssn_core_complex_RF.config import Config, PopParams
from ssn_core_complex_RF.model import (
    build_connectivity,
    make_grating_stimulus,
    run_simulation,
)
from ssn_core_complex_RF.experiments import (
    run_dimensionality_experiment,
    run_orientation_tuning,
    run_size_tuning,
)
from ssn_core_complex_RF.plotting import (
    plot_correlation_matrix,
    plot_dimensionality_grating,
    plot_orientation_tuning,
    plot_orientation_tuning_curves,
    plot_rf_locations,
    plot_rf_mosaic,
    plot_si_bar_chart,
    plot_size_tuning_normalised,
    plot_size_tuning_raw,
    plot_surround_coherence,
    plot_surround_coherence_normalised,
)

log = logging.getLogger(__name__)

CONFIG_PATH = str(Path(__file__).resolve().parents[2] / "configs")


def build_config(cfg: DictConfig) -> Config:
    m = cfg.model
    pop_cfg = OmegaConf.to_container(m["pop"], resolve=True)
    pop = {
        name: PopParams(
            k=float(p["k"]),
            n=float(p.get("n_val", p.get("n", 2.0))),
            eps=float(p["eps"]),
        )
        for name, p in pop_cfg.items()
    }

    # Dynamically collect all w_{post}{pre} weight scalars from the YAML
    pop_names = list(pop.keys())
    weights = {}
    for post in pop_names:
        for pre in pop_names:
            key = f"w_{post}{pre}"
            if key in m:
                weights[key] = float(m[key])

    return Config(
        image_size=int(m.get("image_size", 28)),
        n_locations=int(m.get("n_locations", 9)),
        location_spacing=float(m.get("location_spacing", 7.0)),
        n_orientations=int(m.get("n_orientations", 60)),
        n_phases=int(m.get("n_phases", 7)),
        gabor_sigma=float(m.get("gabor_sigma", 3.5)),
        gabor_freq=float(m.get("gabor_freq", 0.25)),
        gabor_gamma=float(m.get("gabor_gamma", 1.0)),
        trial_length=int(m.get("trial_length", 2000)),
        dt=float(m.get("dt", 1.0)),
        pop=pop,
        sd_E_px=float(m.get("sd_E_px", 7.0)),
        sd_S_px=float(m.get("sd_S_px", 14.0)),
        sd_V_px=float(m.get("sd_V_px", 2.8)),
        ff_gain_E=float(m.get("ff_gain_E", 1.0)),
        ff_gain_P=float(m.get("ff_gain_P", 1.0)),
        ff_gain_S=float(m.get("ff_gain_S", 0.0)),
        ff_gain_V=float(m.get("ff_gain_V", 0.0)),
        **weights,
    )


def run(cfg: DictConfig, out_dir: str | None = None) -> dict:
    if cfg.get("seed") is not None:
        np.random.seed(cfg.seed)

    model_cfg = build_config(cfg)
    if out_dir is None:
        out_dir = HydraConfig.get().runtime.output_dir

    log.info(
        f"Network: {model_cfg.n_types} types × {model_cfg.n_per_type} neurons/type "
        f"= {model_cfg.N_total} total neurons"
    )

    # ── Load / preprocess images ──
    patches = None

    image_dir = cfg.get("image_dir", None)
    image_path = cfg.get("image_path", None)

    if image_dir and os.path.isdir(image_dir):
        from ssn_core_complex_RF.image_preprocessing import (
            load_images_from_dir,
            preprocess_pipeline,
        )
        log.info(f"Loading natural images from {image_dir} ...")
        raw_images = load_images_from_dir(image_dir)
        n_patches = int(cfg.get("n_patches", 10000))
        n_comp = cfg.get("pca_n_components", None)
        if n_comp is not None:
            n_comp = int(n_comp)
        reg = float(cfg.get("pca_regularisation", 1e-5))
        log.info(
            f"Running PCA whitening: {n_patches} patches, "
            f"n_components={n_comp}, reg={reg}"
        )
        patches, pca_info = preprocess_pipeline(
            raw_images,
            patch_size=model_cfg.image_size,
            n_patches=n_patches,
            n_components=n_comp,
            regularisation=reg,
            seed=cfg.get("seed"),
        )
        log.info(
            f"  Whitened patches shape: {patches.shape}, "
            f"top eigenvalue: {pca_info['eigvals'][0]:.2f}"
        )
        # Optionally save for reuse
        cache_path = os.path.join(out_dir, "patches_whitened.npy")
        np.save(cache_path, patches)
        log.info(f"  Cached whitened patches to {cache_path}")

    elif image_path and os.path.exists(image_path):
        log.info(f"Loading pre-saved patches from {image_path} ...")
        patches = np.load(image_path)
        log.info(f"  Loaded {patches.shape[0]} patches of size {patches.shape[1:]}")

    else:
        n_syn = int(cfg.get("n_synthetic_patches", 5000))
        log.info(f"No image source provided — using {n_syn} synthetic (pink noise) patches")

    # ── Build connectivity ──
    log.info("Building Gabor RFs and computing correlation matrix ...")
    conn = build_connectivity(
        model_cfg,
        images=patches,
        n_synthetic=int(cfg.get("n_synthetic_patches", 5000)),
        seed=cfg.get("seed"),
    )
    log.info(f"  W shape: {conn.W.shape}")
    log.info(f"  W density: {np.count_nonzero(conn.W) / conn.W.size:.2%}")

    # ── C_norm diagnostic: compare against synthetic baseline ──
    if patches is not None and cfg.get("run_cnorm_diagnostic", True):
        from ssn_core_complex_RF.diagnostics import compare_c_norm
        from ssn_core_complex_RF.receptive_fields import (
            build_rf_bank,
            compute_correlation_matrix,
            generate_synthetic_patches as gen_syn,
        )
        log.info("Running C_norm diagnostic (natural vs synthetic) ...")
        syn_patches = gen_syn(
            n_patches=3000, image_size=model_cfg.image_size,
            noise_type="pink", seed=cfg.get("seed"),
        )
        rfs_diag, _ = build_rf_bank(
            image_size=model_cfg.image_size,
            n_locations=model_cfg.n_locations,
            location_spacing=model_cfg.location_spacing,
            n_orientations=model_cfg.n_orientations,
            n_phases=model_cfg.n_phases,
            sigma=model_cfg.gabor_sigma,
            freq=model_cfg.gabor_freq,
            gamma=model_cfg.gabor_gamma,
        )
        C_syn = compute_correlation_matrix(rfs_diag, syn_patches, rectify=True)
        col_sums = C_syn.sum(axis=0, keepdims=True)
        col_sums[col_sums == 0] = 1.0
        C_syn_norm = C_syn / col_sums

        C_nat = conn.C_raw.copy()
        col_sums_nat = C_nat.sum(axis=0, keepdims=True)
        col_sums_nat[col_sums_nat == 0] = 1.0
        C_nat_norm = C_nat / col_sums_nat

        compare_c_norm(
            C_syn_norm, C_nat_norm, model_cfg,
            ref_label="synthetic", test_label="natural",
        )

    metrics = {}

    if cfg.get("save_figures", False):
        plot_rf_locations(
            conn.rf_index,
            model_cfg.image_size,
            save_path=os.path.join(out_dir, "rf_locations.png"),
            interactive=False,
        )
        log.info("  Saved rf_locations.png")

        plot_rf_mosaic(
            conn.rfs, conn.rf_index, loc=0,
            save_path=os.path.join(out_dir, "rf_mosaic_loc1.png"),
            interactive=False,
        )
        log.info("  Saved rf_mosaic_loc1.png")

        plot_correlation_matrix(
            conn.C_raw, conn.rf_index,
            save_path=os.path.join(out_dir, "correlation_matrix.png"),
            interactive=False,
        )
        log.info("  Saved correlation_matrix.png")

    # ── Run grating stimulus ──
    test_orientations = [0, 45, 90]
    for ori_deg in test_orientations:
        log.info(f"Running grating stimulus at {ori_deg}° ...")
        stim = make_grating_stimulus(model_cfg, conn, orientation_deg=ori_deg)
        result = run_simulation(model_cfg, conn, stim, label=f"grating_{ori_deg}")

        for pname in model_cfg.pop_names:
            r = result.pop_rate(pname)
            log.info(f"  {pname}: mean={r.mean():.4f}, max={r.max():.4f}")

        if cfg.get("save_figures", False):
            for pname in model_cfg.pop_names:
                plot_orientation_tuning(
                    result.pop_rate(pname), conn.rf_index, loc=0, phase=0,
                    title=f"{pname} orientation tuning (grating {ori_deg}°, loc 1)",
                    save_path=os.path.join(out_dir, f"tuning_{pname}_{ori_deg}deg.png"),
                    interactive=False,
                )

    # ── Grating experiments ──
    if cfg.get("run_grating_experiments", False):
        log.info("=" * 60)
        log.info("GRATING EXPERIMENTS")
        log.info("=" * 60)

        n_sizes = int(cfg.get("grating_n_sizes", 20))
        n_syn = int(cfg.get("n_synthetic_patches", 5000))

        # 1. Orientation tuning (full-field, 4D)
        log.info("── Orientation tuning ──")
        ori_result = run_orientation_tuning(model_cfg, conn, n_orientations=37)
        if cfg.get("save_figures", False):
            plot_orientation_tuning_curves(
                ori_result,
                save_path=os.path.join(out_dir, "orientation_tuning.png"),
                interactive=False,
            )
            log.info("  Saved orientation_tuning.png")

        # 2. Size tuning (single dimensionality — whatever the config is)
        log.info("── Size tuning ──")
        size_result = run_size_tuning(model_cfg, conn, n_sizes=n_sizes)
        for pname in model_cfg.pop_names:
            si = size_result.suppression_index(pname)
            log.info(f"  {pname}: SI = {si:.3f}")
        metrics["SI_E"] = size_result.suppression_index("E")
        metrics["SI_P"] = size_result.suppression_index("P")

        if size_result.surround_coherence is not None:
            coh = size_result.surround_coherence
            log.info(
                f"  Surround coherence range: "
                f"{coh.min():.3f} → {coh.max():.3f}"
            )

        if cfg.get("save_figures", False):
            plot_size_tuning_raw(
                size_result,
                save_path=os.path.join(out_dir, "size_tuning_raw.png"),
                interactive=False,
            )
            plot_size_tuning_normalised(
                size_result,
                save_path=os.path.join(out_dir, "size_tuning_normalised.png"),
                interactive=False,
            )
            plot_surround_coherence(
                size_result,
                save_path=os.path.join(out_dir, "surround_coherence_raw.png"),
                interactive=False,
            )
            plot_surround_coherence_normalised(
                size_result,
                save_path=os.path.join(out_dir, "surround_coherence_norm.png"),
                interactive=False,
            )
            log.info(
                "  Saved size_tuning_raw/normalised.png, "
                "surround_coherence_raw/norm.png"
            )

        # 3. Dimensionality comparison (2D / 3D / 4D)
        if cfg.get("run_dimensionality", True):
            log.info("── Dimensionality comparison ──")
            dim_result = run_dimensionality_experiment(
                model_cfg,
                n_sizes=n_sizes,
                n_synthetic=n_syn,
                seed=cfg.get("seed"),
            )

            if cfg.get("save_figures", False):
                plot_dimensionality_grating(
                    dim_result,
                    save_path=os.path.join(out_dir, "dimensionality_grating.png"),
                    interactive=False,
                )
                plot_si_bar_chart(
                    dim_result,
                    save_path=os.path.join(out_dir, "si_bar_chart.png"),
                    interactive=False,
                )
                log.info("  Saved dimensionality_grating.png, si_bar_chart.png")

    log.info(f"Results saved to {out_dir}/")
    return metrics


@hydra.main(version_base="1.3", config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> Optional[float]:
    log.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")
    out_dir = HydraConfig.get().runtime.output_dir
    metrics = run(cfg, out_dir)
    return None


if __name__ == "__main__":
    main()
