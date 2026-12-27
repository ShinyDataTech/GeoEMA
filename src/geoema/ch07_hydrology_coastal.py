"""Chapter 7: Hydrology, Water Resources & Coastal/Marine Ecosystems."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geoema.core import (
    AMBER,
    CRIMSON,
    CYAN,
    GREEN,
    NAVY,
    ORANGE,
    PURPLE,
    SLATE,
    TEAL,
    apply_book_style,
    make_rng,
    save_figure,
)

CHAPTER_META: dict[str, Any] = {
    "chapter": 7,
    "part": 2,
    "title": "Hydrology, Water Resources & Coastal/Marine Ecosystems",
    "slug": "ch07_hydrology_coastal",
    "opengeos_tools": ["HyperCoast", "geemap", "segment-geospatial", "NASA OPERA DSWx", "leafmap"],
    "example_a_name": "Estuarine Algal Bloom & Shoreline Change Assessment",
    "example_b_name": "Hyperspectral Water-Quality Unmixing & Shoreline Retreat Transects",
    "equations_latex": [
        r"\operatorname{MNDWI} = \frac{\rho_{\text{Green}} - \rho_{\text{SWIR1}}}{\rho_{\text{Green}} + \rho_{\text{SWIR1}}}",
        r"\operatorname{NDCI} = \frac{\rho_{\text{RedEdge1}} - \rho_{\text{Red}}}{\rho_{\text{RedEdge1}} + \rho_{\text{Red}}}",
        r"R(\lambda) \approx \sum_{k=1}^{3} f_k E_k(\lambda) + \varepsilon(\lambda), \quad \operatorname{EPR} = \frac{d_{t_2} - d_{t_1}}{t_2 - t_1}",
    ],
}


def run_example_a(
    ndci_thresh: float = 0.15,
    mndwi_thresh: float = 0.05,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: Estuarine MNDWI open-water mask and NDCI algal bloom plume mapping."""
    rng = make_rng(seed)
    n = 100
    yy, xx = np.mgrid[0:n, 0:n]
    # Curved estuary shoreline: water on west/center, land on east
    shore_x = 64 + 9 * np.sin(yy / 15.0) - 0.05 * yy
    is_water = xx < shore_x
    # Simulate bands: Green, Red, RedEdge1 (705 nm), SWIR1
    green = np.where(is_water, 0.095 + rng.normal(0, 0.008, (n, n)), 0.075 + rng.normal(0, 0.012, (n, n)))
    swir1 = np.where(is_water, 0.018 + rng.normal(0, 0.004, (n, n)), 0.21 + rng.normal(0, 0.02, (n, n)))
    # Inject harmful algal bloom plume near stormwater outfall (x=54, y=42)
    plume = np.exp(-(((xx - 48) ** 2) / 180.0 + ((yy - 46) ** 2) / 260.0))
    red = np.where(is_water, 0.048 - 0.015 * plume + rng.normal(0, 0.005, (n, n)), 0.082 + rng.normal(0, 0.012, (n, n)))
    red_edge = np.where(is_water, 0.046 + 0.032 * plume + rng.normal(0, 0.005, (n, n)), 0.165 + rng.normal(0, 0.015, (n, n)))

    mndwi = (green - swir1) / np.maximum(green + swir1, 1e-6)
    ndci = (red_edge - red) / np.maximum(red_edge + red, 1e-6)
    water_mask = mndwi > mndwi_thresh
    bloom_mask = water_mask & (ndci > ndci_thresh)

    px_km2 = (100.0 ** 2) / 1e6  # 100 m analysis pixel = 0.01 km^2
    water_km2 = float(water_mask.sum() * px_km2)
    bloom_km2 = float(bloom_mask.sum() * px_km2)
    metrics = {
        "mndwi_threshold": float(mndwi_thresh),
        "ndci_threshold": float(ndci_thresh),
        "water_area_km2": round(water_km2, 2),
        "bloom_area_km2": round(bloom_km2, 2),
        "bloom_share_pct": round(100.0 * bloom_km2 / max(water_km2, 1e-6), 1),
        "peak_ndci": round(float(ndci[water_mask].max()), 3) if water_mask.any() else 0.0,
    }
    summary = (
        f"MNDWI (>{mndwi_thresh:.2f}) delineated {water_km2:.1f} km² of estuarine water. "
        f"NDCI (>{ndci_thresh:.2f}) flagged {bloom_km2:.2f} km² ({metrics['bloom_share_pct']:.1f}% of water) "
        f"as elevated algal bloom plume (peak NDCI={metrics['peak_ndci']:.3f})."
    )
    return {
        "metrics": metrics,
        "tables": {
            "indices": pd.DataFrame(
                [
                    {"zone": "Open Water (Non-Bloom)", "area_km2": round(water_km2 - bloom_km2, 2), "mean_ndci": round(float(ndci[water_mask & ~bloom_mask].mean()), 3)},
                    {"zone": "Elevated HAB Plume", "area_km2": round(bloom_km2, 2), "mean_ndci": round(float(ndci[bloom_mask].mean()), 3) if bloom_mask.any() else 0.0},
                ]
            )
        },
        "mndwi": mndwi,
        "ndci": np.where(water_mask, ndci, np.nan),
        "water_mask": water_mask,
        "bloom_mask": bloom_mask,
        "shore_x": shore_x[:, 0],
        "summary": summary,
    }


def run_example_b(
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Hyperspectral water-quality unmixing & DSAS shoreline retreat transects."""
    rng = make_rng(seed + 13)
    wl = np.linspace(400, 900, 51)  # EMIT/PACE-like hyperspectral bands (10 nm step)
    # Spectral endmembers (normalized reflectance)
    e_clear = 0.055 * np.exp(-((wl - 490) / 85) ** 2) + 0.008
    e_chl = 0.025 + 0.065 * np.exp(-((wl - 555) / 38) ** 2) + 0.048 * np.exp(-((wl - 705) / 22) ** 2) - 0.014 * np.exp(-((wl - 670) / 14) ** 2)
    e_sed = 0.035 + 0.095 * np.exp(-((wl - 635) / 110) ** 2)
    E = np.vstack([e_clear, e_chl, e_sed]).T  # (51, 3)

    true_fracs = np.array([0.30, 0.45, 0.25])
    obs_spec = np.clip(E @ true_fracs + rng.normal(0, 0.0022, wl.size), 0.001, 0.25)
    # Constrained NNLS-style unmixing
    from scipy.optimize import nnls

    est_raw, _ = nnls(E, obs_spec)
    est_fracs = est_raw / max(est_raw.sum(), 1e-9)
    unmix_rmse = float(np.sqrt(np.mean((E @ est_fracs - obs_spec) ** 2)))

    # Multi-year shoreline retreat transects (2005–2025)
    years = np.array([2005, 2010, 2015, 2020, 2025])
    n_t = 12
    true_rates = np.array([-0.4, -0.8, -1.6, -2.4, -3.1, -2.7, -1.9, -1.2, -0.9, -0.6, -0.3, 0.2])
    pos = true_rates[:, None] * (years - 2005)[None, :] + rng.normal(0, 2.2, (n_t, years.size))
    eprs = (pos[:, -1] - pos[:, 0]) / (years[-1] - years[0])
    lrrs = np.array([np.polyfit(years, pos[i], 1)[0] for i in range(n_t)])

    transect_df = pd.DataFrame(
        {
            "transect": [f"T-{i+1:02d}" for i in range(n_t)],
            "epr_m_yr": np.round(eprs, 2),
            "lrr_m_yr": np.round(lrrs, 2),
            "status": ["Severe Retreat" if r <= -2.0 else ("Moderate Retreat" if r <= -0.8 else "Stable / Accretion") for r in lrrs],
        }
    )
    metrics = {
        "est_clear_pct": round(float(est_fracs[0] * 100), 1),
        "est_chl_pct": round(float(est_fracs[1] * 100), 1),
        "est_sed_pct": round(float(est_fracs[2] * 100), 1),
        "unmix_rmse": round(unmix_rmse, 5),
        "mean_lrr_m_yr": round(float(lrrs.mean()), 2),
        "max_retreat_m_yr": round(float(lrrs.min()), 2),
        "severe_transects": int((lrrs <= -2.0).sum()),
    }
    summary = (
        f"Hyperspectral unmixing (51 bands, RMSE={unmix_rmse:.4f}) estimated {metrics['est_chl_pct']:.1f}% chlorophyll, "
        f"{metrics['est_sed_pct']:.1f}% sediment, and {metrics['est_clear_pct']:.1f}% clear water. "
        f"20-year shoreline LRR averaged {metrics['mean_lrr_m_yr']:.2f} m/yr ({metrics['severe_transects']} severe retreat transects)."
    )
    return {
        "metrics": metrics,
        "tables": {"transects": transect_df},
        "wl": wl,
        "endmembers": {"Clear Water": e_clear, "Chlorophyll-a": e_chl, "Suspended Sediment": e_sed},
        "obs_spec": obs_spec,
        "recon_spec": E @ est_fracs,
        "years": years,
        "transect_df": transect_df,
        "summary": summary,
    }


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 7.1: Hyperspectral Water & Algal Signatures
    fig, ax = plt.subplots(figsize=(10.2, 4.3))
    wl = res_b["wl"]
    colors = {"Clear Water": TEAL, "Chlorophyll-a": GREEN, "Suspended Sediment": AMBER}
    for name, spec in res_b["endmembers"].items():
        ax.plot(wl, spec, lw=2.3, color=colors[name], label=name)
    ax.plot(wl, res_b["obs_spec"], "o", ms=3.5, color=NAVY, alpha=0.75, label="Mixed Pixel (EMIT-like)")
    ax.plot(wl, res_b["recon_spec"], "--", lw=1.6, color=CRIMSON, label=f"NNLS Fit (RMSE={res_b['metrics']['unmix_rmse']:.4f})")
    ax.axvspan(660, 680, color=CRIMSON, alpha=0.08, label="Chl-a Absorption (~670 nm)")
    ax.axvspan(698, 712, color=GREEN, alpha=0.12, label="Red-Edge Peak (~705 nm)")
    ax.set_title("Chapter 7 — Hyperspectral Aquatic Endmembers & Red-Edge Algal Signature (400–900 nm)")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Remote-Sensing Reflectance")
    ax.legend(ncol=3, fontsize=7.9, loc="upper right")
    ax.grid(True, alpha=0.45)
    paths.append(save_figure(fig, output_dir / "ch07_fig01_spectral_signatures_water_algal.png"))

    # Figure 7.2: Estuarine MNDWI & NDCI Algal Bloom (Example A)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    im0 = axes[0].imshow(res_a["mndwi"], origin="lower", cmap="RdBu", vmin=-0.8, vmax=0.8)
    axes[0].set_title("(a) MNDWI Water Index")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(res_a["ndci"], origin="lower", cmap="YlGn", vmin=-0.1, vmax=0.45)
    axes[1].set_title("(b) NDCI Chlorophyll-a Proxy")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    cls = np.where(res_a["bloom_mask"], 2, np.where(res_a["water_mask"], 1, 0))
    from matplotlib.colors import ListedColormap

    axes[2].imshow(cls, origin="lower", cmap=ListedColormap(["#C8B99B", "#1E88E5", "#D81B60"]), vmin=0, vmax=2)
    axes[2].plot(res_a["shore_x"], np.arange(100), color="white", lw=1.6, ls="--", label="Shoreline")
    axes[2].set_title(f"(c) HAB Plume ({res_a['metrics']['bloom_area_km2']:.2f} km²)")
    axes[2].legend(loc="upper left", fontsize=7.8)
    for ax in axes:
        ax.set_xlabel("Pixel Column")
        ax.set_ylabel("Pixel Row")
    fig.suptitle("Chapter 7 — Example A: Estuarine Open-Water & Harmful Algal Bloom Mapping", fontsize=12.2, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch07_fig02_estuarine_mndwi_ndci_plume.png"))

    # Figure 7.3: Unmixing Fractions & Shoreline Retreat Transects (Example B)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
    comps = ["Clear Water", "Chlorophyll-a", "Suspended\nSediment"]
    vals = [res_b["metrics"]["est_clear_pct"], res_b["metrics"]["est_chl_pct"], res_b["metrics"]["est_sed_pct"]]
    bars = axes[0].bar(comps, vals, color=[TEAL, GREEN, AMBER], width=0.52, edgecolor="white")
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", fontsize=9.0, fontweight="bold", color=NAVY)
    axes[0].set_ylim(0, 62)
    axes[0].set_title("(a) Hyperspectral Unmixed Fractions")
    axes[0].set_ylabel("Estimated Contribution (%)")
    axes[0].grid(axis="y", alpha=0.45)

    tdf = res_b["transect_df"]
    cols = [CRIMSON if r <= -2.0 else (AMBER if r <= -0.8 else TEAL) for r in tdf["lrr_m_yr"]]
    axes[1].bar(tdf["transect"], tdf["lrr_m_yr"], color=cols, edgecolor="white")
    axes[1].axhline(-2.0, color=CRIMSON, ls="--", lw=1.3, label="Severe Retreat (−2.0 m/yr)")
    axes[1].axhline(0.0, color=NAVY, lw=1.0)
    axes[1].set_title("(b) 20-Year Shoreline Change Rate (LRR)")
    axes[1].set_xlabel("Shoreline Transect")
    axes[1].set_ylabel("Linear Regression Rate (m/yr)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(fontsize=8.0)
    axes[1].grid(axis="y", alpha=0.45)
    fig.suptitle("Chapter 7 — Example B: Spectral Water Unmixing & Coastal Retreat Analysis", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch07_fig03_shoreline_retreat_transects.png"))
    return paths
