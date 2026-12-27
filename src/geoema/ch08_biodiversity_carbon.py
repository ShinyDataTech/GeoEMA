"""Chapter 8: Biodiversity, Vegetation Structure & Carbon Monitoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter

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
    "chapter": 8,
    "part": 2,
    "title": "Biodiversity, Vegetation Structure & Carbon Monitoring",
    "slug": "ch08_biodiversity_carbon",
    "opengeos_tools": ["whitebox-python", "leafmap", "segment-geospatial", "geoai", "lidar"],
    "example_a_name": "Canopy Height & Crown Inventory for Carbon Accounting",
    "example_b_name": "Multi-Sensor Habitat Suitability & Vertical Structural Diversity",
    "equations_latex": [
        r"\operatorname{CHM}(x,y) = \max\!\left(0,\, \operatorname{DSM}(x,y) - \operatorname{DEM}(x,y)\right)",
        r"\operatorname{AGB} = a \cdot \bar{H}^{b}, \qquad \operatorname{AGC} = 0.47 \cdot \operatorname{AGB}",
        r"H'_{\text{FHD}} = -\sum_{k=1}^{K} p_k \ln(p_k)",
    ],
}


def run_example_a(
    allom_a: float = 0.92,
    allom_b: float = 1.62,
    carbon_frac: float = 0.47,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: LiDAR DEM/DSM/CHM generation, crown detection, and carbon inventory."""
    rng = make_rng(seed)
    n = 96
    yy, xx = np.mgrid[0:n, 0:n]
    # Bare-earth DEM sloping gently toward central riparian valley
    dem = 180.0 + 0.18 * np.abs(xx - 48) + 0.08 * yy + 1.5 * np.sin(xx / 12.0)

    # Plant 110 conifer/deciduous tree crowns with varied heights and radii
    chm = np.zeros((n, n), dtype=float)
    n_trees_planted = 110
    tx = rng.uniform(4, n - 5, n_trees_planted)
    ty = rng.uniform(4, n - 5, n_trees_planted)
    th = rng.gamma(shape=4.6, scale=4.8, size=n_trees_planted)
    th = np.clip(th, 4.0, 44.0)
    tr = np.clip(2.0 + 0.09 * th, 2.2, 5.8)
    for x0, y0, h0, r0 in zip(tx, ty, th, tr):
        dist2 = (xx - x0) ** 2 + (yy - y0) ** 2
        cone = h0 * np.maximum(0.0, 1.0 - np.sqrt(dist2) / r0) ** 0.72
        chm = np.maximum(chm, cone)
    chm_smooth = gaussian_filter(chm, sigma=0.7)
    dsm = dem + chm_smooth

    # Local-maxima tree-top detection (analogous to whitebox / samgeo crown seed)
    local_max = (chm_smooth == maximum_filter(chm_smooth, size=5)) & (chm_smooth >= 4.0)
    det_y, det_x = np.where(local_max)
    det_h = chm_smooth[det_y, det_x]

    # Height-class biomass & carbon density (Mg/ha)
    px_ha = (2.0 * 2.0) / 10000.0  # 2 m grid = 4 m^2
    total_area_ha = n * n * px_ha
    agb_px = np.where(chm_smooth >= 2.0, allom_a * (chm_smooth ** allom_b), 0.0)
    mean_agb_mg_ha = float(agb_px.mean())
    total_agc_mg = float(mean_agb_mg_ha * carbon_frac * total_area_ha)
    co2e_t = total_agc_mg * (44.0 / 12.0)

    classes = pd.cut(det_h, bins=[0, 10, 20, 30, 60], labels=["Understory (<10 m)", "Young (10–20 m)", "Mature (20–30 m)", "Old-Growth (>30 m)"])
    cls_df = classes.value_counts().sort_index().rename_axis("height_class").reset_index(name="crown_count")
    metrics = {
        "corridor_area_ha": round(total_area_ha, 2),
        "crowns_detected": int(len(det_h)),
        "mean_chm_m": round(float(chm_smooth[chm_smooth >= 2.0].mean()), 2),
        "p95_chm_m": round(float(np.percentile(chm_smooth[chm_smooth >= 2.0], 95)), 2),
        "mean_agb_mg_ha": round(mean_agb_mg_ha, 1),
        "total_carbon_mg": round(total_agc_mg, 1),
        "total_co2e_tonnes": round(co2e_t, 1),
    }
    summary = (
        f"LiDAR CHM across {total_area_ha:.2f} ha delineated {len(det_h)} crowns "
        f"(mean H={metrics['mean_chm_m']:.1f} m, P95={metrics['p95_chm_m']:.1f} m). "
        f"Estimated AGB={mean_agb_mg_ha:.1f} Mg/ha, total carbon={total_agc_mg:.0f} Mg C ({co2e_t:.0f} tCO₂e)."
    )
    return {
        "metrics": metrics,
        "tables": {"height_classes": cls_df},
        "dem": dem,
        "dsm": dsm,
        "chm": chm_smooth,
        "det_x": det_x,
        "det_y": det_y,
        "det_h": det_h,
        "summary": summary,
    }


def run_example_b(
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Foliage Height Diversity (FHD) & Multi-Sensor Habitat Suitability."""
    res_a = run_example_a(seed=seed)
    chm = res_a["chm"]
    rng = make_rng(seed + 17)
    n = chm.shape[0]
    # Divide corridor into 4x4 sub-plots to compute FHD & habitat suitability
    rows = []
    hsi_grid = np.zeros((4, 4))
    fhd_grid = np.zeros((4, 4))
    bins = [0, 2, 6, 12, 20, 30, 50]
    for r in range(4):
        for c in range(4):
            sub = chm[r * 24 : (r + 1) * 24, c * 24 : (c + 1) * 24]
            hist, _ = np.histogram(sub, bins=bins)
            p = hist / max(hist.sum(), 1)
            p = p[p > 0]
            fhd = float(-np.sum(p * np.log(p)))
            gap_frac = float((sub < 2.0).mean())
            ndvi_proxy = float(np.clip(0.45 + 0.015 * sub.mean() + rng.normal(0, 0.02), 0.25, 0.92))
            # Optimal avian/amphibian corridor prefers high FHD, moderate canopy gap (15-35%), high NDVI
            hsi = float(np.clip(0.45 * (fhd / 1.7) + 0.35 * ndvi_proxy + 0.20 * (1.0 - abs(gap_frac - 0.25) / 0.75), 0.0, 1.0))
            fhd_grid[r, c] = fhd
            hsi_grid[r, c] = hsi
            rows.append(
                {
                    "plot_id": f"P-{r*4+c+1:02d}",
                    "mean_h_m": round(float(sub.mean()), 2),
                    "gap_frac_pct": round(100 * gap_frac, 1),
                    "fhd": round(fhd, 3),
                    "ndvi": round(ndvi_proxy, 3),
                    "hsi": round(hsi, 3),
                }
            )
    plot_df = pd.DataFrame(rows)
    high_hab = int((plot_df["hsi"] >= 0.70).sum())
    metrics = {
        "mean_fhd": round(float(plot_df["fhd"].mean()), 3),
        "max_fhd": round(float(plot_df["fhd"].max()), 3),
        "mean_gap_pct": round(float(plot_df["gap_frac_pct"].mean()), 1),
        "mean_hsi": round(float(plot_df["hsi"].mean()), 3),
        "high_suitability_plots": high_hab,
    }
    summary = (
        f"Across 16 corridor plots, Foliage Height Diversity averaged {metrics['mean_fhd']:.3f} "
        f"(mean canopy gap {metrics['mean_gap_pct']:.1f}%). Multi-sensor HSI averaged {metrics['mean_hsi']:.3f} "
        f"with {high_hab}/16 core high-suitability plots (HSI ≥ 0.70)."
    )
    return {"metrics": metrics, "tables": {"plots": plot_df}, "fhd_grid": fhd_grid, "hsi_grid": hsi_grid, "summary": summary}


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 8.1: LiDAR DEM, DSM & CHM Cross-Section Profile
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    mid = 48
    x_m = np.arange(res_a["dem"].shape[1]) * 2.0
    dem_p = res_a["dem"][mid, :]
    dsm_p = res_a["dsm"][mid, :]
    ax.fill_between(x_m, 170, dem_p, color="#B0BEC5", alpha=0.65, label="Bare-Earth DEM (Ground Class 2)")
    ax.fill_between(x_m, dem_p, dsm_p, color=GREEN, alpha=0.55, label="Canopy Height Model (CHM = DSM − DEM)")
    ax.plot(x_m, dem_p, color="#546E7A", lw=2.0)
    ax.plot(x_m, dsm_p, color="#1B5E20", lw=1.8, label="First-Return DSM (Canopy Top)")
    ax.set_ylim(175, max(dsm_p) + 6)
    ax.set_title("Chapter 8 — Airborne LiDAR Cross-Section: Extracting CHM from DSM and Bare-Earth DEM")
    ax.set_xlabel("Corridor Transect Distance (m)")
    ax.set_ylabel("Elevation (m NAVD88)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.45)
    paths.append(save_figure(fig, output_dir / "ch08_fig01_lidar_dem_dsm_chm_profile.png"))

    # Figure 8.2: CHM Crowns & Height Distribution (Example A)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    im = axes[0].imshow(res_a["chm"], origin="lower", cmap="YlGn", vmin=0, vmax=38)
    axes[0].scatter(res_a["det_x"], res_a["det_y"], s=14, facecolors="none", edgecolor=CRIMSON, lw=0.9, label=f"Crowns (n={len(res_a['det_h'])})")
    axes[0].set_title("(a) Canopy Height Model & Crown Peaks")
    axes[0].set_xlabel("Pixel Column (2 m)")
    axes[0].set_ylabel("Pixel Row (2 m)")
    axes[0].legend(loc="upper right", fontsize=8.0)
    fig.colorbar(im, ax=axes[0], label="Height (m)", shrink=0.86)

    axes[1].hist(res_a["det_h"], bins=16, color=TEAL, edgecolor="white", alpha=0.88)
    axes[1].axvline(res_a["metrics"]["mean_chm_m"], color=AMBER, ls="--", lw=2.0, label=f"Mean = {res_a['metrics']['mean_chm_m']:.1f} m")
    axes[1].axvline(res_a["metrics"]["p95_chm_m"], color=CRIMSON, ls=":", lw=2.0, label=f"P95 = {res_a['metrics']['p95_chm_m']:.1f} m")
    axes[1].set_title(f"(b) Crown Heights ({res_a['metrics']['total_co2e_tonnes']:.0f} tCO₂e Total)")
    axes[1].set_xlabel("Detected Tree Height (m)")
    axes[1].set_ylabel("Crown Count")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.45)
    fig.suptitle("Chapter 8 — Example A: LiDAR Tree Crown Inventory & Carbon Accounting", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch08_fig02_chm_crowns_biomass_dist.png"))

    # Figure 8.3: FHD & Habitat Suitability (Example B)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    im0 = axes[0].imshow(res_b["fhd_grid"], origin="lower", cmap="viridis")
    for r in range(4):
        for c in range(4):
            axes[0].text(c, r, f"{res_b['fhd_grid'][r, c]:.2f}", ha="center", va="center", color="white", fontsize=9.0, fontweight="bold")
    axes[0].set_title("(a) Foliage Height Diversity (H')")
    axes[0].set_xlabel("Plot Column")
    axes[0].set_ylabel("Plot Row")
    fig.colorbar(im0, ax=axes[0], label="Shannon FHD")

    im1 = axes[1].imshow(res_b["hsi_grid"], origin="lower", cmap="YlGn", vmin=0.35, vmax=0.95)
    for r in range(4):
        for c in range(4):
            v = res_b["hsi_grid"][r, c]
            axes[1].text(c, r, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.65 else NAVY, fontsize=9.0, fontweight="bold")
    axes[1].set_title("(b) Multi-Sensor Habitat Suitability (HSI)")
    axes[1].set_xlabel("Plot Column")
    fig.colorbar(im1, ax=axes[1], label="HSI [0, 1]")
    fig.suptitle("Chapter 8 — Example B: Structural Diversity & Conservation Corridor Suitability", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch08_fig03_habitat_suitability_fhd.png"))
    return paths
