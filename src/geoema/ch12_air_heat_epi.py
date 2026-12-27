"""Chapter 12: Air Quality, Heat Exposure & Environmental Epidemiology."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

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
    "chapter": 12,
    "part": 4,
    "title": "Air Quality, Heat Exposure & Environmental Epidemiology",
    "slug": "ch12_air_heat_epi",
    "opengeos_tools": ["geemap", "leafmap", "geoai", "geopandas"],
    "example_a_name": "Intra-Urban Heat Risk & Cooling-Center Gap Analysis",
    "example_b_name": "Land-Use Regression Downscaling of PM2.5 & NO2 Exposure",
    "equations_latex": [
        r"\operatorname{SUHI}(x,y) = \operatorname{LST}_{\text{urban}}(x,y) - \bar{T}_{\text{rural}}, \quad \text{rural}: \operatorname{NDVI} > 0.55",
        r"\widehat{\operatorname{PM}}_{2.5}(\mathbf{s}) = \beta_0 + \sum_{k=1}^{p}\beta_k X_k(\mathbf{s}) + \hat{\varepsilon}_{\text{IDW}}(\mathbf{s})",
        r"E_{\text{pop}} = \frac{\sum_{i=1}^{n} P_i \cdot C_i}{\sum_{i=1}^{n} P_i}",
    ],
}


def run_example_a(
    suhi_hotspot_c: float = 3.5,
    service_radius_km: float = 1.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: Landsat SUHI hotspots & municipal cooling-center service gap audit."""
    rng = make_rng(seed)
    n = 100
    yy, xx = np.mgrid[0:n, 0:n]
    # 10 km x 10 km metro grid (100 m pixel)
    ndvi = np.clip(0.68 - 0.50 * np.exp(-(((xx - 45) ** 2) / 520.0 + ((yy - 48) ** 2) / 480.0))
                   - 0.36 * np.exp(-(((xx - 72) ** 2) / 360.0 + ((yy - 65) ** 2) / 320.0))
                   + rng.normal(0, 0.045, (n, n)), 0.05, 0.88)
    # Physical negative LST-NDVI relationship + urban canyon excess
    lst_c = 40.5 - 16.5 * ndvi + rng.normal(0, 0.8, (n, n))
    rural_mask = ndvi > 0.55
    rural_baseline_c = float(np.nanmean(lst_c[rural_mask]))
    suhi_c = lst_c - rural_baseline_c
    hotspot = suhi_c >= suhi_hotspot_c

    # 8 municipal cooling centers
    cc_x = np.array([42, 49, 34, 56, 46, 61, 28, 76])
    cc_y = np.array([46, 52, 58, 42, 34, 62, 40, 48])
    rad_px = service_radius_km * 10.0  # 100 m px => 10 px = 1 km
    covered = np.zeros((n, n), dtype=bool)
    for x0, y0 in zip(cc_x, cc_y):
        covered |= ((xx - x0) ** 2 + (yy - y0) ** 2) <= rad_px ** 2

    gap_mask = hotspot & (~covered)
    px_km2 = 0.01
    hot_km2 = float(hotspot.sum() * px_km2)
    gap_km2 = float(gap_mask.sum() * px_km2)
    metrics = {
        "rural_baseline_lst_c": round(rural_baseline_c, 2),
        "max_suhi_c": round(float(suhi_c.max()), 2),
        "hotspot_area_km2": round(hot_km2, 2),
        "underserved_hotspot_km2": round(gap_km2, 2),
        "coverage_gap_pct": round(100.0 * gap_km2 / max(hot_km2, 1e-6), 1),
        "cooling_centers": len(cc_x),
        "service_radius_km": float(service_radius_km),
        "lst_ndvi_corr": round(float(np.corrcoef(ndvi.ravel(), lst_c.ravel())[0, 1]), 3),
    }
    summary = (
        f"Rural baseline LST={rural_baseline_c:.1f} °C (r(LST,NDVI)={metrics['lst_ndvi_corr']:.2f}). "
        f"Severe SUHI (≥{suhi_hotspot_c:.1f} °C) spans {hot_km2:.1f} km²; "
        f"{gap_km2:.1f} km² ({metrics['coverage_gap_pct']:.1f}%) falls outside {service_radius_km:.1f} km cooling-center buffers."
    )
    return {
        "metrics": metrics,
        "tables": {
            "zones": pd.DataFrame(
                [
                    {"zone": "Covered Hotspot", "area_km2": round(hot_km2 - gap_km2, 2)},
                    {"zone": "Underserved Hotspot Gap", "area_km2": round(gap_km2, 2)},
                    {"zone": "Non-Hotspot Urban/Rural", "area_km2": round(100.0 - hot_km2, 2)},
                ]
            )
        },
        "ndvi": ndvi,
        "lst_c": lst_c,
        "suhi_c": suhi_c,
        "hotspot": hotspot,
        "covered": covered,
        "gap_mask": gap_mask,
        "cc_x": cc_x,
        "cc_y": cc_y,
        "summary": summary,
    }


def run_example_b(
    n_monitors: int = 24,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Land-Use Regression + Residual IDW Downscaling of PM2.5."""
    rng = make_rng(seed + 41)
    n = 50
    yy, xx = np.mgrid[0:n, 0:n]
    # Covariates: highway proximity, TROPOMI NO2 proxy, imperviousness, tree canopy
    road_density = np.exp(-((xx - 25) ** 2) / 110.0) + 0.7 * np.exp(-((yy - 28) ** 2) / 150.0)
    tropomi_no2 = 0.55 * road_density + 0.35 * np.exp(-(((xx - 30) ** 2 + (yy - 24) ** 2) / 240.0))
    canopy = np.clip(0.75 - 0.32 * road_density + rng.normal(0, 0.05, (n, n)), 0.05, 0.90)
    pop = np.maximum(20.0, 280.0 * np.exp(-(((xx - 27) ** 2 + (yy - 26) ** 2) / 220.0)))

    # Add spatially correlated unmodeled industrial/port plume so residual IDW captures local structure
    local_plume = 5.2 * np.exp(-(((xx - 15) ** 2 + (yy - 36) ** 2) / 95.0)) - 2.4 * np.exp(-(((xx - 38) ** 2 + (yy - 12) ** 2) / 110.0))
    true_pm25 = np.clip(6.8 + 7.4 * road_density + 5.2 * tropomi_no2 - 3.1 * canopy + local_plume + rng.normal(0, 0.35, (n, n)), 4.0, 34.0)

    # Sparse regulatory ground monitors
    mx = rng.integers(3, n - 3, n_monitors)
    my = rng.integers(3, n - 3, n_monitors)
    X_mon = np.column_stack([road_density[my, mx], tropomi_no2[my, mx], canopy[my, mx]])
    y_mon = true_pm25[my, mx]
    model = Ridge(alpha=0.5).fit(X_mon, y_mon)

    X_grid = np.column_stack([road_density.ravel(), tropomi_no2.ravel(), canopy.ravel()])
    pred_lur = model.predict(X_grid).reshape(n, n)
    # IDW interpolation of monitor residuals
    res_mon = y_mon - model.predict(X_mon)
    res_grid = np.zeros((n, n))
    for i in range(n_monitors):
        pass
    dist = np.sqrt((xx[..., None] - mx[None, None, :]) ** 2 + (yy[..., None] - my[None, None, :]) ** 2) + 0.8
    w_idw = 1.0 / (dist ** 2)
    res_grid = (w_idw * res_mon[None, None, :]).sum(axis=-1) / w_idw.sum(axis=-1)
    pred_pm25 = np.clip(pred_lur + res_grid, 3.0, 38.0)

    rmse_lur = float(np.sqrt(np.mean((pred_lur - true_pm25) ** 2)))
    rmse_hybrid = float(np.sqrt(np.mean((pred_pm25 - true_pm25) ** 2)))
    pop_weighted_pm25 = float((pop * pred_pm25).sum() / pop.sum())
    pct_above_who = float(100.0 * pop[pred_pm25 > 15.0].sum() / pop.sum())

    metrics = {
        "n_monitors": int(n_monitors),
        "rmse_lur_only": round(rmse_lur, 3),
        "rmse_hybrid_lur_idw": round(rmse_hybrid, 3),
        "pop_weighted_pm25": round(pop_weighted_pm25, 2),
        "who_24h_exceed_pop_pct": round(pct_above_who, 1),
        "r2_fit": round(float(model.score(X_mon, y_mon)), 3),
    }
    summary = (
        f"Hybrid LUR+IDW downscaling from {n_monitors} monitors achieved RMSE={rmse_hybrid:.2f} µg/m³ "
        f"(vs {rmse_lur:.2f} LUR-only, R²={metrics['r2_fit']:.2f}). "
        f"Population-weighted PM2.5={pop_weighted_pm25:.1f} µg/m³; {pct_above_who:.1f}% of residents exceed WHO 15 µg/m³."
    )
    return {
        "metrics": metrics,
        "tables": {
            "coefficients": pd.DataFrame(
                {"covariate": ["Road Density", "TROPOMI NO2", "Tree Canopy"], "beta": np.round(model.coef_, 3)}
            )
        },
        "true_pm25": true_pm25,
        "pred_pm25": pred_pm25,
        "mx": mx,
        "my": my,
        "summary": summary,
    }


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 12.1: LST vs NDVI Physical Cooling Relationship
    fig, ax = plt.subplots(figsize=(9.8, 4.3))
    x = res_a["ndvi"].ravel()[::8]
    y = res_a["lst_c"].ravel()[::8]
    ax.scatter(x, y, s=12, alpha=0.35, color=ORANGE, edgecolor="none", label="Urban / Suburban Pixels")
    m, b = np.polyfit(x, y, 1)
    xs = np.linspace(0.05, 0.88, 50)
    ax.plot(xs, m * xs + b, color=NAVY, lw=2.3, label=f"Linear Fit: LST = {b:.1f} {m:.1f}·NDVI  (r = {res_a['metrics']['lst_ndvi_corr']:.2f})")
    ax.axvline(0.55, color=GREEN, ls="--", lw=1.7, label="Rural Vegetated Baseline (NDVI > 0.55)")
    ax.axhline(res_a["metrics"]["rural_baseline_lst_c"], color=TEAL, ls=":", lw=1.7, label=f"Baseline T_rural = {res_a['metrics']['rural_baseline_lst_c']:.1f} °C")
    ax.set_title("Chapter 12 — Surface Urban Heat Island Physics: Cooling Effect of Urban Canopy (LST vs. NDVI)")
    ax.set_xlabel("Sentinel / Landsat NDVI")
    ax.set_ylabel("Land Surface Temperature (°C)")
    ax.legend(fontsize=8.2)
    ax.grid(True, alpha=0.45)
    paths.append(save_figure(fig, output_dir / "ch12_fig01_suhi_lst_ndvi_relationship.png"))

    # Figure 12.2: SUHI Hotspots & Cooling-Center Gaps (Example A)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    im0 = axes[0].imshow(res_a["suhi_c"], origin="lower", cmap="inferno", vmin=-2, vmax=9)
    axes[0].set_title("(a) SUHI Intensity (°C)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="°C above rural")

    from matplotlib.colors import ListedColormap

    gap_vis = np.where(res_a["gap_mask"], 2, np.where(res_a["hotspot"], 1, 0))
    axes[1].imshow(gap_vis, origin="lower", cmap=ListedColormap(["#E2E8F0", "#2E8B57", "#B22222"]), vmin=0, vmax=2)
    axes[1].scatter(res_a["cc_x"], res_a["cc_y"], s=55, c=CYAN, edgecolor=NAVY, marker="^", lw=0.8, label="Cooling Centers")
    axes[1].set_title(f"(b) Service Gaps ({res_a['metrics']['underserved_hotspot_km2']:.1f} km²)")
    axes[1].legend(loc="lower left", fontsize=7.5)

    zdf = res_a["tables"]["zones"]
    axes[2].bar(["Covered\nHotspot", "Underserved\nGap"], zdf["area_km2"].values[:2], color=[GREEN, CRIMSON], width=0.52)
    for i, v in enumerate(zdf["area_km2"].values[:2]):
        axes[2].text(i, v + 0.5, f"{v:.1f} km²", ha="center", fontsize=8.8, fontweight="bold", color=NAVY)
    axes[2].set_title(f"(c) Coverage Gap: {res_a['metrics']['coverage_gap_pct']:.1f}%")
    axes[2].set_ylabel("Area (km²)")
    axes[2].grid(axis="y", alpha=0.45)
    fig.suptitle("Chapter 12 — Example A: Intra-Urban Heat Risk & Cooling-Center Gap Analysis", fontsize=12.2, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch12_fig02_heat_hotspots_cooling_gaps.png"))

    # Figure 12.3: PM2.5 Downscaling (Example B)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    im0 = axes[0].imshow(res_b["true_pm25"], origin="lower", cmap="YlOrRd", vmin=5, vmax=26)
    axes[0].scatter(res_b["mx"], res_b["my"], s=24, c=CYAN, edgecolor=NAVY, lw=0.5, label=f"Monitors (n={res_b['metrics']['n_monitors']})")
    axes[0].set_title("(a) Reference PM₂.₅ & Monitors")
    axes[0].legend(loc="upper left", fontsize=7.4)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="µg/m³")

    im1 = axes[1].imshow(res_b["pred_pm25"], origin="lower", cmap="YlOrRd", vmin=5, vmax=26)
    axes[1].set_title(f"(b) Hybrid LUR+IDW (RMSE={res_b['metrics']['rmse_hybrid_lur_idw']:.2f})")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="µg/m³")

    err = res_b["pred_pm25"] - res_b["true_pm25"]
    axes[2].hist(err.ravel(), bins=28, color=TEAL, edgecolor="white", alpha=0.85)
    axes[2].axvline(0, color=CRIMSON, ls="--", lw=1.6)
    axes[2].set_title("(c) Prediction Residual Distribution")
    axes[2].set_xlabel("Predicted − Reference PM₂.₅ (µg/m³)")
    axes[2].set_ylabel("Grid Cells")
    axes[2].grid(axis="y", alpha=0.45)
    fig.suptitle("Chapter 12 — Example B: Satellite & Land-Use Regression PM₂.₅ Downscaling", fontsize=12.2, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch12_fig03_pm25_downscaling_exposure.png"))
    return paths
