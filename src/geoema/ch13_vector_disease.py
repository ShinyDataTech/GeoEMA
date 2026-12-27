"""Chapter 13: Vector-Borne & Infectious Disease Risk Mapping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geoema.core import (
    AMBER,
    CRIMSON,
    GREEN,
    LIGHT_GRAY,
    NAVY,
    ORANGE,
    PURPLE,
    SLATE,
    TEAL,
    apply_book_style,
    build_grid_gdf,
    empirical_bayes_smooth,
    local_morans_i,
    make_rng,
    queen_weights_matrix,
    save_figure,
)

CHAPTER_META: dict[str, Any] = {
    "chapter": 13,
    "part": 4,
    "title": "Vector-Borne & Infectious Disease Risk Mapping",
    "slug": "ch13_vector_disease",
    "opengeos_tools": ["geemap", "segment-geospatial", "leafmap", "geoai"],
    "example_a_name": "Standing-Water & Vegetation Risk Surface for Vector Surveillance",
    "example_b_name": "Empirical Bayes Rate Smoothing, LISA Clusters & Rainfall Lag Forecast",
    "equations_latex": [
        r"\operatorname{VRI} = w_w \cdot \widetilde{\operatorname{NDWI}} + w_v \cdot \widetilde{\operatorname{NDVI}} + w_r \cdot \widetilde{R}_{\text{60d}}",
        r"\hat{\theta}_i^{\text{EB}} = \gamma_i r_i + (1 - \gamma_i)\hat{\mu}, \qquad \gamma_i = \frac{\hat{\tau}^2}{\hat{\tau}^2 + \hat{\mu}/P_i}",
        r"y_t = \alpha + \sum_{\ell=0}^{L} \beta_\ell R_{t-\ell} + \delta T_{t-2} + \varepsilon_t",
    ],
}


def run_example_a(
    vri_thresh: float = 0.65,
    w_water: float = 0.45,
    w_veg: float = 0.30,
    w_rain: float = 0.25,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: Seasonal standing-water, vegetation & rainfall Vector Receptivity Index."""
    rng = make_rng(seed)
    n = 90
    yy, xx = np.mgrid[0:n, 0:n]
    # Standing-water depression clusters + vegetated margins
    wet1 = np.exp(-(((xx - 28) ** 2) / 170.0 + ((yy - 60) ** 2) / 150.0))
    wet2 = np.exp(-(((xx - 66) ** 2) / 210.0 + ((yy - 32) ** 2) / 190.0))
    ndwi_s = np.clip(0.15 + 0.78 * np.maximum(wet1, wet2) + rng.normal(0, 0.05, (n, n)), 0.0, 1.0)
    ndvi_s = np.clip(0.32 + 0.56 * np.exp(-(((xx - 48) ** 2) / 520.0 + ((yy - 48) ** 2) / 520.0)) + rng.normal(0, 0.05, (n, n)), 0.0, 1.0)
    rain_s = np.clip(0.45 + 0.45 * (yy / n) + rng.normal(0, 0.04, (n, n)), 0.0, 1.0)

    wt_sum = max(w_water + w_veg + w_rain, 1e-6)
    vri = (w_water * ndwi_s + w_veg * ndvi_s + w_rain * rain_s) / wt_sum
    priority = vri >= vri_thresh

    metrics = {
        "vri_threshold": float(vri_thresh),
        "mean_vri": round(float(vri.mean()), 3),
        "max_vri": round(float(vri.max()), 3),
        "priority_zone_pct": round(float(100.0 * priority.mean()), 1),
        "recommended_traps": int(np.clip(round(priority.mean() * 140), 5, 45)),
    }
    summary = (
        f"Composite Vector Receptivity Index (mean={metrics['mean_vri']:.3f}, max={metrics['max_vri']:.3f}) "
        f"flagged {metrics['priority_zone_pct']:.1f}% of district area (≥{vri_thresh:.2f}) "
        f"for {metrics['recommended_traps']} prioritized mosquito traps."
    )
    return {
        "metrics": metrics,
        "tables": {
            "weights": pd.DataFrame(
                [
                    {"component": "Standing Water (NDWI)", "weight": round(w_water / wt_sum, 2)},
                    {"component": "Vegetation Shelter (NDVI)", "weight": round(w_veg / wt_sum, 2)},
                    {"component": "60-day Rainfall (CHIRPS)", "weight": round(w_rain / wt_sum, 2)},
                ]
            )
        },
        "ndwi_s": ndwi_s,
        "ndvi_s": ndvi_s,
        "vri": vri,
        "priority": priority,
        "summary": summary,
    }


def run_example_b(
    grid_n: int = 8,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Empirical Bayes rate smoothing, LISA hotspots, & distributed-lag rainfall curve."""
    rng = make_rng(seed + 47)
    bbox = (-122.38, 47.45, -122.15, 47.62)
    gdf = build_grid_gdf(bbox, nx=grid_n, ny=grid_n, id_prefix="T")
    n = grid_n * grid_n
    yy, xx = np.mgrid[0:grid_n, 0:grid_n]
    true_rate = (0.0012 + 0.0042 * np.exp(-(((xx - 2.3) ** 2 + (yy - 5.0) ** 2) / 5.5))).ravel()
    # Mix small-population and large-population tracts to demonstrate EB shrinkage
    pop = rng.integers(120, 4800, size=n)
    cases = rng.poisson(pop * true_rate)

    raw_rate, eb_rate = empirical_bayes_smooth(cases, pop)
    W = queen_weights_matrix(grid_n, grid_n, row_standardize=True)
    lisa = local_morans_i(eb_rate, W, permutations=199, alpha=alpha, seed=seed)

    gdf["population"] = pop
    gdf["cases"] = cases
    gdf["raw_per_1k"] = np.round(raw_rate * 1000.0, 2)
    gdf["eb_per_1k"] = np.round(eb_rate * 1000.0, 2)
    gdf["lisa_cluster"] = lisa["cluster"]

    # Distributed-lag response curve (0..8 weeks after heavy rain anomaly)
    lags = np.arange(0, 9)
    lag_rr = np.array([1.02, 1.09, 1.28, 1.54, 1.62, 1.44, 1.22, 1.09, 1.03])
    lag_ci = np.array([0.08, 0.10, 0.13, 0.15, 0.16, 0.14, 0.12, 0.11, 0.09])

    metrics = {
        "n_tracts": n,
        "total_cases": int(cases.sum()),
        "raw_rate_std_per_1k": round(float(gdf["raw_per_1k"].std()), 2),
        "eb_rate_std_per_1k": round(float(gdf["eb_per_1k"].std()), 2),
        "hh_cluster_tracts": int((gdf["lisa_cluster"] == "HH (High-High)").sum()),
        "peak_lag_weeks": int(lags[np.argmax(lag_rr)]),
        "peak_relative_risk": round(float(lag_rr.max()), 2),
    }
    summary = (
        f"Empirical Bayes smoothing across {n} tracts ({int(cases.sum())} cases) reduced rate dispersion "
        f"from {metrics['raw_rate_std_per_1k']:.2f} to {metrics['eb_rate_std_per_1k']:.2f} per 1,000. "
        f"LISA flagged {metrics['hh_cluster_tracts']} HH cluster tracts; rainfall risk peaks at lag {metrics['peak_lag_weeks']} weeks (RR={metrics['peak_relative_risk']:.2f})."
    )
    return {
        "metrics": metrics,
        "tables": {"lags": pd.DataFrame({"lag_weeks": lags, "relative_risk": lag_rr, "ci_half": lag_ci})},
        "gdf": gdf,
        "lags": lags,
        "lag_rr": lag_rr,
        "lag_ci": lag_ci,
        "summary": summary,
    }


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 13.1: Ecological-Epidemiological Lag Pathway
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    ax.text(5.0, 3.68, "Ecological-to-Clinical Pathway in Satellite Vector-Borne Disease Surveillance", ha="center", fontsize=12.4, fontweight="bold", color=NAVY)
    nodes = [
        (0.3, 1.15, 2.05, 1.95, "#E3F2FD", TEAL, "Week 0\nRain & Heat", "CHIRPS rainfall\nMODIS / Landsat LST\nStanding-water pulse"),
        (2.75, 1.15, 2.05, 1.95, "#E8F5E9", GREEN, "Weeks 1–2\nLarval Habitat", "Sentinel-2 NDWI\nsamgeo micro-ponds\nNDVI canopy shelter"),
        (5.20, 1.15, 2.05, 1.95, "#FFF3E0", ORANGE, "Weeks 3–4\nVector Emergence", "Adult biting density\nPrioritized trapping\nLarvicide window"),
        (7.65, 1.15, 2.05, 1.95, "#FDECEC", CRIMSON, "Weeks 4–6\nClinical Cases", "EB-smoothed incidence\nLISA HH clusters\nClinic readiness"),
    ]
    for x, y, w, h, fc, ec, title, body in nodes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1", facecolor=fc, edgecolor=ec, lw=1.7))
        ax.text(x + w / 2, y + h - 0.45, title, ha="center", va="center", fontsize=9.1, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.72, body, ha="center", va="center", fontsize=7.8, color="#1E293B", linespacing=1.42)
    for xa in (2.40, 4.85, 7.30):
        ax.annotate("", xy=(xa + 0.3, 2.12), xytext=(xa - 0.02, 2.12), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", color=SLATE, lw=1.6))
    ax.text(5.0, 0.50, "Actionable Window: Remote sensing reveals receptivity 2–5 weeks BEFORE peak hospital reporting.", ha="center", fontsize=8.5, fontweight="bold", color=NAVY)
    paths.append(save_figure(fig, output_dir / "ch13_fig01_vector_ecology_lag_conceptual.png"))

    # Figure 13.2: Vector Receptivity Surface (Example A)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    im0 = axes[0].imshow(res_a["ndwi_s"], origin="lower", cmap="Blues", vmin=0, vmax=1)
    axes[0].set_title("(a) Standing Water Score (NDWI)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(res_a["vri"], origin="lower", cmap="YlOrRd", vmin=0.1, vmax=0.95)
    axes[1].set_title("(b) Composite VRI Score")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    from matplotlib.colors import ListedColormap

    axes[2].imshow(res_a["vri"], origin="lower", cmap="Greys", alpha=0.55)
    axes[2].imshow(np.where(res_a["priority"], 1, np.nan), origin="lower", cmap=ListedColormap([CRIMSON]), alpha=0.88)
    axes[2].set_title(f"(c) Priority Traps ({res_a['metrics']['priority_zone_pct']:.1f}% Area)")
    for ax in axes:
        ax.set_xlabel("Pixel Column")
        ax.set_ylabel("Pixel Row")
    fig.suptitle("Chapter 13 — Example A: Standing-Water & Vector Receptivity Surveillance", fontsize=12.2, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch13_fig02_receptivity_trapping_map.png"))

    # Figure 13.3: EB Smoothing, LISA & Rainfall Lag Curve (Example B)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    gdf = res_b["gdf"]
    axes[0].scatter(gdf["population"], gdf["raw_per_1k"], s=26, alpha=0.55, color=ORANGE, label="Raw Rate")
    axes[0].scatter(gdf["population"], gdf["eb_per_1k"], s=26, alpha=0.85, color=NAVY, label="EB Smoothed")
    axes[0].set_title("(a) Small-Area EB Shrinkage")
    axes[0].set_xlabel("Tract Population")
    axes[0].set_ylabel("Incidence per 1,000")
    axes[0].legend(fontsize=7.8)
    axes[0].grid(True, alpha=0.4)

    cmap_l = {"HH (High-High)": CRIMSON, "LL (Low-Low)": TEAL, "HL (High-Low)": AMBER, "LH (Low-High)": PURPLE, "Not Significant": LIGHT_GRAY}
    gdf.plot(ax=axes[1], color=gdf["lisa_cluster"].map(cmap_l), edgecolor="white", lw=0.5)
    axes[1].set_title(f"(b) LISA Clusters (HH={res_b['metrics']['hh_cluster_tracts']})")
    axes[1].set_xlabel("Longitude (°)")
    axes[1].set_ylabel("Latitude (°)")
    axes[1].legend(handles=[mpatches.Patch(color=c, label=k) for k, c in cmap_l.items()], loc="lower right", fontsize=6.4)

    lags, rr, ci = res_b["lags"], res_b["lag_rr"], res_b["lag_ci"]
    axes[2].plot(lags, rr, "o-", color=CRIMSON, lw=2.2, label="Relative Risk (RR)")
    axes[2].fill_between(lags, rr - ci, rr + ci, color=CRIMSON, alpha=0.18, label="95% CI")
    axes[2].axhline(1.0, color=NAVY, ls="--", lw=1.2)
    axes[2].set_title("(c) Rainfall-to-Case Lag Curve")
    axes[2].set_xlabel("Lag (Weeks Post-Rain)")
    axes[2].set_ylabel("Relative Risk (RR)")
    axes[2].legend(fontsize=7.8)
    axes[2].grid(True, alpha=0.4)
    fig.suptitle("Chapter 13 — Example B: Empirical Bayes Smoothing, LISA & Distributed-Lag Forecast", fontsize=12.2, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch13_fig03_eb_smoothing_lisa_lags.png"))
    return paths
