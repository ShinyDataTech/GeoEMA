"""Chapter 10: Wildfire Detection, Spread Forecasting & Post-Fire Recovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geoema.core import (
    AMBER,
    CRIMSON,
    GREEN,
    NAVY,
    ORANGE,
    PURPLE,
    SLATE,
    TEAL,
    apply_book_style,
    compute_slope_deg,
    make_rng,
    save_figure,
)

CHAPTER_META: dict[str, Any] = {
    "chapter": 10,
    "part": 3,
    "title": "Wildfire Detection, Spread Forecasting & Post-Fire Recovery",
    "slug": "ch10_wildfire",
    "opengeos_tools": ["geemap", "whitebox-python", "segment-geospatial", "geoai", "leafmap"],
    "example_a_name": "Burn-Severity Mapping & Watershed Erosion Risk",
    "example_b_name": "Spatiotemporal Fire Spread & 5-Year Post-Fire Recovery Trajectory",
    "equations_latex": [
        r"\operatorname{NBR} = \frac{\rho_{\text{NIR}} - \rho_{\text{SWIR2}}}{\rho_{\text{NIR}} + \rho_{\text{SWIR2}}}, \qquad \operatorname{dNBR} = 1000\left(\operatorname{NBR}_{\text{pre}} - \operatorname{NBR}_{\text{post}}\right)",
        r"\operatorname{RdNBR} = \frac{\operatorname{dNBR}}{\sqrt{|\operatorname{NBR}_{\text{pre}}|}}",
        r"R_{\text{spread}} = R_0 \cdot (1 + \phi_w + \phi_s), \quad \phi_s = 5.275\,\beta^{-0.3}(\tan\theta)^2",
    ],
}


def run_example_a(
    slope_risk_deg: float = 20.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: Sentinel-2 dNBR burn severity & steep-slope debris-flow screening."""
    rng = make_rng(seed)
    n = 100
    yy, xx = np.mgrid[0:n, 0:n]
    # Mountainous foothill watershed DEM (steep canyon walls)
    dem = 420 + 280 * np.exp(-((xx - 24) ** 2) / 900.0) + 320 * np.exp(-((xx - 78) ** 2) / 700.0) + 1.8 * yy
    slope = compute_slope_deg(dem, cell_size_m=30.0)

    nbr_pre = np.clip(0.56 + 0.14 * np.sin(yy / 18.0) + rng.normal(0, 0.04, (n, n)), 0.18, 0.85)
    # Elliptical wind-driven burn scar
    burn_dist = ((xx - 52) / 26.0) ** 2 + ((yy - 50) / 22.0) ** 2
    burn_drop = np.clip(0.92 * np.exp(-burn_dist * 1.15), 0.0, 0.90)
    nbr_post = np.clip(nbr_pre - burn_drop + rng.normal(0, 0.035, (n, n)), -0.45, 0.82)
    dnbr = 1000.0 * (nbr_pre - nbr_post)
    rdnbr = dnbr / np.sqrt(np.maximum(np.abs(nbr_pre), 0.05))

    # USGS burn severity classes
    sev = np.zeros_like(dnbr, dtype=int)
    sev[(dnbr >= 100) & (dnbr < 270)] = 1  # Low
    sev[(dnbr >= 270) & (dnbr < 440)] = 2  # Mod-Low
    sev[(dnbr >= 440) & (dnbr < 660)] = 3  # Mod-High
    sev[dnbr >= 660] = 4                    # High

    erosion_risk = (sev >= 3) & (slope >= slope_risk_deg)
    px_km2 = (100.0 ** 2) / 1e6
    names = {0: "Unburned", 1: "Low", 2: "Moderate-Low", 3: "Moderate-High", 4: "High"}
    sev_rows = [
        {"class_id": k, "severity": names[k], "area_km2": round(float((sev == k).sum() * px_km2), 2)}
        for k in range(5)
    ]
    sev_df = pd.DataFrame(sev_rows)
    burned_km2 = float((sev >= 1).sum() * px_km2)
    high_km2 = float((sev >= 3).sum() * px_km2)
    erosion_km2 = float(erosion_risk.sum() * px_km2)

    metrics = {
        "total_burned_km2": round(burned_km2, 2),
        "mod_high_to_high_km2": round(high_km2, 2),
        "erosion_priority_km2": round(erosion_km2, 2),
        "slope_threshold_deg": float(slope_risk_deg),
        "mean_dnbr_burned": round(float(dnbr[sev >= 1].mean()), 1) if (sev >= 1).any() else 0.0,
        "mean_rdnbr_high": round(float(rdnbr[sev == 4].mean()), 1) if (sev == 4).any() else 0.0,
    }
    summary = (
        f"USGS dNBR classified {burned_km2:.1f} km² burned ({high_km2:.1f} km² Mod-High/High). "
        f"Intersecting with steep slopes (≥{slope_risk_deg:.0f}°) flagged {erosion_km2:.2f} km² "
        f"of priority post-fire debris-flow / erosion hazard."
    )
    return {
        "metrics": metrics,
        "tables": {"severity": sev_df},
        "dnbr": dnbr,
        "sev": sev,
        "slope": slope,
        "erosion_risk": erosion_risk,
        "summary": summary,
    }


def run_example_b(
    wind_ms: float = 12.0,
    slope_deg: float = 22.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Rothermel-inspired spread rate sensitivity & 5-year recovery curve."""
    rng = make_rng(seed + 29)
    # Wind-slope spread rate grid (m/min)
    r0 = 3.2
    phi_w = 0.045 * (wind_ms ** 1.65)
    phi_s = 5.275 * (0.015 ** -0.3) * (np.tan(np.radians(slope_deg)) ** 2) * 0.25
    spread_rate_m_min = r0 * (1.0 + phi_w + phi_s)

    # 5-year post-fire NDVI recovery trajectories by severity class
    years = np.linspace(0, 5, 21)
    rec_low = 0.44 + 0.24 * (1.0 - np.exp(-years / 1.1)) + rng.normal(0, 0.008, years.size)
    rec_mod = 0.28 + 0.34 * (1.0 - np.exp(-years / 2.2)) + rng.normal(0, 0.010, years.size)
    rec_high = 0.14 + 0.31 * (1.0 - np.exp(-years / 4.1)) + rng.normal(0, 0.012, years.size)
    baseline = 0.69

    # Spread contours across wind speeds
    winds = np.linspace(0, 22, 12)
    r_flat = r0 * (1.0 + 0.045 * winds ** 1.65)
    r_steep = r0 * (1.0 + 0.045 * winds ** 1.65 + 5.275 * (0.015 ** -0.3) * (np.tan(np.radians(25.0)) ** 2) * 0.25)

    metrics = {
        "wind_ms": float(wind_ms),
        "slope_deg": float(slope_deg),
        "spread_rate_m_min": round(float(spread_rate_m_min), 2),
        "spread_ha_per_hr": round(float(np.pi * (spread_rate_m_min * 60) * (spread_rate_m_min * 28) / 10000.0), 1),
        "yr5_recovery_low_pct": round(float(100 * rec_low[-1] / baseline), 1),
        "yr5_recovery_high_pct": round(float(100 * rec_high[-1] / baseline), 1),
    }
    rec_df = pd.DataFrame(
        {"year_post_fire": np.round(years, 2), "low_sev_ndvi": np.round(rec_low, 3), "mod_sev_ndvi": np.round(rec_mod, 3), "high_sev_ndvi": np.round(rec_high, 3)}
    )
    summary = (
        f"At wind={wind_ms:.1f} m/s and slope={slope_deg:.0f}°, estimated head-fire spread rate is "
        f"{metrics['spread_rate_m_min']:.1f} m/min (~{metrics['spread_ha_per_hr']:.0f} ha/hr). "
        f"By Year 5, low-severity stands recovered {metrics['yr5_recovery_low_pct']:.1f}% of baseline NDVI "
        f"vs only {metrics['yr5_recovery_high_pct']:.1f}% for high-severity scars."
    )
    return {
        "metrics": metrics,
        "tables": {"recovery": rec_df.iloc[::4].reset_index(drop=True)},
        "years": years,
        "rec_low": rec_low,
        "rec_mod": rec_mod,
        "rec_high": rec_high,
        "baseline": baseline,
        "winds": winds,
        "r_flat": r_flat,
        "r_steep": r_steep,
        "summary": summary,
    }


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 10.1: Spectral Physics of Fire & dNBR Classes
    fig, ax = plt.subplots(figsize=(10.2, 4.1))
    wl = np.array([490, 560, 665, 842, 1610, 2190])
    healthy = np.array([0.04, 0.08, 0.05, 0.44, 0.21, 0.09])
    burned = np.array([0.05, 0.06, 0.08, 0.14, 0.23, 0.24])
    ax.plot(wl, healthy, "o-", color=GREEN, lw=2.4, ms=7, label="Pre-Fire Healthy Canopy (NBR = +0.66)")
    ax.plot(wl, burned, "s--", color=CRIMSON, lw=2.4, ms=7, label="Post-Fire Severe Burn Scar (NBR = −0.26)")
    ax.axvspan(800, 885, color=TEAL, alpha=0.12, label="NIR Band (Drops steeply after fire)")
    ax.axvspan(2100, 2280, color=ORANGE, alpha=0.14, label="SWIR2 Band (Rises sharply: char/soil)")
    ax.annotate("ΔNIR drop", xy=(842, 0.14), xytext=(1050, 0.34), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4), fontsize=9, fontweight="bold", color=NAVY)
    ax.annotate("ΔSWIR2 rise", xy=(2190, 0.24), xytext=(1780, 0.34), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4), fontsize=9, fontweight="bold", color=ORANGE)
    ax.set_title("Chapter 10 — Physical Spectral Basis of NBR and Differenced NBR (dNBR)")
    ax.set_xlabel("Sentinel-2 Wavelength (nm)")
    ax.set_ylabel("Surface Reflectance")
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(True, alpha=0.45)
    paths.append(save_figure(fig, output_dir / "ch10_fig01_fire_spectral_dnbr_physics.png"))

    # Figure 10.2: Burn Severity & Erosion Risk (Example A)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    from matplotlib.colors import ListedColormap

    im0 = axes[0].imshow(res_a["dnbr"], origin="lower", cmap="inferno_r", vmin=-50, vmax=800)
    axes[0].set_title("(a) Differenced NBR (dNBR × 1000)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    cmap_sev = ListedColormap(["#4CAF50", "#FFEB3B", "#FF9800", "#E65100", "#7F0000"])
    axes[1].imshow(res_a["sev"], origin="lower", cmap=cmap_sev, vmin=0, vmax=4)
    axes[1].set_title("(b) USGS Burn Severity Classes")

    axes[2].imshow(res_a["slope"], origin="lower", cmap="Greys", alpha=0.75)
    axes[2].imshow(np.where(res_a["erosion_risk"], 1, np.nan), origin="lower", cmap=ListedColormap([CRIMSON]), alpha=0.88)
    axes[2].set_title(f"(c) Debris-Flow Risk ({res_a['metrics']['erosion_priority_km2']:.2f} km²)")
    for ax in axes:
        ax.set_xlabel("Pixel Column")
        ax.set_ylabel("Pixel Row")
    fig.suptitle("Chapter 10 — Example A: Burn-Severity Mapping & Watershed Erosion Screening", fontsize=12.2, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch10_fig02_burn_severity_erosion_risk.png"))

    # Figure 10.3: Spread Rate & Recovery Trajectory (Example B)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
    axes[0].plot(res_b["winds"], res_b["r_flat"], "o-", color=TEAL, lw=2.2, label="Flat Terrain (0°)")
    axes[0].plot(res_b["winds"], res_b["r_steep"], "s-", color=CRIMSON, lw=2.2, label="Steep Slope (25°)")
    axes[0].scatter([res_b["metrics"]["wind_ms"]], [res_b["metrics"]["spread_rate_m_min"]], s=120, color=AMBER, edgecolor=NAVY, zorder=5,
                    label=f"Scenario ({res_b['metrics']['spread_rate_m_min']:.1f} m/min)")
    axes[0].set_title("(a) Wind & Slope Head-Fire Spread Rate")
    axes[0].set_xlabel("Wind Speed (m/s)")
    axes[0].set_ylabel("Estimated Spread Rate (m/min)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.45)

    yrs = res_b["years"]
    axes[1].axhline(res_b["baseline"], color=NAVY, ls="--", lw=1.4, label="Pre-Fire Baseline NDVI")
    axes[1].plot(yrs, res_b["rec_low"], "o-", color=GREEN, lw=2.0, label="Low Severity")
    axes[1].plot(yrs, res_b["rec_mod"], "s-", color=AMBER, lw=2.0, label="Moderate Severity")
    axes[1].plot(yrs, res_b["rec_high"], "^-", color=CRIMSON, lw=2.0, label="High Severity")
    axes[1].set_title("(b) 5-Year Post-Fire Vegetation Recovery")
    axes[1].set_xlabel("Years Post-Fire")
    axes[1].set_ylabel("Median Dry-Season NDVI")
    axes[1].set_ylim(0.1, 0.78)
    axes[1].legend(fontsize=8.0)
    axes[1].grid(True, alpha=0.45)
    fig.suptitle("Chapter 10 — Example B: Fire Spread Sensitivity & Recovery Monitoring", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch10_fig03_spread_and_recovery_trajectory.png"))
    return paths
