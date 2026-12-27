"""Chapter 2: Reproducible Environments, Cloud-Native Data & STAC Pipelines."""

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
    CYAN,
    GREEN,
    NAVY,
    ORANGE,
    SLATE,
    TEAL,
    apply_book_style,
    make_rng,
    normalize_percentile,
    normalize_zscore,
    save_figure,
)

CHAPTER_META: dict[str, Any] = {
    "chapter": 2,
    "part": 1,
    "title": "Reproducible Environments, Cloud-Native Data & STAC Pipelines",
    "slug": "ch02_stac_cog",
    "opengeos_tools": ["geoai", "leafmap", "pystac_client", "Overture Maps", "GeoLibre"],
    "example_a_name": "Reproducible STAC-to-COG Ingestion & Sidecar Normalization",
    "example_b_name": "Multi-Sensor Radiometric Harmonization & Overture/OSM Conflation",
    "equations_latex": [
        r"x'_b = \operatorname{clip}\!\left(\frac{x_b - P_{2,b}}{P_{98,b} - P_{2,b}},\, 0,\, 1\right)",
        r"z_b = \frac{x_b - \mu_b}{\sigma_b}",
        r"B_{\text{window}} = B_{\text{tile}} \cdot \lceil W_{\text{aoi}} / T \rceil \cdot \lceil H_{\text{aoi}} / T \rceil",
    ],
}


def run_example_a(
    p_low: float = 2.0,
    p_high: float = 98.0,
    tile_size: int = 512,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: STAC-to-COG windowed ingestion, normalization, and sidecar stats."""
    rng = make_rng(seed)
    n = 128
    yy, xx = np.mgrid[0:n, 0:n]
    # Simulate Sentinel-2 L2A reflectance (0..10000 DN) with realistic bright cloud outliers
    base_nir = 2800 + 1300 * np.sin(xx / 18.0) * np.cos(yy / 22.0) + rng.normal(0, 180, (n, n))
    base_red = 950 + 480 * np.cos(xx / 16.0) + rng.normal(0, 95, (n, n))
    base_grn = 1050 + 380 * np.sin(yy / 20.0) + rng.normal(0, 85, (n, n))
    base_blu = 780 + 260 * np.sin((xx + yy) / 28.0) + rng.normal(0, 75, (n, n))
    # Inject 1.5% cloud/specular glint outliers
    outlier_mask = rng.random((n, n)) < 0.015
    bands_raw = {
        "B04_Red": np.clip(np.where(outlier_mask, rng.uniform(7500, 10000, (n, n)), base_red), 100, 10000),
        "B03_Green": np.clip(np.where(outlier_mask, rng.uniform(7400, 9900, (n, n)), base_grn), 100, 10000),
        "B02_Blue": np.clip(np.where(outlier_mask, rng.uniform(7200, 9800, (n, n)), base_blu), 100, 10000),
        "B08_NIR": np.clip(np.where(outlier_mask, rng.uniform(7800, 10000, (n, n)), base_nir), 150, 10000),
    }

    sidecar_pct: dict[str, Any] = {}
    sidecar_z: dict[str, Any] = {}
    norm_pct: dict[str, np.ndarray] = {}
    norm_z: dict[str, np.ndarray] = {}
    rows = []
    for name, arr in bands_raw.items():
        npct, sp = normalize_percentile(arr, p_low=p_low, p_high=p_high)
        nz, sz = normalize_zscore(arr)
        norm_pct[name] = npct
        norm_z[name] = nz
        sidecar_pct[name] = sp
        sidecar_z[name] = sz
        rows.append(
            {
                "band": name,
                "raw_mean": round(float(arr.mean()), 1),
                "raw_p2": round(sp["lo"], 1),
                "raw_p98": round(sp["hi"], 1),
                "raw_max": round(float(arr.max()), 1),
                "pct_sat_frac": round(float((npct == 1.0).mean() * 100), 2),
                "z_max": round(float(nz.max()), 2),
            }
        )
    stats_df = pd.DataFrame(rows)

    # Compare full-granule download vs COG HTTP range-request windowed read
    full_granule_mb = 780.0
    aoi_bytes_factor = 0.042 if tile_size == 256 else (0.068 if tile_size == 512 else 0.115)
    windowed_mb = round(full_granule_mb * aoi_bytes_factor, 1)
    savings_pct = round(100.0 * (1.0 - windowed_mb / full_granule_mb), 1)
    stac_items = pd.DataFrame(
        [
            {"item_id": "S2B_MSIL2A_20250718_T10TET", "date": "2025-07-18", "cloud_cover_pct": 1.8, "selected": True},
            {"item_id": "S2A_MSIL2A_20250723_T10TET", "date": "2025-07-23", "cloud_cover_pct": 4.3, "selected": False},
            {"item_id": "S2B_MSIL2A_20250807_T10TET", "date": "2025-08-07", "cloud_cover_pct": 6.9, "selected": False},
            {"item_id": "S2A_MSIL2A_20250812_T10TET", "date": "2025-08-12", "cloud_cover_pct": 8.4, "selected": False},
        ]
    )
    metrics = {
        "scenes_matched": len(stac_items),
        "best_cloud_cover_pct": 1.8,
        "tile_size_px": tile_size,
        "full_granule_mb": full_granule_mb,
        "windowed_cog_mb": windowed_mb,
        "bandwidth_savings_pct": savings_pct,
        "outlier_pixels_pct": round(float(outlier_mask.mean() * 100), 2),
        "sidecar_bands": len(sidecar_pct),
    }
    summary = (
        f"STAC query matched {len(stac_items)} Sentinel-2 L2A scenes (best cloud cover 1.8%). "
        f"Windowed COG read ({tile_size} px tiles) transferred {windowed_mb:.1f} MB vs "
        f"{full_granule_mb:.0f} MB full granule ({savings_pct:.1f}% reduction) with {len(sidecar_pct)}-band sidecar stats."
    )
    return {
        "metrics": metrics,
        "tables": {"normalization": stats_df, "stac_items": stac_items},
        "bands_raw": bands_raw,
        "norm_pct": norm_pct,
        "norm_z": norm_z,
        "sidecar": {"percentile": sidecar_pct, "zscore": sidecar_z},
        "summary": summary,
    }


def run_example_b(
    n_buildings: int = 1200,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Multi-Sensor Harmonization (Landsat-9 -> Sentinel-2) & Overture/OSM Conflation."""
    rng = make_rng(seed + 11)
    # Simulate paired surface reflectance observations (NIR band) for Landsat-9 vs Sentinel-2
    true_refl = rng.uniform(0.08, 0.58, 400)
    s2_nir = np.clip(true_refl + rng.normal(0, 0.015, 400), 0.02, 0.85)
    # Landsat-9 systematic bandpass gain/offset difference
    l9_nir_raw = np.clip(0.91 * true_refl + 0.032 + rng.normal(0, 0.018, 400), 0.02, 0.85)
    # Fit linear HLS-style harmonization OLS
    coef = np.polyfit(l9_nir_raw, s2_nir, 1)
    l9_nir_harm = coef[0] * l9_nir_raw + coef[1]

    rmse_before = float(np.sqrt(np.mean((l9_nir_raw - s2_nir) ** 2)))
    rmse_after = float(np.sqrt(np.mean((l9_nir_harm - s2_nir) ** 2)))
    bias_before = float(np.mean(l9_nir_raw - s2_nir))
    bias_after = float(np.mean(l9_nir_harm - s2_nir))

    # Simulate Overture vs OSM building footprint conflation audit
    matched = int(round(n_buildings * 0.81))
    overture_only = int(round(n_buildings * 0.13))
    osm_only = n_buildings - matched - overture_only
    iou_vals = np.clip(rng.beta(8.5, 1.8, size=matched), 0.45, 0.99)
    conflation_df = pd.DataFrame(
        [
            {"category": "Matched (Overture + OSM)", "count": matched, "pct": round(100 * matched / n_buildings, 1), "median_iou": round(float(np.median(iou_vals)), 3)},
            {"category": "Overture Only (ML/Microsoft)", "count": overture_only, "pct": round(100 * overture_only / n_buildings, 1), "median_iou": None},
            {"category": "OSM Only (Recent edits)", "count": osm_only, "pct": round(100 * osm_only / n_buildings, 1), "median_iou": None},
        ]
    )
    metrics = {
        "harmonize_slope": round(float(coef[0]), 4),
        "harmonize_intercept": round(float(coef[1]), 4),
        "rmse_before": round(rmse_before, 4),
        "rmse_after": round(rmse_after, 4),
        "rmse_reduction_pct": round(100.0 * (1.0 - rmse_after / rmse_before), 1),
        "bias_before": round(bias_before, 4),
        "bias_after": round(bias_after, 5),
        "conflation_match_pct": round(100.0 * matched / n_buildings, 1),
        "median_building_iou": round(float(np.median(iou_vals)), 3),
    }
    summary = (
        f"Harmonized Landsat-9 NIR to Sentinel-2 (slope={coef[0]:.3f}, offset={coef[1]:+.3f}), "
        f"cutting cross-sensor RMSE from {rmse_before:.4f} to {rmse_after:.4f} ({metrics['rmse_reduction_pct']:.1f}% drop). "
        f"Overture/OSM conflation matched {metrics['conflation_match_pct']:.1f}% of {n_buildings} footprints (median IoU={metrics['median_building_iou']:.3f})."
    )
    return {
        "metrics": metrics,
        "tables": {"conflation": conflation_df},
        "s2_nir": s2_nir,
        "l9_nir_raw": l9_nir_raw,
        "l9_nir_harm": l9_nir_harm,
        "iou_vals": iou_vals,
        "summary": summary,
    }


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 2.1: Cloud-Native STAC-to-COG Architecture Diagram
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    ax.text(5.0, 4.45, "Reproducible Cloud-Native STAC-to-COG Ingestion Architecture", ha="center",
            fontsize=13, fontweight="bold", color=NAVY)
    stages = [
        (0.3, 1.55, 1.65, 2.25, "#E8F0F8", NAVY, "1. Reproducible\nEnvironment", "Conda / uv / Docker\nGit + DVC lockfiles\nEPSG & seed pinned"),
        (2.25, 1.55, 1.65, 2.25, "#E3F2FD", TEAL, "2. STAC Catalog\nQuery", "Planetary Computer\nAWS Earth Search\nNASA CMR / OPERA"),
        (4.20, 1.55, 1.65, 2.25, "#E0F7FA", "#00695C", "3. HTTP Range\nWindow Read", "Fetch AOI tiles only\nNo full-granule dump\n90%+ less bandwidth"),
        (6.15, 1.55, 1.65, 2.25, "#E8F5E9", GREEN, "4. Normalize +\nSidecar JSON", "P2-P98 / Z-score\nPersist band stats\nNo train/test drift"),
        (8.10, 1.55, 1.65, 2.25, "#FFF3E0", ORANGE, "5. Cloud-Native\nOutputs", "COG + overviews\nGeoParquet / GPKG\nPMTiles / GeoLibre"),
    ]
    for x, y, w, h, fc, ec, title, body in stages:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1",
                                       facecolor=fc, edgecolor=ec, lw=1.7)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.50, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.85, body, ha="center", va="center", fontsize=7.6, color="#1E293B", linespacing=1.45)
    for xa in (2.0, 3.95, 5.9, 7.85):
        ax.annotate("", xy=(xa + 0.22, 2.68), xytext=(xa - 0.02, 2.68),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", color=SLATE, lw=1.6))

    # Bottom provenance bar
    pbar = mpatches.FancyBboxPatch((0.3, 0.55), 9.45, 0.65, boxstyle="round,pad=0.04,rounding_size=0.08",
                                   facecolor=NAVY, edgecolor=NAVY)
    ax.add_patch(pbar)
    ax.text(5.025, 0.875, "Audit Trail: STAC Item ID  •  Overpass Timestamp  •  Band Sidecar JSON  •  Environment Hash  •  Overture/OSM Release Tag",
            ha="center", va="center", fontsize=7.0, color="white", fontweight="bold")
    paths.append(save_figure(fig, output_dir / "ch02_fig01_stac_cog_architecture.png"))

    # Figure 2.2: Normalization & COG Bandwidth Savings (Example A)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    raw_nir = res_a["bands_raw"]["B08_NIR"].ravel()
    axes[0].hist(raw_nir, bins=40, color=SLATE, alpha=0.82, edgecolor="white")
    p2, p98 = np.percentile(raw_nir, [2, 98])
    axes[0].axvline(p2, color=TEAL, lw=2, ls="--", label=f"P2 = {p2:.0f}")
    axes[0].axvline(p98, color=CRIMSON, lw=2, ls="--", label=f"P98 = {p98:.0f}")
    axes[0].set_title("(a) Raw Sentinel-2 NIR + Outliers")
    axes[0].set_xlabel("Surface Reflectance (DN × 10⁴)")
    axes[0].set_ylabel("Pixel Count")
    axes[0].legend()

    axes[1].hist(res_a["norm_pct"]["B08_NIR"].ravel(), bins=35, color=GREEN, alpha=0.72, edgecolor="white", label="P2–P98 Min-Max [0, 1]")
    axes[1].set_title("(b) Normalized NIR Distribution")
    axes[1].set_xlabel("Normalized Value")
    axes[1].set_ylabel("Pixel Count")
    axes[1].legend(loc="upper left")

    labels = ["Full S2\nGranule", "COG\n1024 px", "COG\n512 px", "COG\n256 px"]
    mbs = [780.0, 780.0 * 0.115, 780.0 * 0.068, 780.0 * 0.042]
    colors = [CRIMSON, AMBER, TEAL, GREEN]
    bars = axes[2].bar(labels, mbs, color=colors, edgecolor="white", width=0.58)
    for b, mb in zip(bars, mbs):
        axes[2].text(b.get_x() + b.get_width() / 2, mb + 18, f"{mb:.0f} MB", ha="center", fontsize=8.2, fontweight="bold", color=NAVY)
    axes[2].set_ylim(0, 910)
    axes[2].set_title("(c) HTTP Range-Request Transfer")
    axes[2].set_ylabel("Transferred Volume (MB)")
    axes[2].grid(axis="y", alpha=0.5)

    fig.suptitle("Chapter 2 — Example A: Robust Sidecar Normalization & COG Bandwidth Savings", fontsize=12.3, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch02_fig02_normalization_distributions.png"))

    # Figure 2.3: Multi-Sensor Harmonization & Overture/OSM Conflation (Example B)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    s2 = res_b["s2_nir"]
    l9_r = res_b["l9_nir_raw"]
    l9_h = res_b["l9_nir_harm"]
    axes[0].scatter(s2, l9_r, s=14, alpha=0.45, color=ORANGE, label=f"Raw L9 (RMSE={res_b['metrics']['rmse_before']:.4f})")
    axes[0].scatter(s2, l9_h, s=14, alpha=0.45, color=TEAL, label=f"Harmonized (RMSE={res_b['metrics']['rmse_after']:.4f})")
    axes[0].plot([0, 0.7], [0, 0.7], color=NAVY, ls="--", lw=1.4, label="1:1 Line")
    axes[0].set_title("(a) Landsat-9 → Sentinel-2 NIR")
    axes[0].set_xlabel("Sentinel-2 Reflectance")
    axes[0].set_ylabel("Landsat-9 Reflectance")
    axes[0].legend(fontsize=7.6)
    axes[0].grid(True, alpha=0.4)

    axes[1].hist(l9_r - s2, bins=30, alpha=0.65, color=ORANGE, label="Before Harmonization")
    axes[1].hist(l9_h - s2, bins=30, alpha=0.70, color=TEAL, label="After Harmonization")
    axes[1].axvline(0, color=NAVY, lw=1.2, ls="--")
    axes[1].set_title("(b) Residual Bandpass Error")
    axes[1].set_xlabel("Landsat-9 − Sentinel-2 Residual")
    axes[1].set_ylabel("Sample Count")
    axes[1].legend(fontsize=7.6)

    cdf = res_b["tables"]["conflation"]
    axes[2].barh(["Matched\n(Both)", "Overture\nOnly", "OSM\nOnly"], cdf["count"].values, color=[GREEN, CYAN, AMBER], edgecolor=NAVY, lw=0.6)
    for i, r in cdf.iterrows():
        axes[2].text(r["count"] + 18, i, f"{r['count']} ({r['pct']:.1f}%)", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    axes[2].set_xlim(0, cdf["count"].max() * 1.32)
    axes[2].set_title("(c) Overture vs. OSM Footprints")
    axes[2].set_xlabel("Building Footprint Count")
    axes[2].invert_yaxis()
    axes[2].grid(axis="x", alpha=0.5)

    fig.suptitle("Chapter 2 — Example B: Cross-Sensor Harmonization & Vector Conflation QA", fontsize=12.3, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch02_fig03_multisensor_harmonization_overture.png"))
    return paths
