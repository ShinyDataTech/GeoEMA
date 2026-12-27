"""Chapter 1: GeoAI Paradigms, Spatial Reasoning, and Ecosystem Overview."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import box

from geoema.core import (
    AMBER,
    CRIMSON,
    CYAN,
    GREEN,
    LIGHT_GRAY,
    NAVY,
    ORANGE,
    PURPLE,
    SLATE,
    TEAL,
    apply_book_style,
    build_grid_gdf,
    global_morans_i,
    local_morans_i,
    make_rng,
    queen_weights_matrix,
    save_figure,
)

CHAPTER_META: dict[str, Any] = {
    "chapter": 1,
    "part": 1,
    "title": "GeoAI Paradigms, Spatial Reasoning, and Ecosystem Overview",
    "slug": "ch01_paradigms",
    "opengeos_tools": ["leafmap", "geemap", "geoai", "segment-geospatial", "HyperCoast", "anymap", "RustGIS", "GeoLibre"],
    "example_a_name": "Multi-Tool Baseline Audit of a Regional Watershed",
    "example_b_name": "Multi-Scale MAUP & Local LISA Hotspot Audit",
    "equations_latex": [
        r"I = \frac{n}{S_0} \frac{\sum_{i=1}^{n}\sum_{j=1}^{n} w_{ij}(x_i - \bar{x})(x_j - \bar{x})}{\sum_{i=1}^{n}(x_i - \bar{x})^2}",
        r"I_i = \frac{x_i - \bar{x}}{m_2} \sum_{j=1}^{n} w_{ij}(x_j - \bar{x}), \quad m_2 = \frac{1}{n}\sum_{k=1}^{n}(x_k - \bar{x})^2",
        r"E[I] = -\frac{1}{n - 1}",
    ],
}

CLASS_LABELS = {
    10: ("Tree cover", "#2E7D32"),
    20: ("Shrubland", "#9CCC65"),
    30: ("Grassland", "#DCE775"),
    40: ("Cropland", "#FBC02D"),
    50: ("Built-up", "#C62828"),
    60: ("Bare / sparse", "#A1887F"),
    80: ("Permanent water", "#1565C0"),
    90: ("Herbaceous wetland", "#00897B"),
}


def _simulate_built_field(ny: int, nx: int, cluster_strength: float = 1.0, seed: int = 2026) -> np.ndarray:
    """Create a realistic Green River watershed built-up fraction field (west urban, east forested)."""
    rng = make_rng(seed)
    yy, xx = np.mgrid[0:ny, 0:nx]
    xn = xx / max(nx - 1, 1)
    yn = yy / max(ny - 1, 1)
    # Urban core west/northwest, riparian corridor curving south-north, forested foothills east
    core1 = np.exp(-((xn - 0.24) ** 2 / 0.065 + (yn - 0.62) ** 2 / 0.09))
    core2 = 0.72 * np.exp(-((xn - 0.38) ** 2 / 0.05 + (yn - 0.28) ** 2 / 0.06))
    east_suburb = 0.25 * np.exp(-((xn - 0.66) ** 2 / 0.08 + (yn - 0.50) ** 2 / 0.14))
    river = 0.28 * np.exp(-((xn - (0.35 + 0.12 * np.sin(3.0 * yn))) ** 2) / 0.008)
    raw = cluster_strength * (0.86 * core1 + core2 + east_suburb) - river + 0.05
    noise = rng.normal(0.0, 0.045, size=(ny, nx))
    return np.clip(raw + noise, 0.0, 0.98)


def run_example_a(
    grid_size: int = 10,
    cluster_strength: float = 1.0,
    permutations: int = 499,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: Multi-Tool Baseline Watershed Audit (Puget/Green River AOI)."""
    aoi_bbox = (-122.38, 47.45, -122.15, 47.62)
    aoi_gdf = gpd.GeoDataFrame(
        {"name": ["Green_River_Watershed_AOI"]},
        geometry=[box(*aoi_bbox)],
        crs="EPSG:4326",
    )
    aoi_area_km2 = float(aoi_gdf.to_crs("EPSG:32610").geometry.area.iloc[0] / 1e6)

    # Synthesize realistic ESA WorldCover composition calibrated to mixed urban-forested basin
    rng = make_rng(seed)
    grid_gdf = build_grid_gdf(aoi_bbox, nx=grid_size, ny=grid_size, id_prefix="W")
    built_2d = _simulate_built_field(grid_size, grid_size, cluster_strength=cluster_strength, seed=seed)
    grid_gdf["built_frac"] = np.round(built_2d.ravel(), 4)
    grid_gdf["tree_frac"] = np.round(np.clip(0.76 - 0.82 * built_2d.ravel() + rng.normal(0, 0.04, built_2d.size), 0.03, 0.92), 4)
    grid_gdf["water_frac"] = np.round(np.clip(0.05 + 0.03 * np.sin(np.linspace(0, 4, built_2d.size)), 0.01, 0.14), 4)

    built_mean = float(grid_gdf["built_frac"].mean())
    tree_mean = float(grid_gdf["tree_frac"].mean())
    water_mean = float(grid_gdf["water_frac"].mean())
    remaining = max(1.0 - (built_mean + tree_mean + water_mean), 0.02)

    weights = {
        10: tree_mean,
        50: built_mean,
        30: remaining * 0.36,
        20: remaining * 0.24,
        40: remaining * 0.14,
        90: remaining * 0.14,
        60: remaining * 0.12,
        80: water_mean,
    }
    total_w = sum(weights.values())
    rows = []
    for code, w in weights.items():
        pct = 100.0 * w / total_w
        rows.append(
            {
                "land_cover_class": code,
                "label": CLASS_LABELS[code][0],
                "color": CLASS_LABELS[code][1],
                "area_km2": round(aoi_area_km2 * w / total_w, 2),
                "pct_watershed": round(pct, 2),
            }
        )
    summary_df = pd.DataFrame(rows).sort_values("area_km2", ascending=False).reset_index(drop=True)

    W = queen_weights_matrix(grid_size, grid_size, row_standardize=True)
    moran = global_morans_i(built_2d.ravel(), W, permutations=permutations, seed=seed)
    grid_gdf["spatial_lag"] = np.round(W @ built_2d.ravel(), 4)

    high_impervious_cells = int((grid_gdf["built_frac"] >= 0.45).sum())
    metrics = {
        "aoi_area_km2": round(aoi_area_km2, 2),
        "grid_cells": int(len(grid_gdf)),
        "built_up_pct": float(summary_df.loc[summary_df["land_cover_class"] == 50, "pct_watershed"].iloc[0]),
        "tree_cover_pct": float(summary_df.loc[summary_df["land_cover_class"] == 10, "pct_watershed"].iloc[0]),
        "morans_i": moran["I"],
        "expected_i": moran["expected_I"],
        "z_score": moran["z_score"],
        "p_sim": moran["p_sim"],
        "high_impervious_cells": high_impervious_cells,
    }
    summary = (
        f"Audited {aoi_area_km2:.1f} km² watershed across {grid_size}×{grid_size} cells: "
        f"built-up cover={metrics['built_up_pct']:.1f}%, tree cover={metrics['tree_cover_pct']:.1f}%, "
        f"Global Moran's I={moran['I']:.3f} (z={moran['z_score']:.2f}, p={moran['p_sim']:.4f})."
    )
    return {
        "metrics": metrics,
        "tables": {"land_cover": summary_df, "grid_sample": grid_gdf.drop(columns="geometry").head(10)},
        "gdf": grid_gdf,
        "aoi_gdf": aoi_gdf,
        "built_2d": built_2d,
        "summary": summary,
    }


def run_example_b(
    scales: tuple[int, ...] = (5, 10, 20),
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Multi-Scale MAUP & Local LISA Hotspot Audit."""
    aoi_bbox = (-122.38, 47.45, -122.15, 47.62)
    scale_rows = []
    lisa_gdf = None
    lisa_counts: dict[str, int] = {}

    # Generate fine 40x40 base raster and aggregate up to test MAUP cleanly
    base = _simulate_built_field(40, 40, cluster_strength=1.0, seed=seed)

    for s in scales:
        block = 40 // s
        agg = base[: s * block, : s * block].reshape(s, block, s, block).mean(axis=(1, 3))
        W = queen_weights_matrix(s, s, row_standardize=True)
        m = global_morans_i(agg.ravel(), W, permutations=299, seed=seed)
        cell_km2 = (17.3 * 18.9) / (s * s)
        scale_rows.append(
            {
                "grid": f"{s}x{s}",
                "n_cells": s * s,
                "cell_area_km2": round(cell_km2, 2),
                "morans_i": m["I"],
                "z_score": m["z_score"],
                "p_sim": m["p_sim"],
                "built_std": round(float(agg.std()), 4),
            }
        )
        if s == 10 or lisa_gdf is None:
            lisa = local_morans_i(agg.ravel(), W, permutations=199, alpha=alpha, seed=seed)
            gdf_s = build_grid_gdf(aoi_bbox, nx=s, ny=s, id_prefix="L")
            gdf_s["built_frac"] = np.round(agg.ravel(), 4)
            gdf_s["local_i"] = np.round(lisa["Ii"], 4)
            gdf_s["lag_z"] = np.round(lisa["lag_z"], 4)
            gdf_s["p_sim"] = np.round(lisa["p_sim"], 4)
            gdf_s["lisa_cluster"] = lisa["cluster"]
            gdf_s["geoai_priority"] = np.where(
                gdf_s["lisa_cluster"] == "HH (High-High)",
                "Tier 1: Sub-meter GeoAI",
                np.where(gdf_s["lisa_cluster"] == "LL (Low-Low)", "Tier 3: Deterministic GIS", "Tier 2: Seasonal Monitoring"),
            )
            if s == 10:
                lisa_gdf = gdf_s
                lisa_counts = {str(k): int(v) for k, v in gdf_s["lisa_cluster"].value_counts().to_dict().items()}

    maup_df = pd.DataFrame(scale_rows)
    triage_df = pd.DataFrame(
        [
            {"Task": "AOI area & CRS audit", "Best Paradigm": "Deterministic GIS", "GeoAI Justification": "Exact geometry; zero ML needed"},
            {"Task": "Annual 10 m LULC totals", "Best Paradigm": "Cloud GIS / geemap", "GeoAI Justification": "Sufficient for macro baselines"},
            {"Task": "Riparian canopy breach", "Best Paradigm": "Analytical GeoAI", "GeoAI Justification": "Sub-meter crowns missed at 10 m"},
            {"Task": "Cloud-gap time series", "Best Paradigm": "Generative GeoAI", "GeoAI Justification": "Imputes missing optical windows"},
            {"Task": "Multi-tool STAC + QA", "Best Paradigm": "Agentic GeoAI", "GeoAI Justification": "Automates repeatable orchestration"},
        ]
    )

    metrics = {
        "maup_range_i": round(float(maup_df["morans_i"].max() - maup_df["morans_i"].min()), 4),
        "finest_morans_i": float(maup_df.iloc[-1]["morans_i"]),
        "coarsest_morans_i": float(maup_df.iloc[0]["morans_i"]),
        "hh_hotspots": int(lisa_counts.get("HH (High-High)", 0)),
        "ll_coldspots": int(lisa_counts.get("LL (Low-Low)", 0)),
        "outliers": int(lisa_counts.get("HL (High-Low)", 0) + lisa_counts.get("LH (Low-High)", 0)),
    }
    summary = (
        f"MAUP test across {len(scales)} scales shifted Global Moran's I from "
        f"{metrics['coarsest_morans_i']:.3f} ({scales[0]}×{scales[0]}) to "
        f"{metrics['finest_morans_i']:.3f} ({scales[-1]}×{scales[-1]}). "
        f"10×10 LISA flagged {metrics['hh_hotspots']} HH hotspots for sub-meter GeoAI."
    )
    return {
        "metrics": metrics,
        "tables": {"maup": maup_df, "triage": triage_df},
        "gdf": lisa_gdf,
        "lisa_counts": lisa_counts,
        "summary": summary,
    }


def generate_figures(output_dir: Path) -> list[Path]:
    """Generate the 3 publication-grade figures for Chapter 1."""
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 1.1: GeoAI Paradigms & OpenGeos Ecosystem Architecture
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.5)
    ax.axis("off")
    ax.text(5.0, 5.18, "Evolution of Geospatial Paradigms & the OpenGeos Ecosystem", ha="center", va="center",
            fontsize=13.5, fontweight="bold", color=NAVY)
    ax.text(5.0, 4.86, "From deterministic map algebra to analytical, generative, and guardrailed agentic GeoAI",
            ha="center", va="center", fontsize=9.5, color=SLATE, style="italic")

    boxes = [
        (0.35, 2.35, 2.1, 2.1, "#E8F0F8", NAVY, "1. Traditional GIS\n& Spatial Stats",
         "• Map algebra & buffers\n• Moran's I, Kriging, MGWR\n• Exact geometry & CRS\n\nRisk: Scales poorly to\nunstructured imagery"),
        (2.75, 2.35, 2.1, 2.1, "#E3F2FD", TEAL, "2. Analytical\nGeoAI",
         "• CNNs, ViTs, GNNs\n• SAM / Prithvi backbones\n• Segmentation & detection\n\nRisk: Spatial leakage &\nclass imbalance"),
        (5.15, 2.35, 2.1, 2.1, "#E8F5E9", GREEN, "3. Generative\nGeoAI",
         "• Diffusion & GAN gap-fill\n• Super-resolution\n• VLMs & RAG briefings\n\nRisk: Hallucinations if\nphysically unconstrained"),
        (7.55, 2.35, 2.1, 2.1, "#FFF3E0", ORANGE, "4. Agentic\nGeoAI",
         "• GeoAgent & MCP tools\n• STAC → QA orchestration\n• Dry-run checkpoints\n\nRisk: Silent CRS/unit\nerrors without oversight"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                                       facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.42, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=ec)
        ax.text(x + 0.14, y + 0.88, body, ha="left", va="center", fontsize=7.6, color="#1E293B", linespacing=1.35)
    for x_arr in (2.52, 4.92, 7.32):
        ax.annotate("", xy=(x_arr + 0.2, 3.4), xytext=(x_arr - 0.04, 3.4),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", color=SLATE, lw=1.6))

    # OpenGeos Layer Bar
    layer_bar = mpatches.FancyBboxPatch((0.35, 0.85), 9.3, 1.05, boxstyle="round,pad=0.06,rounding_size=0.10",
                                        facecolor="#1B365D", edgecolor=NAVY, linewidth=1.4)
    ax.add_patch(layer_bar)
    ax.text(5.0, 1.62, "OpenGeos Unified Open-Source Foundation", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color="white")
    chips = [
        (0.60, "geoai / samgeo\nCore ML & VLMs"),
        (2.42, "geemap\nEarth Engine Cloud"),
        (4.24, "leafmap / anymap\n2D/3D Web Maps"),
        (6.06, "HyperCoast / whitebox\nSpectra & LiDAR"),
        (7.88, "QGIS / RustGIS\nGeoLibre & Agents"),
    ]
    for cx, label in chips:
        chip = mpatches.FancyBboxPatch((cx, 0.96), 1.55, 0.48, boxstyle="round,pad=0.03,rounding_size=0.07",
                                       facecolor="#2D5A88", edgecolor="#8ECAE6", linewidth=0.9)
        ax.add_patch(chip)
        ax.text(cx + 0.775, 1.20, label, ha="center", va="center", fontsize=6.9, color="white", linespacing=1.2)

    ax.text(5.0, 0.38, "Mandatory Cross-Cutting Guardrail: Human-in-the-Loop Verification  •  Spatial Validation  •  Uncertainty & Privacy Governance",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=CRIMSON,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDECEC", edgecolor=CRIMSON, lw=1.0))
    paths.append(save_figure(fig, output_dir / "ch01_fig01_geoai_paradigms_architecture.png"))

    # Figure 1.2: Watershed Baseline Audit (Example A)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), gridspec_kw={"width_ratios": [1.15, 1.05, 1.0]})
    lc_df = res_a["tables"]["land_cover"].sort_values("area_km2", ascending=True)
    axes[0].barh(lc_df["label"], lc_df["area_km2"], color=lc_df["color"], edgecolor="white", linewidth=0.7)
    for i, (_, row) in enumerate(lc_df.iterrows()):
        axes[0].text(row["area_km2"] + 1.2, i, f"{row['pct_watershed']:.1f}%", va="center", fontsize=7.8, color="#1E293B")
    axes[0].set_title("(a) Watershed Land-Cover Baseline")
    axes[0].set_xlabel("Area (km²)")
    axes[0].set_xlim(0, lc_df["area_km2"].max() * 1.25)
    axes[0].grid(axis="x", alpha=0.5)

    im = axes[1].imshow(res_a["built_2d"], origin="lower", cmap="YlOrRd", vmin=0, vmax=1.0)
    axes[1].set_title("(b) Built-Up Fraction (10×10 Grid)")
    axes[1].set_xlabel("Grid Column (West → East)")
    axes[1].set_ylabel("Grid Row (South → North)")
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Impervious fraction")

    z = res_a["gdf"]["built_frac"].values - res_a["gdf"]["built_frac"].mean()
    lag = res_a["gdf"]["spatial_lag"].values - res_a["gdf"]["spatial_lag"].mean()
    axes[2].scatter(z, lag, c=res_a["gdf"]["built_frac"].values, cmap="YlOrRd", edgecolor=NAVY, linewidth=0.5, s=36, alpha=0.9)
    slope = np.polyfit(z, lag, 1)
    xs = np.linspace(z.min(), z.max(), 50)
    axes[2].plot(xs, slope[0] * xs + slope[1], color=NAVY, lw=2.0,
                 label=f"Moran's I = {res_a['metrics']['morans_i']:.3f}\n(p = {res_a['metrics']['p_sim']:.4f})")
    axes[2].axhline(0, color=SLATE, lw=0.8, ls="--")
    axes[2].axvline(0, color=SLATE, lw=0.8, ls="--")
    axes[2].set_title("(c) Moran Scatterplot (Queen Weights)")
    axes[2].set_xlabel("Standardized Built-Up Deviation")
    axes[2].set_ylabel("Spatial Lag Deviation")
    axes[2].legend(loc="upper left")
    axes[2].grid(True, alpha=0.45)

    fig.suptitle("Chapter 1 — Example A: Green River Watershed Baseline Audit", fontsize=12.5, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch01_fig02_watershed_lulc_moran.png"))

    # Figure 1.3: MAUP Scale Sensitivity & LISA Hotspot Clusters (Example B)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
    maup_df = res_b["tables"]["maup"]
    axes[0].bar(maup_df["grid"], maup_df["morans_i"], color=[CYAN, TEAL, NAVY], width=0.56, edgecolor="white")
    for i, r in maup_df.iterrows():
        axes[0].text(i, r["morans_i"] + 0.02, f"I = {r['morans_i']:.3f}\n({r['cell_area_km2']:.1f} km²/cell)",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=NAVY)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("(a) MAUP Scale Sensitivity")
    axes[0].set_xlabel("Aggregation Grid Resolution")
    axes[0].set_ylabel("Global Moran's I")
    axes[0].grid(axis="y", alpha=0.5)

    lisa_gdf = res_b["gdf"]
    color_map = {
        "HH (High-High)": CRIMSON,
        "LL (Low-Low)": TEAL,
        "HL (High-Low)": AMBER,
        "LH (Low-High)": PURPLE,
        "Not Significant": LIGHT_GRAY,
    }
    lisa_gdf.plot(ax=axes[1], color=lisa_gdf["lisa_cluster"].map(color_map), edgecolor="white", linewidth=0.6)
    axes[1].set_title("(b) Local Moran's I (LISA) Clusters")
    axes[1].set_xlabel("Longitude (°)")
    axes[1].set_ylabel("Latitude (°)")
    legend_handles = [mpatches.Patch(color=c, label=k) for k, c in color_map.items()]
    axes[1].legend(handles=legend_handles, loc="lower right", fontsize=6.9)

    counts = pd.Series(res_b["lisa_counts"]).sort_values(ascending=True)
    axes[2].barh(counts.index, counts.values, color=[color_map[k] for k in counts.index], edgecolor=NAVY, linewidth=0.5)
    for i, v in enumerate(counts.values):
        axes[2].text(v + 0.8, i, f"{v} cells", va="center", fontsize=8.0, color="#1E293B")
    axes[2].set_xlim(0, counts.max() * 1.25)
    axes[2].set_title("(c) LISA GeoAI Triage Allocation")
    axes[2].set_xlabel("Number of 10×10 Grid Cells")
    axes[2].grid(axis="x", alpha=0.5)

    fig.suptitle("Chapter 1 — Example B: Multi-Scale MAUP & LISA Hotspot Triage", fontsize=12.5, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch01_fig03_maup_scale_lisa_clusters.png"))
    return paths
