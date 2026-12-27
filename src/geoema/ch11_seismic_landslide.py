"""Chapter 11: Seismic, Landslide & Multi-Hazard Damage Assessment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import LineString, box
import geopandas as gpd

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
    "chapter": 11,
    "part": 3,
    "title": "Seismic, Landslide & Multi-Hazard Damage Assessment",
    "slug": "ch11_seismic_landslide",
    "opengeos_tools": ["geoai", "segment-geospatial", "QGIS GeoAI Plugin", "NASA OPERA DISP", "leafmap"],
    "example_a_name": "Post-Event Building Damage & Access Screening",
    "example_b_name": "Co-Seismic Landslide Susceptibility & InSAR Deformation Fusion",
    "equations_latex": [
        r"P(\text{collapse} \mid \mathbf{x}) = \operatorname{softmax}(\mathbf{z})_c, \qquad R_{\text{debris}} = 1.25\, H_{\text{bldg}}",
        r"\operatorname{logit}\!\left(P_{\text{LS}}\right) = \beta_0 + \beta_1 \text{PGA} + \beta_2 \theta + \beta_3 \text{TWI} + \beta_4 C_{\text{plan}}",
        r"d_{\text{LOS}} = -\frac{\lambda}{4\pi}\Delta\phi_{\text{unwrapped}}",
    ],
}


def run_example_a(
    n_buildings: int = 120,
    debris_buffer_m: float = 18.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: Post-event building damage grading (EMS98 tiers) & corridor blockage."""
    rng = make_rng(seed)
    bbox = (-156.69, 20.86, -156.66, 20.89)
    xs = rng.uniform(bbox[0] + 0.002, bbox[2] - 0.002, n_buildings)
    ys = rng.uniform(bbox[1] + 0.002, bbox[3] - 0.002, n_buildings)
    sz = rng.uniform(0.00018, 0.00038, n_buildings)
    polys = [box(x - s, y - s * 0.8, x + s, y + s * 0.8) for x, y, s in zip(xs, ys, sz)]
    # Damage probability peaks near central fault/impact zone
    dist = np.sqrt(((xs - (-156.675)) / 0.011) ** 2 + ((ys - 20.875) / 0.010) ** 2)
    dmg_prob = np.clip(0.88 * np.exp(-0.9 * dist ** 2) + rng.normal(0, 0.14, n_buildings), 0.02, 0.99)
    conf = np.clip(0.62 + 0.35 * np.abs(dmg_prob - 0.5) * 2 + rng.normal(0, 0.05, n_buildings), 0.45, 0.99)
    tier = np.where(
        dmg_prob >= 0.72,
        "Destroyed / Collapsed (D4-D5)",
        np.where(dmg_prob >= 0.42, "Major Damage (D2-D3)", "Minor / Intact (D0-D1)"),
    )
    bldgs = gpd.GeoDataFrame(
        {"bldg_id": [f"B-{i+1:03d}" for i in range(n_buildings)], "damage_prob": np.round(dmg_prob, 3), "confidence": np.round(conf, 3), "ems98_tier": tier},
        geometry=polys,
        crs="EPSG:4326",
    )
    roads = gpd.GeoDataFrame(
        {
            "road_id": ["R-Main", "R-Harbor", "R-Ridge", "R-Cross1", "R-Cross2"],
            "geometry": [
                LineString([(-156.688, 20.875), (-156.662, 20.875)]),
                LineString([(-156.685, 20.867), (-156.664, 20.869)]),
                LineString([(-156.686, 20.883), (-156.663, 20.882)]),
                LineString([(-156.678, 20.862), (-156.678, 20.888)]),
                LineString([(-156.670, 20.862), (-156.670, 20.888)]),
            ],
        },
        crs="EPSG:4326",
    )
    # Buffer collapsed buildings in metric CRS (UTM 4N)
    sev_proj = bldgs[bldgs["ems98_tier"] == "Destroyed / Collapsed (D4-D5)"].to_crs("EPSG:32604").buffer(debris_buffer_m)
    debris_union = sev_proj.union_all() if hasattr(sev_proj, "union_all") else sev_proj.unary_union
    roads_proj = roads.to_crs("EPSG:32604")
    roads["blocked"] = roads_proj.intersects(debris_union) if not sev_proj.empty else False

    tier_df = bldgs["ems98_tier"].value_counts().rename_axis("tier").reset_index(name="count")
    metrics = {
        "total_buildings": n_buildings,
        "destroyed_d4_d5": int((tier == "Destroyed / Collapsed (D4-D5)").sum()),
        "major_d2_d3": int((tier == "Major Damage (D2-D3)").sum()),
        "minor_d0_d1": int((tier == "Minor / Intact (D0-D1)").sum()),
        "blocked_corridors": int(roads["blocked"].sum()),
        "total_corridors": int(len(roads)),
        "mean_confidence": round(float(conf.mean()), 3),
        "debris_buffer_m": float(debris_buffer_m),
    }
    summary = (
        f"Triaged {n_buildings} structures: {metrics['destroyed_d4_d5']} Destroyed (D4–D5), "
        f"{metrics['major_d2_d3']} Major (D2–D3), {metrics['minor_d0_d1']} Minor/Intact. "
        f"Debris buffering ({debris_buffer_m:.0f} m) flagged {metrics['blocked_corridors']}/{len(roads)} emergency corridors blocked."
    )
    return {"metrics": metrics, "tables": {"tiers": tier_df, "roads": roads.drop(columns="geometry")}, "bldgs": bldgs, "roads": roads, "summary": summary}


def run_example_b(
    pga_g: float = 0.45,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Co-seismic landslide susceptibility & InSAR LOS deformation fusion."""
    rng = make_rng(seed + 31)
    n = 90
    yy, xx = np.mgrid[0:n, 0:n]
    slope = np.clip(6.0 + 34.0 * np.exp(-((xx - 45) ** 2) / 550.0) + rng.normal(0, 2.5, (n, n)), 1.0, 52.0)
    twi = np.clip(4.0 + 6.0 * np.sin(yy / 11.0) ** 2 + rng.normal(0, 0.7, (n, n)), 2.0, 14.0)
    curvature = rng.normal(0.0, 0.6, (n, n))
    # Logistic susceptibility model
    logit = -3.6 + 3.8 * pga_g + 0.085 * slope + 0.22 * (twi - 7.0) - 0.65 * curvature
    susc = 1.0 / (1.0 + np.exp(-logit))
    # Simulated Sentinel-1 / OPERA DISP InSAR LOS displacement (mm/yr, negative = downslope/subsidence)
    insar_mm = -28.0 * np.exp(-(((xx - 44) ** 2) / 160.0 + ((yy - 52) ** 2) / 180.0)) + rng.normal(0, 2.2, (n, n))
    critical_zone = (susc >= 0.65) & (insar_mm <= -10.0)
    high_pct = float(100.0 * (susc >= 0.65).mean())
    crit_pct = float(100.0 * critical_zone.mean())

    metrics = {
        "pga_g": float(pga_g),
        "high_susceptibility_pct": round(high_pct, 1),
        "fused_critical_zone_pct": round(crit_pct, 1),
        "min_insar_los_mm": round(float(insar_mm.min()), 1),
        "mean_slope_critical_deg": round(float(slope[critical_zone].mean()), 1) if critical_zone.any() else 0.0,
    }
    summary = (
        f"At seismic PGA={pga_g:.2f} g, {high_pct:.1f}% of terrain shows high landslide susceptibility (P ≥ 0.65). "
        f"Fusing OPERA-style InSAR LOS displacement (≤ −10 mm/yr) isolates {crit_pct:.1f}% as actively deforming critical zones."
    )
    return {
        "metrics": metrics,
        "tables": {
            "summary": pd.DataFrame(
                [
                    {"zone": "Low Susceptibility (<0.35)", "area_pct": round(float(100 * (susc < 0.35).mean()), 1)},
                    {"zone": "Moderate (0.35–0.65)", "area_pct": round(float(100 * ((susc >= 0.35) & (susc < 0.65)).mean()), 1)},
                    {"zone": "High Susceptibility (≥0.65)", "area_pct": round(high_pct, 1)},
                    {"zone": "Active Critical (High + InSAR)", "area_pct": round(crit_pct, 1)},
                ]
            )
        },
        "susc": susc,
        "insar_mm": insar_mm,
        "critical_zone": critical_zone,
        "summary": summary,
    }


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 11.1: EMS98 Post-Event Triage Workflow
    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.text(5.0, 3.88, "Post-Event Building Damage & Corridor Access Triage Workflow", ha="center", fontsize=12.8, fontweight="bold", color=NAVY)
    steps = [
        (0.3, 1.2, 2.15, 2.15, "#E8F0F8", NAVY, "1. Pre-Event\nFootprints", "Overture / OSM\nAnchor exact polygons\nPrevents undercount"),
        (2.72, 1.2, 2.15, 2.15, "#E3F2FD", TEAL, "2. VHR / UAV\nCOGs + GeoAI", "Maxar Open Data\nSiamese / ChangeOS\nConfidence scores"),
        (5.14, 1.2, 2.15, 2.15, "#FFF3E0", ORANGE, "3. Debris Buffer\n& Roads", "EMS98 D4–D5 tier\nMetric buffer (18 m)\nIntersect road network"),
        (7.56, 1.2, 2.15, 2.15, "#FDECEC", CRIMSON, "4. Emergency\nOps Briefing", "Ranked rescue zones\nBlocked detour flags\nField-verify shadows"),
    ]
    for x, y, w, h, fc, ec, title, body in steps:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1", facecolor=fc, edgecolor=ec, lw=1.7))
        ax.text(x + w / 2, y + h - 0.48, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.80, body, ha="center", va="center", fontsize=7.8, color="#1E293B", linespacing=1.45)
    for xa in (2.5, 4.92, 7.34):
        ax.annotate("", xy=(xa + 0.2, 2.28), xytext=(xa - 0.02, 2.28), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", color=SLATE, lw=1.6))
    ax.text(5.0, 0.52, "Caveat: Nadir optical imagery misses soft-story collapse and lateral facade cracks — always pair with street/UAV checks.", ha="center", fontsize=8.3, fontweight="bold", color=NAVY)
    paths.append(save_figure(fig, output_dir / "ch11_fig01_ems98_triage_workflow.png"))

    # Figure 11.2: Building Damage & Blocked Corridors (Example A)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    b = res_a["bldgs"]
    r = res_a["roads"]
    tc = {"Minor / Intact (D0-D1)": GREEN, "Major Damage (D2-D3)": AMBER, "Destroyed / Collapsed (D4-D5)": CRIMSON}
    b.plot(ax=axes[0], color=b["ems98_tier"].map(tc), edgecolor="white", lw=0.4)
    r[~r["blocked"]].plot(ax=axes[0], color=TEAL, lw=2.4, ls="--", label="Open Corridor")
    if r["blocked"].any():
        r[r["blocked"]].plot(ax=axes[0], color="#7F0000", lw=3.0, label="Blocked Corridor")
    axes[0].set_title("(a) EMS98 Damage Tiers & Corridor Access")
    axes[0].set_xlabel("Longitude (°)")
    axes[0].set_ylabel("Latitude (°)")
    handles = [mpatches.Patch(color=c, label=k) for k, c in tc.items()]
    axes[0].legend(handles=handles, loc="lower left", fontsize=7.0)

    tdf = res_a["tables"]["tiers"]
    axes[1].barh(tdf["tier"], tdf["count"], color=[tc[k] for k in tdf["tier"]], edgecolor=NAVY, lw=0.5)
    for i, row in tdf.iterrows():
        axes[1].text(row["count"] + 1.2, i, f"{row['count']} bldgs", va="center", fontsize=8.6, fontweight="bold", color=NAVY)
    axes[1].set_xlim(0, tdf["count"].max() * 1.28)
    axes[1].set_title(f"(b) Triage Summary ({res_a['metrics']['blocked_corridors']}/{len(r)} Roads Blocked)")
    axes[1].set_xlabel("Building Count")
    axes[1].grid(axis="x", alpha=0.45)
    fig.suptitle("Chapter 11 — Example A: Post-Event Damage Grading & Access Screening", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch11_fig02_building_damage_corridor_blockage.png"))

    # Figure 11.3: Landslide Susceptibility & InSAR Fusion (Example B)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    im0 = axes[0].imshow(res_b["susc"], origin="lower", cmap="YlOrRd", vmin=0, vmax=1)
    axes[0].set_title(f"(a) Landslide Susceptibility (PGA={res_b['metrics']['pga_g']:.2f} g)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(res_b["insar_mm"], origin="lower", cmap="RdBu", vmin=-30, vmax=10)
    axes[1].set_title("(b) InSAR LOS Displacement (mm/yr)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    from matplotlib.colors import ListedColormap

    axes[2].imshow(res_b["susc"], origin="lower", cmap="Greys", alpha=0.65)
    axes[2].imshow(np.where(res_b["critical_zone"], 1, np.nan), origin="lower", cmap=ListedColormap([CRIMSON]), alpha=0.92)
    axes[2].set_title(f"(c) Active Critical Zones ({res_b['metrics']['fused_critical_zone_pct']:.1f}%)")
    for ax in axes:
        ax.set_xlabel("Pixel Column")
        ax.set_ylabel("Pixel Row")
    fig.suptitle("Chapter 11 — Example B: Multi-Hazard Landslide & InSAR Deformation Fusion", fontsize=12.2, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch11_fig03_landslide_susceptibility_insar.png"))
    return paths
