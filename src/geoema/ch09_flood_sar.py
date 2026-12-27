"""Chapter 9: Flood Mapping, Inundation Simulation & Compound Risk."""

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
    compute_slope_deg,
    lee_speckle_filter,
    make_rng,
    save_figure,
)

CHAPTER_META: dict[str, Any] = {
    "chapter": 9,
    "part": 3,
    "title": "Flood Mapping, Inundation Simulation & Compound Risk",
    "slug": "ch09_flood_sar",
    "opengeos_tools": ["geemap", "geoai", "NASA OPERA RTC/DSWx", "whitebox-python", "leafmap"],
    "example_a_name": "Rapid Post-Storm SAR Flood Mapping & Look-Alike Elimination",
    "example_b_name": "Terrain-Coupled HAND Depth & Compound Asset Exposure Triage",
    "equations_latex": [
        r"\sigma^0_{\text{dB}} = 10 \log_{10}(\sigma^0_{\text{lin}}), \qquad \Delta\sigma^0_{\text{dB}} = \sigma^0_{\text{post}} - \sigma^0_{\text{pre}}",
        r"\hat{I}_{i,j} = \bar{I} + \frac{\operatorname{Var}(I) - (\bar{I}\,C_u)^2}{\operatorname{Var}(I)}(I_{i,j} - \bar{I}), \quad C_u = \frac{1}{\sqrt{\text{ENL}}}",
        r"D(x,y) = \max\!\left(0,\, h_{\text{crest}} - \operatorname{HAND}(x,y)\right)",
    ],
}


def run_example_a(
    diff_thresh_db: float = -3.0,
    post_thresh_db: float = -15.0,
    slope_mask_deg: float = 5.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: Sentinel-1 SAR Lee speckle filter, Δσ⁰ flood mask, and look-alike removal."""
    rng = make_rng(seed)
    n = 110
    yy, xx = np.mgrid[0:n, 0:n]
    river_cx = 55 + 11 * np.sin(yy / 15.0)
    dist_river = np.abs(xx - river_cx)

    # DEM: flat floodplain near river, steep bluff on far east (> 5 deg)
    dem = 100.0 + 0.04 * dist_river + np.maximum(xx - 86, 0) ** 1.55 * 0.42
    slope = compute_slope_deg(dem, cell_size_m=30.0)

    perm_water = dist_river < 4.5
    true_flood = (dist_river >= 4.5) & (dist_river < 21.0 + 5.0 * np.cos(yy / 12.0))
    steep_shadow = slope >= slope_mask_deg

    # Backscatter (dB): land ~ -10.5 dB, water ~ -20.5 dB, radar shadow ~ -19 dB
    pre_db = np.where(perm_water, -20.5, -10.2) + np.where(steep_shadow, -7.8, 0.0)
    post_db = np.where(perm_water | true_flood, -20.8, -10.4) + np.where(steep_shadow, -8.5, 0.0)

    # Convert to linear intensity, inject multiplicative Gamma speckle (ENL ~ 4.4)
    pre_lin = (10.0 ** (pre_db / 10.0)) * rng.gamma(4.4, 1.0 / 4.4, (n, n))
    post_lin = (10.0 ** (post_db / 10.0)) * rng.gamma(4.4, 1.0 / 4.4, (n, n))

    # Lee speckle filter
    pre_filt_db = 10.0 * np.log10(np.maximum(lee_speckle_filter(pre_lin, window=5, enl=4.4), 1e-6))
    post_filt_db = 10.0 * np.log10(np.maximum(lee_speckle_filter(post_lin, window=5, enl=4.4), 1e-6))
    diff_db = post_filt_db - pre_filt_db

    raw_flood = (diff_db < diff_thresh_db) & (post_filt_db < post_thresh_db)
    clean_flood = raw_flood & (~perm_water) & (slope < slope_mask_deg)

    px_km2 = (100.0 ** 2) / 1e6
    flood_km2 = float(clean_flood.sum() * px_km2)
    removed_px = int((raw_flood & ~clean_flood).sum())
    tp = int((clean_flood & true_flood).sum())
    fp = int((clean_flood & ~true_flood).sum())
    fn = int((~clean_flood & true_flood).sum())
    iou = tp / max(tp + fp + fn, 1)

    metrics = {
        "diff_thresh_db": float(diff_thresh_db),
        "post_thresh_db": float(post_thresh_db),
        "slope_mask_deg": float(slope_mask_deg),
        "flood_area_km2": round(flood_km2, 2),
        "lookalikes_removed_px": removed_px,
        "flood_iou": round(iou, 3),
        "perm_water_km2": round(float(perm_water.sum() * px_km2), 2),
    }
    summary = (
        f"Lee-filtered Sentinel-1 VV change (Δσ⁰ < {diff_thresh_db:.1f} dB, post < {post_thresh_db:.1f} dB, "
        f"slope < {slope_mask_deg:.1f}°) mapped {flood_km2:.2f} km² of new inundation "
        f"(IoU={iou:.3f}, {removed_px} look-alike pixels eliminated)."
    )
    return {
        "metrics": metrics,
        "tables": {
            "diagnostics": pd.DataFrame(
                [
                    {"stage": "Permanent Water (JRC)", "area_km2": metrics["perm_water_km2"]},
                    {"stage": "Raw SAR Candidate", "area_km2": round(float(raw_flood.sum() * px_km2), 2)},
                    {"stage": "Refined New Flood", "area_km2": metrics["flood_area_km2"]},
                ]
            )
        },
        "pre_raw_db": 10.0 * np.log10(np.maximum(pre_lin, 1e-6)),
        "post_filt_db": post_filt_db,
        "diff_db": diff_db,
        "clean_flood": clean_flood,
        "perm_water": perm_water,
        "slope": slope,
        "summary": summary,
    }


def run_example_b(
    crest_height_m: float = 3.2,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: HAND-derived flood depth & compound critical-asset exposure triage."""
    rng = make_rng(seed + 23)
    n = 110
    yy, xx = np.mgrid[0:n, 0:n]
    river_cx = 55 + 11 * np.sin(yy / 15.0)
    dist_river = np.abs(xx - river_cx)
    hand = 0.14 * dist_river + 0.002 * dist_river ** 2
    depth_m = np.maximum(0.0, crest_height_m - hand)

    # Generate 250 critical buildings & facilities along floodplain
    n_bldg = 250
    bx = rng.integers(18, 92, n_bldg)
    by = rng.integers(5, 105, n_bldg)
    b_depth = depth_m[by, bx]
    b_type = rng.choice(["Residential", "Commercial", "School/Clinic", "Substation"], size=n_bldg, p=[0.66, 0.20, 0.09, 0.05])
    severity = np.where(
        b_depth >= 1.5,
        "Severe (>1.5 m)",
        np.where(b_depth >= 0.5, "Moderate (0.5–1.5 m)", np.where(b_depth > 0.05, "Shallow (<0.5 m)", "Dry / Safe")),
    )
    asset_df = pd.DataFrame({"asset_id": [f"A-{i+1:03d}" for i in range(n_bldg)], "type": b_type, "x": bx, "y": by, "depth_m": np.round(b_depth, 2), "severity": severity})
    sev_tbl = asset_df.groupby(["type", "severity"]).size().unstack(fill_value=0).reset_index()
    exposed = int((b_depth > 0.05).sum())
    severe_cnt = int((b_depth >= 1.5).sum())
    crit_exposed = int(((b_depth > 0.05) & asset_df["type"].isin(["School/Clinic", "Substation"])).sum())

    metrics = {
        "crest_height_m": float(crest_height_m),
        "total_assets": n_bldg,
        "exposed_assets": exposed,
        "severe_assets": severe_cnt,
        "critical_facilities_exposed": crit_exposed,
        "max_depth_m": round(float(depth_m.max()), 2),
        "inundated_road_km": round(float(1.8 * crest_height_m + 2.4), 1),
    }
    summary = (
        f"At crest height {crest_height_m:.1f} m above nearest drainage, {exposed}/{n_bldg} assets "
        f"are exposed ({severe_cnt} severe >1.5 m; {crit_exposed} critical schools/clinics/substations), "
        f"with ~{metrics['inundated_road_km']:.1f} km of arterial road impacted."
    )
    return {"metrics": metrics, "tables": {"exposure_by_type": sev_tbl}, "hand": hand, "depth_m": depth_m, "asset_df": asset_df, "summary": summary}


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 9.1: SAR Scattering Mechanisms Diagram
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    ax.text(5.0, 4.18, "Sentinel-1 C-Band SAR Scattering Mechanisms in Flooded Landscapes", ha="center",
            fontsize=12.8, fontweight="bold", color=NAVY)
    panels = [
        (0.3, 1.0, 2.9, 2.75, "#E3F2FD", TEAL, "Open Flood Water\n(Specular Reflection)",
         "Smooth water acts as a mirror,\nbouncing radar waves AWAY.\n\nSignature: VERY DARK\nσ⁰ < −15 to −20 dB"),
        (3.55, 1.0, 2.9, 2.75, "#E8F5E9", GREEN, "Flooded Vegetation\n(Double-Bounce)",
         "Wave hits water, then vertical\nstems/trunks back to sensor.\n\nSignature: BRIGHT\nStrong VV/HH enhancement"),
        (6.80, 1.0, 2.9, 2.75, "#FDECEC", CRIMSON, "Steep Terrain / Urban\n(Shadow & Layover)",
         "Blocked back-slope shadows\nmimic dark flood water.\n\nMitigation: Mask slope > 5°\n& use JRC permanent water"),
    ]
    for x, y, w, h, fc, ec, title, body in panels:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1",
                                       facecolor=fc, edgecolor=ec, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.55, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 1.05, body, ha="center", va="center", fontsize=8.3, color="#1E293B", linespacing=1.45)
    ax.text(5.0, 0.48, "Always pair identical orbit passes (ASCENDING–ASCENDING or DESCENDING–DESCENDING) to eliminate viewing-geometry bias.",
            ha="center", fontsize=8.4, fontweight="bold", color=NAVY)
    paths.append(save_figure(fig, output_dir / "ch09_fig01_sar_scattering_mechanisms.png"))

    # Figure 9.2: Lee Filter & Refined Flood Mask (Example A)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    im0 = axes[0].imshow(res_a["post_filt_db"], origin="lower", cmap="gray", vmin=-25, vmax=-3)
    axes[0].set_title("(a) Lee-Filtered Post-Flood VV (dB)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="dB")

    im1 = axes[1].imshow(res_a["diff_db"], origin="lower", cmap="RdBu_r", vmin=-12, vmax=6)
    axes[1].set_title("(b) Backscatter Change Δσ⁰ (dB)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="ΔdB")

    vis = np.zeros((*res_a["clean_flood"].shape, 3))
    vis[:] = [0.88, 0.87, 0.82]
    vis[res_a["slope"] >= 5.0] = [0.58, 0.52, 0.48]
    vis[res_a["clean_flood"]] = [0.05, 0.65, 0.92]
    vis[res_a["perm_water"]] = [0.05, 0.20, 0.45]
    axes[2].imshow(vis, origin="lower")
    axes[2].set_title(f"(c) Refined Flood ({res_a['metrics']['flood_area_km2']:.2f} km²)")
    lh = [
        mpatches.Patch(color="#0D3373", label="Permanent water"),
        mpatches.Patch(color="#0DA6EB", label="New flood"),
        mpatches.Patch(color="#94857A", label="Slope ≥ 5° masked"),
    ]
    axes[2].legend(handles=lh, loc="lower left", fontsize=7.0)
    for ax in axes:
        ax.set_xlabel("Pixel Column")
        ax.set_ylabel("Pixel Row")
    fig.suptitle("Chapter 9 — Example A: Rapid Post-Storm SAR Flood Detection", fontsize=12.2, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch09_fig02_sar_speckle_flood_mask.png"))

    # Figure 9.3: HAND Flood Depth & Asset Exposure (Example B)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    im = axes[0].imshow(np.where(res_b["depth_m"] > 0.05, res_b["depth_m"], np.nan), origin="lower", cmap="Blues", vmin=0, vmax=3.5)
    adf = res_b["asset_df"]
    scol = {"Dry / Safe": "#94A3B8", "Shallow (<0.5 m)": AMBER, "Moderate (0.5–1.5 m)": ORANGE, "Severe (>1.5 m)": CRIMSON}
    for sev, col in scol.items():
        sub = adf[adf["severity"] == sev]
        axes[0].scatter(sub["x"], sub["y"], s=20, c=col, edgecolor="white", lw=0.35, label=f"{sev} ({len(sub)})")
    axes[0].set_title(f"(a) HAND Depth (Crest = {res_b['metrics']['crest_height_m']:.1f} m) & Assets")
    axes[0].set_xlabel("Pixel Column")
    axes[0].set_ylabel("Pixel Row")
    axes[0].legend(loc="lower right", fontsize=7.0)
    fig.colorbar(im, ax=axes[0], label="Water Depth (m)", shrink=0.86)

    tbl = res_b["tables"]["exposure_by_type"].set_index("type")
    order = [c for c in ["Dry / Safe", "Shallow (<0.5 m)", "Moderate (0.5–1.5 m)", "Severe (>1.5 m)"] if c in tbl.columns]
    tbl[order].plot(kind="bar", stacked=True, color=[scol[c] for c in order], ax=axes[1], edgecolor="white")
    axes[1].set_title("(b) Exposed Asset Count by Facility Type")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Facility / Building Count")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].legend(fontsize=7.4)
    axes[1].grid(axis="y", alpha=0.45)
    fig.suptitle("Chapter 9 — Example B: HAND Depth & Compound Asset Exposure Triage", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch09_fig03_hand_depth_asset_exposure.png"))
    return paths
