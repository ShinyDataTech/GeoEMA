"""Chapter 15: Urban Growth, Zoning & Spatiotemporal Simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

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
    "chapter": 15,
    "part": 5,
    "title": "Urban Growth, Zoning & Spatiotemporal Simulation",
    "slug": "ch15_urban_growth",
    "opengeos_tools": ["geemap", "geopandas", "leafmap", "geoai"],
    "example_a_name": "Multi-Decade Sprawl & Hazard-Encroachment Scenario",
    "example_b_name": "Hybrid Cellular Automata–Logistic Urban Growth Simulation",
    "equations_latex": [
        r"\operatorname{CAGR} = \left(\frac{A_{t_2}}{A_{t_1}}\right)^{\frac{1}{t_2 - t_1}} - 1",
        r"P_{i,j}^{\text{dev}}(t+1) = \sigma\!\left(\beta_0 + \beta_1 N_{i,j}(t) + \beta_2 S_{i,j} - \beta_3 H_{i,j}\right) \cdot Z_{i,j}",
        r"H_n = -\frac{1}{\ln(K)} \sum_{k=1}^{K} p_k \ln(p_k)",
    ],
}


def run_example_a(
    horizon_growth_pct: float = 20.0,
    zoning_reduction_factor: float = 0.25,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: GHSL multi-decade urban growth & 2040 zoning scenario trade-offs."""
    rng = make_rng(seed)
    # Multi-epoch urban built-up footprint (km^2) calibrated to fast-growing metro fringe
    epochs = pd.DataFrame(
        {
            "year": [2000, 2005, 2010, 2015, 2020, 2025],
            "built_km2": [142.0, 168.5, 198.2, 231.0, 267.4, 304.8],
            "hazard_zone_km2": [14.2, 18.6, 23.4, 29.5, 36.1, 43.8],
        }
    )
    cagr = (304.8 / 142.0) ** (1.0 / 25.0) - 1.0
    added_km2 = 304.8 * (horizon_growth_pct / 100.0)
    # Baseline BAU puts 24% of new sprawl into floodplain/steep hazard zones
    bau_hazard_add = added_km2 * 0.24
    managed_hazard_add = bau_hazard_add * zoning_reduction_factor
    bau_agri_loss = added_km2 * 0.58
    managed_agri_loss = added_km2 * 0.26

    scenarios_df = pd.DataFrame(
        [
            {
                "scenario": "2025 Baseline",
                "total_built_km2": 304.8,
                "hazard_encroach_km2": 43.8,
                "new_agri_loss_km2": 0.0,
                "compactness_index": 0.61,
            },
            {
                "scenario": "2040 Business-as-Usual",
                "total_built_km2": round(304.8 + added_km2, 1),
                "hazard_encroach_km2": round(43.8 + bau_hazard_add, 1),
                "new_agri_loss_km2": round(bau_agri_loss, 1),
                "compactness_index": 0.53,
            },
            {
                "scenario": "2040 Managed Zoning",
                "total_built_km2": round(304.8 + added_km2, 1),
                "hazard_encroach_km2": round(43.8 + managed_hazard_add, 1),
                "new_agri_loss_km2": round(managed_agri_loss, 1),
                "compactness_index": 0.74,
            },
        ]
    )
    avoided_km2 = round(bau_hazard_add - managed_hazard_add, 2)
    metrics = {
        "cagr_2000_2025_pct": round(cagr * 100.0, 2),
        "added_footprint_km2": round(added_km2, 1),
        "bau_2040_hazard_km2": round(43.8 + bau_hazard_add, 1),
        "managed_2040_hazard_km2": round(43.8 + managed_hazard_add, 1),
        "avoided_hazard_km2": avoided_km2,
        "avoided_agri_loss_km2": round(bau_agri_loss - managed_agri_loss, 1),
    }
    summary = (
        f"2000–2025 built-up area grew at {metrics['cagr_2000_2025_pct']:.2f}% CAGR (142.0 → 304.8 km²). "
        f"Under +{horizon_growth_pct:.0f}% growth to 2040, managed zoning avoids {avoided_km2:.1f} km² of "
        f"hazard encroachment and preserves {metrics['avoided_agri_loss_km2']:.1f} km² of agricultural fringe."
    )
    return {"metrics": metrics, "tables": {"epochs": epochs, "scenarios": scenarios_df}, "summary": summary}


def run_example_b(
    zoning_strictness: float = 0.8,
    n_steps: int = 15,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Hybrid Cellular Automata–Logistic growth simulation & Shannon entropy."""
    rng = make_rng(seed + 59)
    n = 64
    yy, xx = np.mgrid[0:n, 0:n]
    urban_mask = (((xx - 30) ** 2 + (yy - 32) ** 2) < 11 ** 2)
    # Add highway satellite node
    urban_mask |= (((xx - 48) ** 2 + (yy - 24) ** 2) < 4.5 ** 2)
    urban_2025 = urban_mask.astype(float)
    road_dist = np.abs(yy - (32 - 0.35 * (xx - 30)))
    suitability = np.clip(np.exp(-road_dist / 14.0), 0.05, 1.0)
    hazard = ((xx > 10) & (xx < 24) & (yy > 18) & (yy < 50)).astype(float)  # Floodplain zone

    def simulate(protect: bool) -> tuple[np.ndarray, list[float]]:
        state = urban_2025.copy()
        ent_hist = []
        for _ in range(n_steps):
            nbr = uniform_filter(state, size=3, mode="constant")
            z_mult = (1.0 - zoning_strictness * hazard) if protect else np.ones_like(hazard)
            logit = -3.4 + 4.4 * nbr + 1.8 * suitability - (2.6 * hazard if protect else 0.0)
            prob = (1.0 / (1.0 + np.exp(-logit))) * z_mult
            grow = (state == 0) & (rng.random((n, n)) < prob * 0.22)
            state = np.clip(state + grow.astype(float), 0, 1)
            # Compute normalized Shannon entropy across 8 concentric rings
            rad = np.sqrt((xx - 32) ** 2 + (yy - 32) ** 2)
            hist, _ = np.histogram(rad[state == 1], bins=np.linspace(0, 46, 9))
            p = hist / max(hist.sum(), 1)
            p = p[p > 0]
            ent_hist.append(float(-np.sum(p * np.log(p)) / np.log(8)))
        return state, ent_hist

    bau_2040, ent_bau = simulate(protect=False)
    mgd_2040, ent_mgd = simulate(protect=True)

    bau_haz_px = int((bau_2040 * hazard).sum())
    mgd_haz_px = int((mgd_2040 * hazard).sum())
    metrics = {
        "base_urban_px": int(urban_2025.sum()),
        "bau_2040_px": int(bau_2040.sum()),
        "managed_2040_px": int(mgd_2040.sum()),
        "bau_hazard_px": bau_haz_px,
        "managed_hazard_px": mgd_haz_px,
        "entropy_bau": round(ent_bau[-1], 3),
        "entropy_managed": round(ent_mgd[-1], 3),
        "hazard_reduction_pct": round(100.0 * (1.0 - mgd_haz_px / max(bau_haz_px, 1)), 1),
    }
    summary = (
        f"CA-Logistic 15-year simulation: Managed zoning cut hazard-zone urban pixels from {bau_haz_px} to {mgd_haz_px} "
        f"({metrics['hazard_reduction_pct']:.1f}% reduction) and shifted sprawl Shannon entropy from "
        f"{metrics['entropy_bau']:.3f} (BAU) to {metrics['entropy_managed']:.3f} (compact)."
    )
    return {
        "metrics": metrics,
        "tables": {
            "comparison": pd.DataFrame(
                [
                    {"metric": "Urban Pixels", "BAU_2040": metrics["bau_2040_px"], "Managed_2040": metrics["managed_2040_px"]},
                    {"metric": "Hazard-Zone Pixels", "BAU_2040": bau_haz_px, "Managed_2040": mgd_haz_px},
                    {"metric": "Shannon Entropy (H_n)", "BAU_2040": metrics["entropy_bau"], "Managed_2040": metrics["entropy_managed"]},
                ]
            )
        },
        "urban_2025": urban_2025,
        "bau_2040": bau_2040,
        "mgd_2040": mgd_2040,
        "hazard": hazard,
        "ent_bau": ent_bau,
        "ent_mgd": ent_mgd,
        "summary": summary,
    }


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 15.1: Hybrid CA-ML Urban Growth Architecture
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.1)
    ax.axis("off")
    ax.text(5.0, 3.78, "Hybrid Cellular Automata – GeoAI Urban Growth & Zoning Simulation Architecture", ha="center", fontsize=12.4, fontweight="bold", color=NAVY)
    blocks = [
        (0.3, 1.15, 2.1, 2.0, "#E8F0F8", NAVY, "Historical State\nGHSL / LULC", "2000 → 2025 built-up\nRoad & transit proximity\nDEM & slope layers"),
        (2.75, 1.15, 2.1, 2.0, "#E3F2FD", TEAL, "ML Suitability\nSurface", "Logistic / RF / ConvLSTM\nP(develop | neighbors,\naccessibility)"),
        (5.20, 1.15, 2.1, 2.0, "#FFF3E0", ORANGE, "Policy & Hazard\nConstraints Z_ij", "Floodplain exclusion\nProtected farmland\nTransit-oriented bonus"),
        (7.65, 1.15, 2.1, 2.0, "#E8F5E9", GREEN, "2040 Scenarios\n& Sprawl Audit", "Shannon entropy H_n\nEncroachment km²\nPlanning hearing brief"),
    ]
    for x, y, w, h, fc, ec, title, body in blocks:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1", facecolor=fc, edgecolor=ec, lw=1.7))
        ax.text(x + w / 2, y + h - 0.48, title, ha="center", va="center", fontsize=9.0, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.72, body, ha="center", va="center", fontsize=7.8, color="#1E293B", linespacing=1.42)
    for xa in (2.45, 4.90, 7.35):
        ax.annotate("", xy=(xa + 0.25, 2.15), xytext=(xa - 0.02, 2.15), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", color=SLATE, lw=1.6))
    ax.text(5.0, 0.50, "Simulations guide policy trade-offs rather than claiming deterministic predictions of future parcel development.", ha="center", fontsize=8.4, fontweight="bold", color=NAVY)
    paths.append(save_figure(fig, output_dir / "ch15_fig01_urban_growth_ca_ml_architecture.png"))

    # Figure 15.2: Sprawl & Hazard Encroachment Scenarios (Example A)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    ep = res_a["tables"]["epochs"]
    axes[0].plot(ep["year"], ep["built_km2"], "o-", color=NAVY, lw=2.3, label="Total Built-Up (km²)")
    axes[0].plot(ep["year"], ep["hazard_zone_km2"], "s--", color=CRIMSON, lw=2.1, label="Inside Hazard Zones (km²)")
    axes[0].set_title(f"(a) Historical Growth (CAGR = {res_a['metrics']['cagr_2000_2025_pct']:.2f}%/yr)")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Footprint Area (km²)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.45)

    sc = res_a["tables"]["scenarios"]
    x_pos = np.arange(len(sc))
    w = 0.35
    axes[1].bar(x_pos - w / 2, sc["hazard_encroach_km2"], width=w, color=CRIMSON, label="Hazard Encroachment (km²)")
    axes[1].bar(x_pos + w / 2, sc["new_agri_loss_km2"], width=w, color=AMBER, label="New Ag Land Loss (km²)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(["2025\nBaseline", "2040\nBAU", "2040\nManaged"])
    axes[1].set_title(f"(b) 2040 Trade-Offs (Avoids {res_a['metrics']['avoided_hazard_km2']:.1f} km² Hazard)")
    axes[1].set_ylabel("Area (km²)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.45)
    fig.suptitle("Chapter 15 — Example A: Multi-Decade Sprawl & Hazard-Encroachment Scenarios", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch15_fig02_sprawl_encroachment_scenarios.png"))

    # Figure 15.3: CA Simulation Maps & Entropy Trajectory (Example B)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    from matplotlib.colors import ListedColormap

    def make_map(state: np.ndarray) -> np.ndarray:
        out = np.zeros((*state.shape, 3))
        out[:] = [0.90, 0.92, 0.89]
        out[res_b["hazard"] == 1] = [0.68, 0.85, 0.96]
        out[state == 1] = [0.85, 0.35, 0.15]
        out[res_b["urban_2025"] == 1] = [0.11, 0.21, 0.36]
        out[(state == 1) & (res_b["hazard"] == 1)] = [0.70, 0.08, 0.12]
        return out

    axes[0].imshow(make_map(res_b["bau_2040"]), origin="lower")
    axes[0].set_title(f"(a) BAU 2040 ({res_b['metrics']['bau_hazard_px']} hazard px)")
    axes[1].imshow(make_map(res_b["mgd_2040"]), origin="lower")
    axes[1].set_title(f"(b) Managed 2040 ({res_b['metrics']['managed_hazard_px']} hazard px)")

    yrs = np.arange(2026, 2026 + len(res_b["ent_bau"]))
    axes[2].plot(yrs, res_b["ent_bau"], "o-", color=CRIMSON, lw=2.0, label="BAU Sprawl")
    axes[2].plot(yrs, res_b["ent_mgd"], "s-", color=GREEN, lw=2.0, label="Managed Zoning")
    axes[2].set_title("(c) Normalized Shannon Entropy")
    axes[2].set_xlabel("Simulation Year")
    axes[2].set_ylabel("Entropy H_n (0=compact, 1=dispersed)")
    axes[2].legend(fontsize=8.0)
    axes[2].grid(True, alpha=0.45)
    fig.suptitle("Chapter 15 — Example B: Cellular Automata Growth Simulation & Sprawl Diagnostics", fontsize=12.2, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch15_fig03_ca_simulation_entropy_metrics.png"))
    return paths
