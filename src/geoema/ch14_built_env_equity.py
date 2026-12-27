"""Chapter 14: Built Environment, Walkability & Health Equity."""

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
    PURPLE,
    SLATE,
    TEAL,
    apply_book_style,
    build_grid_gdf,
    gini_coefficient,
    lorenz_curve,
    make_rng,
    save_figure,
)

CHAPTER_META: dict[str, Any] = {
    "chapter": 14,
    "part": 4,
    "title": "Built Environment, Walkability & Health Equity",
    "slug": "ch14_built_env_equity",
    "opengeos_tools": ["segment-geospatial", "geoai", "leafmap", "Overture Maps"],
    "example_a_name": "Greenspace Equity Audit Across Neighborhoods",
    "example_b_name": "Streetscape Walkability, 2SFCA Clinic Access & Lorenz Equity Curve",
    "equations_latex": [
        r"G_i = \frac{A_{\text{green},i}}{P_i}, \qquad \operatorname{EPS}_i = 100\left(w_g \widetilde{\text{Deficit}}_i + w_s \operatorname{SVI}_i + w_c \widetilde{\text{ClinicDist}}_i\right)",
        r"A_i^{\text{2SFCA}} = \sum_{j \in \{d_{ij} \le d_0\}} R_j, \qquad R_j = \frac{S_j}{\sum_{k \in \{d_{kj} \le d_0\}} P_k}",
        r"\operatorname{Gini} = \frac{2\sum_{i=1}^{n} i\, y_{(i)}}{n\sum_{i=1}^{n} y_{(i)}} - \frac{n+1}{n}",
    ],
}


def run_example_a(
    who_target_m2: float = 9.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: Neighborhood greenspace per-capita audit & SVI equity quintiles."""
    rng = make_rng(seed)
    bbox = (-122.72, 45.48, -122.58, 45.58)
    gdf = build_grid_gdf(bbox, nx=4, ny=4, id_prefix="N")
    n = len(gdf)
    # Realistic negative correlation between SVI and green space access
    svi = np.clip(np.linspace(0.22, 0.92, n) + rng.normal(0, 0.08, n), 0.08, 0.98)
    rng.shuffle(svi)
    pop = rng.integers(2400, 6800, size=n)
    green_m2_cap = np.clip(20.5 - 16.5 * svi + rng.normal(0, 2.5, n), 1.8, 28.0)
    clinic_km = np.clip(0.5 + 2.4 * svi + rng.normal(0, 0.35, n), 0.3, 3.8)

    deficit = np.clip((who_target_m2 - green_m2_cap) / who_target_m2, 0.0, 1.0)
    clinic_norm = (clinic_km - clinic_km.min()) / max(clinic_km.max() - clinic_km.min(), 1e-6)
    eps = 100.0 * (0.45 * deficit + 0.35 * svi + 0.20 * clinic_norm)
    quintiles = pd.qcut(eps, q=5, labels=["Q1 (Low)", "Q2", "Q3", "Q4", "Q5 (Highest)"])

    gdf["population"] = pop
    gdf["green_m2_cap"] = np.round(green_m2_cap, 2)
    gdf["svi"] = np.round(svi, 3)
    gdf["clinic_km"] = np.round(clinic_km, 2)
    gdf["priority_score"] = np.round(eps, 1)
    gdf["quintile"] = quintiles.astype(str)

    below_who = int((green_m2_cap < who_target_m2).sum())
    gini_green = gini_coefficient(green_m2_cap)
    metrics = {
        "neighborhoods": n,
        "who_target_m2": float(who_target_m2),
        "below_who_count": below_who,
        "below_who_pct": round(100.0 * below_who / n, 1),
        "mean_green_m2_cap": round(float(green_m2_cap.mean()), 2),
        "gini_greenspace": round(gini_green, 3),
        "q5_mean_score": round(float(gdf.loc[gdf["quintile"] == "Q5 (Highest)", "priority_score"].mean()), 1),
    }
    q_tbl = gdf.groupby("quintile", observed=False)[["green_m2_cap", "svi", "clinic_km", "priority_score"]].mean().round(2).reset_index()
    summary = (
        f"Audited {n} neighborhoods against WHO {who_target_m2:.1f} m²/person benchmark: "
        f"{below_who}/{n} ({metrics['below_who_pct']:.1f}%) fall below target (Gini={gini_green:.3f}). "
        f"Q5 priority tracts average EPS={metrics['q5_mean_score']:.1f}/100."
    )
    return {"metrics": metrics, "tables": {"quintiles": q_tbl}, "gdf": gdf, "summary": summary}


def run_example_b(
    catchment_km: float = 2.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Streetscape walkability (GVI/SVF/ADA) & 2SFCA clinic accessibility."""
    rng = make_rng(seed + 53)
    n_tracts = 20
    # Coordinates (km)
    tx = rng.uniform(0.5, 9.5, n_tracts)
    ty = rng.uniform(0.5, 9.5, n_tracts)
    pop = rng.integers(1500, 6200, size=n_tracts)
    gvi = np.clip(rng.uniform(0.08, 0.42, n_tracts), 0.05, 0.55)
    ada_sidewalk = np.clip(rng.uniform(0.35, 0.96, n_tracts), 0.2, 1.0)
    walkability = 100.0 * (0.45 * gvi / 0.45 + 0.55 * ada_sidewalk)

    # 6 clinics with capacity S_j (physicians)
    cx = np.array([2.2, 4.8, 6.9, 3.5, 7.6, 5.1])
    cy = np.array([3.0, 5.4, 2.8, 7.2, 6.8, 4.1])
    cap = np.array([12, 18, 10, 14, 9, 15], dtype=float)

    dist = np.sqrt((tx[:, None] - cx[None, :]) ** 2 + (ty[:, None] - cy[None, :]) ** 2)
    in_catch = dist <= catchment_km
    # Step 1: clinic supply-to-demand ratio R_j (per 1,000 pop)
    R = np.zeros(len(cx))
    for j in range(len(cx)):
        denom = float(pop[in_catch[:, j]].sum())
        R[j] = (cap[j] / denom * 1000.0) if denom > 0 else 0.0
    # Step 2: tract accessibility A_i
    A = in_catch @ R
    gini_acc = gini_coefficient(A)
    lx, ly = lorenz_curve(A)

    df = pd.DataFrame(
        {
            "tract": [f"T-{i+1:02d}" for i in range(n_tracts)],
            "population": pop,
            "gvi": np.round(gvi, 3),
            "ada_sidewalk": np.round(ada_sidewalk, 3),
            "walkability": np.round(walkability, 1),
            "access_2sfca": np.round(A, 3),
        }
    )
    deserts = int((A < 0.25).sum())
    metrics = {
        "catchment_km": float(catchment_km),
        "mean_walkability": round(float(walkability.mean()), 1),
        "mean_2sfca_per_1k": round(float(A.mean()), 3),
        "access_desert_tracts": deserts,
        "gini_clinic_access": round(gini_acc, 3),
    }
    summary = (
        f"2SFCA analysis (catchment={catchment_km:.1f} km) found {deserts}/{n_tracts} clinic access deserts "
        f"(mean={metrics['mean_2sfca_per_1k']:.3f} physicians/1k, Gini={gini_acc:.3f}; mean walkability={metrics['mean_walkability']:.1f}/100)."
    )
    return {"metrics": metrics, "tables": {"tracts": df.head(12)}, "df": df, "lx": lx, "ly": ly, "summary": summary}


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 14.1: Built Environment & Health Equity Framework
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    ax.text(5.0, 3.68, "Built Environment, Walkability & Distributive Health Equity Framework", ha="center", fontsize=12.4, fontweight="bold", color=NAVY)
    boxes = [
        (0.3, 1.15, 2.1, 1.95, "#E8F5E9", GREEN, "Streetscape &\nCanopy Sensing", "Aerial COGs + SVI\nsamgeo GVI & SVF\nADA sidewalk curb ramps"),
        (2.75, 1.15, 2.1, 1.95, "#E3F2FD", TEAL, "Access &\nService Metrics", "m² greenspace / person\n2SFCA clinic ratios\nWHO 9 m² benchmark"),
        (5.20, 1.15, 2.1, 1.95, "#FFF3E0", ORANGE, "Social Vulnerability\n& Equity Lens", "CDC/SVI overlay\nGini & Lorenz curves\nQ1–Q5 priority tiers"),
        (7.65, 1.15, 2.1, 1.95, "#F3E5F5", PURPLE, "Anti-Displacement\nGovernance", "Community co-design\nBenefit retention\nEquitable siting"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1", facecolor=fc, edgecolor=ec, lw=1.7))
        ax.text(x + w / 2, y + h - 0.45, title, ha="center", va="center", fontsize=9.0, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.72, body, ha="center", va="center", fontsize=7.8, color="#1E293B", linespacing=1.42)
    for xa in (2.45, 4.90, 7.35):
        ax.annotate("", xy=(xa + 0.25, 2.12), xytext=(xa - 0.02, 2.12), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", color=SLATE, lw=1.6))
    ax.text(5.0, 0.50, "Equity Mandate: Pair greening and clinic investments with housing stabilization to prevent green gentrification.", ha="center", fontsize=8.4, fontweight="bold", color=NAVY)
    paths.append(save_figure(fig, output_dir / "ch14_fig01_built_env_equity_framework.png"))

    # Figure 14.2: Greenspace Equity Quintiles (Example A)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    gdf = res_a["gdf"]
    gdf.plot(column="priority_score", cmap="RdYlGn_r", ax=axes[0], edgecolor="white", lw=0.9, legend=True,
             legend_kwds={"label": "Equity Priority Score (0–100)", "shrink": 0.82})
    for _, row in gdf.iterrows():
        c = row.geometry.centroid
        axes[0].text(c.x, c.y, f"{row['cell_id']}\n{row['green_m2_cap']:.1f} m²", ha="center", va="center", fontsize=6.6, color="#111827", fontweight="bold")
    axes[0].set_title("(a) Neighborhood Equity Priority Map")
    axes[0].set_xlabel("Longitude (°)")
    axes[0].set_ylabel("Latitude (°)")

    qt = res_a["tables"]["quintiles"]
    axes[1].bar(qt["quintile"], qt["green_m2_cap"], color=[GREEN, "#81C784", AMBER, ORANGE, CRIMSON], edgecolor="white", width=0.58)
    axes[1].axhline(res_a["metrics"]["who_target_m2"], color=NAVY, ls="--", lw=1.8, label=f"WHO Target ({res_a['metrics']['who_target_m2']:.0f} m²/person)")
    axes[1].set_title(f"(b) Greenspace by Equity Quintile (Gini = {res_a['metrics']['gini_greenspace']:.2f})")
    axes[1].set_ylabel("Mean Greenspace (m² / resident)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.45)
    fig.suptitle("Chapter 14 — Example A: Neighborhood Greenspace Equity Audit", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch14_fig02_greenspace_equity_quintiles.png"))

    # Figure 14.3: Walkability & Lorenz Equity Curve (Example B)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    df = res_b["df"]
    sc = axes[0].scatter(df["walkability"], df["access_2sfca"], s=df["population"] / 45.0, c=df["gvi"], cmap="YlGn", edgecolor=NAVY, lw=0.6, alpha=0.88)
    axes[0].axhline(0.25, color=CRIMSON, ls="--", lw=1.3, label="Access Desert Threshold")
    fig.colorbar(sc, ax=axes[0], label="Green View Index (GVI)")
    axes[0].set_title("(a) Walkability vs. 2SFCA Clinic Access")
    axes[0].set_xlabel("Walkability & ADA Score (0–100)")
    axes[0].set_ylabel("2SFCA Access (physicians / 1,000)")
    axes[0].legend(loc="upper left", fontsize=7.8)
    axes[0].grid(True, alpha=0.45)

    axes[1].plot([0, 1], [0, 1], "k--", lw=1.4, label="Perfect Equality Line")
    axes[1].plot(res_b["lx"], res_b["ly"], color=TEAL, lw=2.4, label=f"2SFCA Access Lorenz (Gini={res_b['metrics']['gini_clinic_access']:.3f})")
    axes[1].fill_between(res_b["lx"], res_b["ly"], res_b["lx"], color=TEAL, alpha=0.14)
    axes[1].set_title("(b) Lorenz Curve of Healthcare Accessibility")
    axes[1].set_xlabel("Cumulative Share of Neighborhoods")
    axes[1].set_ylabel("Cumulative Share of Clinic Access")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.45)
    fig.suptitle("Chapter 14 — Example B: Streetscape Walkability & Healthcare Access Inequality", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch14_fig03_walkability_lorenz_2sfca.png"))
    return paths
