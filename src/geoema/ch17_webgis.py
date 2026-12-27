"""Chapter 17: Interactive WebGIS, Dashboards & Decision Briefings."""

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
    make_rng,
    save_figure,
)

CHAPTER_META: dict[str, Any] = {
    "chapter": 17,
    "part": 5,
    "title": "Interactive WebGIS, Dashboards & Decision Briefings",
    "slug": "ch17_webgis",
    "opengeos_tools": ["leafmap", "anymap", "Solara", "Streamlit", "GeoLibre", "RustGIS"],
    "example_a_name": "End-to-End Resilience Briefing App",
    "example_b_name": "Policy Weight Sensitivity & Rank-Stability Audit",
    "equations_latex": [
        r"S_i(\mathbf{w}) = \frac{w_f F_i + w_h H_i + w_e E_i}{w_f + w_h + w_e}, \qquad \mathbf{w} \sim \operatorname{Dirichlet}(\alpha_f, \alpha_h, \alpha_e)",
        r"\rho_s = 1 - \frac{6\sum_{i=1}^{n} d_i^2}{n(n^2 - 1)}",
        r"\operatorname{Top5Freq}_i = \frac{1}{M}\sum_{m=1}^{M} \mathbf{1}\!\left[\operatorname{rank}_i(\mathbf{w}^{(m)}) \le 5\right]",
    ],
}


def _build_zones(seed: int = 2026) -> Any:
    rng = make_rng(seed)
    bbox = (-122.72, 45.48, -122.58, 45.58)
    gdf = build_grid_gdf(bbox, nx=4, ny=4, id_prefix="Z")
    n = len(gdf)
    gdf["flood_risk"] = np.round(rng.uniform(0.12, 0.94, n), 2)
    gdf["heat_risk"] = np.round(rng.uniform(0.18, 0.92, n), 2)
    gdf["svi_equity"] = np.round(rng.uniform(0.20, 0.95, n), 2)
    gdf["uncertainty"] = np.round(rng.uniform(0.06, 0.44, n), 2)
    return gdf


def run_example_a(
    w_flood: float = 0.40,
    w_heat: float = 0.30,
    w_equity: float = 0.30,
    max_uncertainty: float = 0.50,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: Multi-criteria reactive resilience dashboard scoring."""
    gdf = _build_zones(seed=seed)
    w_sum = max(w_flood + w_heat + w_equity, 1e-6)
    gdf["priority_score"] = np.round(
        (w_flood * gdf["flood_risk"] + w_heat * gdf["heat_risk"] + w_equity * gdf["svi_equity"]) / w_sum,
        3,
    )
    filtered = gdf[gdf["uncertainty"] <= max_uncertainty].copy()
    top5 = filtered.sort_values("priority_score", ascending=False).head(5).reset_index(drop=True)

    metrics = {
        "zones_total": len(gdf),
        "zones_passing_uncertainty": len(filtered),
        "zones_flagged_qa": len(gdf) - len(filtered),
        "top_zone_id": str(top5.iloc[0]["cell_id"]) if not top5.empty else "None",
        "top_zone_score": float(top5.iloc[0]["priority_score"]) if not top5.empty else 0.0,
        "mean_priority_score": round(float(filtered["priority_score"].mean()), 3) if not filtered.empty else 0.0,
    }
    summary = (
        f"Resilience briefing evaluated {len(gdf)} zones (weights: flood={w_flood:.2f}, heat={w_heat:.2f}, equity={w_equity:.2f}; "
        f"max uncertainty={max_uncertainty:.2f}). {metrics['zones_flagged_qa']} zones held for field QA; "
        f"Top priority: {metrics['top_zone_id']} ({metrics['top_zone_score']:.3f})."
    )
    return {
        "metrics": metrics,
        "tables": {"top5": top5.drop(columns="geometry"), "all_zones": gdf.drop(columns="geometry")},
        "gdf": gdf,
        "top5": top5,
        "summary": summary,
    }


def run_example_b(
    n_mc: int = 400,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Monte Carlo Dirichlet weight sensitivity & Top-5 rank stability."""
    rng = make_rng(seed + 67)
    gdf = _build_zones(seed=seed)
    X = gdf[["flood_risk", "heat_risk", "svi_equity"]].values
    n = len(gdf)
    weights = rng.dirichlet([2.0, 2.0, 2.0], size=n_mc)
    scores = X @ weights.T  # (n, n_mc)
    ranks = np.argsort(np.argsort(-scores, axis=0), axis=0) + 1  # 1 = highest priority
    top5_freq = (ranks <= 5).mean(axis=1) * 100.0
    mean_rank = ranks.mean(axis=1)
    std_rank = ranks.std(axis=1)

    stab_df = pd.DataFrame(
        {
            "zone_id": gdf["cell_id"],
            "top5_prob_pct": np.round(top5_freq, 1),
            "mean_rank": np.round(mean_rank, 2),
            "rank_std": np.round(std_rank, 2),
            "robust_tier": np.where(top5_freq >= 70.0, "Robust Priority", np.where(top5_freq >= 25.0, "Weight-Sensitive", "Low Priority")),
        }
    ).sort_values("top5_prob_pct", ascending=False).reset_index(drop=True)

    adoption_df = pd.DataFrame(
        [
            {"barrier": "Data Quality & CRS", "readiness_score": 84, "mitigation": "COG/GeoParquet + sidecars"},
            {"barrier": "Workflow Integration", "readiness_score": 78, "mitigation": "QGIS plugins + CLI parity"},
            {"barrier": "Cost & Licensing", "readiness_score": 92, "mitigation": "100% open-source OpenGeos"},
            {"barrier": "Staff Training & QA", "readiness_score": 68, "mitigation": "Streamlit sandbox + workshops"},
        ]
    )
    robust_cnt = int((stab_df["robust_tier"] == "Robust Priority").sum())
    sensitive_cnt = int((stab_df["robust_tier"] == "Weight-Sensitive").sum())
    metrics = {
        "mc_draws": int(n_mc),
        "robust_priority_zones": robust_cnt,
        "weight_sensitive_zones": sensitive_cnt,
        "most_stable_zone": str(stab_df.iloc[0]["zone_id"]),
        "most_stable_top5_pct": float(stab_df.iloc[0]["top5_prob_pct"]),
        "mean_adoption_readiness": round(float(adoption_df["readiness_score"].mean()), 1),
    }
    summary = (
        f"Across {n_mc} Dirichlet weight perturbations, {robust_cnt} zones remained robust Top-5 priorities (≥70%), "
        f"while {sensitive_cnt} zones were weight-sensitive (25–70%). Lead zone {metrics['most_stable_zone']} "
        f"stayed Top-5 in {metrics['most_stable_top5_pct']:.1f}% of policy scenarios."
    )
    return {
        "metrics": metrics,
        "tables": {"stability": stab_df, "adoption": adoption_df},
        "ranks": ranks,
        "zone_ids": gdf["cell_id"].tolist(),
        "summary": summary,
    }


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 17.1: WebGIS & Decision Briefing Deployment Architecture
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.1)
    ax.axis("off")
    ax.text(5.0, 3.78, "From Research Notebooks to Uncertainty-Aware Public Decision Briefings", ha="center", fontsize=12.4, fontweight="bold", color=NAVY)
    boxes = [
        (0.3, 1.15, 2.1, 2.0, "#E8F0F8", NAVY, "1. Packaged\nArtifacts", "COG / GeoParquet\nPMTiles + JSON stats\nValidated Ch. 4–16"),
        (2.75, 1.15, 2.1, 2.0, "#E3F2FD", TEAL, "2. Python Engine\nGeoEMA (geoema)", "Deterministic recipes\nReproducible metrics\nCLI + unit tests"),
        (5.20, 1.15, 2.1, 2.0, "#E8F5E9", GREEN, "3. Reactive Web\nStreamlit / Solara", "Policy weight sliders\nUncertainty filters\nleafmap / PyDeck"),
        (7.65, 1.15, 2.1, 2.0, "#FFF3E0", ORANGE, "4. Executive\nDecision Brief", "Top-5 ranked zones\nRank-stability proof\nPhased action plan"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1", facecolor=fc, edgecolor=ec, lw=1.7))
        ax.text(x + w / 2, y + h - 0.48, title, ha="center", va="center", fontsize=9.0, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.72, body, ha="center", va="center", fontsize=7.8, color="#1E293B", linespacing=1.42)
    for xa in (2.45, 4.90, 7.35):
        ax.annotate("", xy=(xa + 0.25, 2.15), xytext=(xa - 0.02, 2.15), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", color=SLATE, lw=1.6))
    ax.text(5.0, 0.50, "Design Rule: Expose hazard, equity, and uncertainty as separate interactive levers — never hide trade-offs.", ha="center", fontsize=8.4, fontweight="bold", color=NAVY)
    paths.append(save_figure(fig, output_dir / "ch17_fig01_webgis_deployment_architecture.png"))

    # Figure 17.2: Multi-Criteria Resilience Dashboard Snapshot (Example A)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    gdf = res_a["gdf"]
    gdf.plot(column="priority_score", cmap="YlOrRd", ax=axes[0], edgecolor="white", lw=0.9, legend=True,
             legend_kwds={"label": "Priority Score", "shrink": 0.82})
    for _, row in gdf.iterrows():
        c = row.geometry.centroid
        axes[0].text(c.x, c.y, f"{row['cell_id']}\n{row['priority_score']:.2f}", ha="center", va="center", fontsize=6.8, color="#111827", fontweight="bold")
    axes[0].set_title("(a) Integrated Multi-Criteria Priority Map")
    axes[0].set_xlabel("Longitude (°)")
    axes[0].set_ylabel("Latitude (°)")

    top5 = res_a["top5"]
    x_pos = np.arange(len(top5))
    w = 0.24
    axes[1].bar(x_pos - w, top5["flood_risk"], width=w, color=TEAL, label="Flood Risk")
    axes[1].bar(x_pos, top5["heat_risk"], width=w, color=ORANGE, label="Heat Risk")
    axes[1].bar(x_pos + w, top5["svi_equity"], width=w, color=PURPLE, label="SVI Equity")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(top5["cell_id"])
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title("(b) Top-5 Zones: Component Risk Profile")
    axes[1].set_ylabel("Normalized Score [0, 1]")
    axes[1].legend(fontsize=8.0)
    axes[1].grid(axis="y", alpha=0.45)
    fig.suptitle("Chapter 17 — Example A: Executive Resilience Briefing Dashboard Snapshot", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch17_fig02_multicriteria_resilience_dashboard.png"))

    # Figure 17.3: Dirichlet Weight Sensitivity & Adoption Scorecard (Example B)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
    sdf = res_b["tables"]["stability"].iloc[:10]
    cols = [CRIMSON if t == "Robust Priority" else (AMBER if t == "Weight-Sensitive" else SLATE) for t in sdf["robust_tier"]]
    axes[0].barh(sdf["zone_id"][::-1], sdf["top5_prob_pct"][::-1], color=cols[::-1], edgecolor="white")
    axes[0].axvline(70.0, color=CRIMSON, ls="--", lw=1.4, label="Robust Threshold (70%)")
    axes[0].set_xlim(0, 108)
    axes[0].set_title(f"(a) Top-5 Stability ({res_b['metrics']['mc_draws']} Dirichlet Draws)")
    axes[0].set_xlabel("Probability of Ranking in Top 5 (%)")
    axes[0].legend(fontsize=7.8)
    axes[0].grid(axis="x", alpha=0.45)

    adf = res_b["tables"]["adoption"]
    axes[1].barh(adf["barrier"][::-1], adf["readiness_score"][::-1], color=[GREEN, TEAL, CYAN, AMBER][::-1], edgecolor=NAVY, lw=0.5)
    for i, (_, r) in enumerate(adf.iloc[::-1].iterrows()):
        axes[1].text(r["readiness_score"] + 1.5, i, f"{r['readiness_score']}%", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
    axes[1].set_xlim(0, 108)
    axes[1].set_title("(b) Municipal GeoAI Adoption Readiness")
    axes[1].set_xlabel("Readiness Score (0–100)")
    axes[1].grid(axis="x", alpha=0.45)
    fig.suptitle("Chapter 17 — Example B: Policy Sensitivity Audit & Institutional Readiness", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch17_fig03_weight_sensitivity_rank_stability.png"))
    return paths
