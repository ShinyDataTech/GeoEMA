"""Chapter 4: Explainability, Uncertainty, Privacy & Governance."""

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
    LIGHT_GRAY,
    NAVY,
    ORANGE,
    PURPLE,
    SLATE,
    TEAL,
    apply_book_style,
    build_grid_gdf,
    make_rng,
    save_figure,
    shannon_entropy,
)

CHAPTER_META: dict[str, Any] = {
    "chapter": 4,
    "part": 1,
    "title": "Explainability, Uncertainty, Privacy & Governance",
    "slug": "ch04_xai_uncertainty_privacy",
    "opengeos_tools": ["leafmap", "anymap", "geoai", "QGIS"],
    "example_a_name": "Privacy-Preserving Risk Surface & Uncertainty Review",
    "example_b_name": "Spatial SHAP Feature Attribution & Utility-Privacy Pareto Frontier",
    "equations_latex": [
        r"\bar{p}_i = \frac{1}{K}\sum_{k=1}^{K} p_{i,k}, \quad H_i = -\left[\bar{p}_i \log_2 \bar{p}_i + (1 - \bar{p}_i)\log_2(1 - \bar{p}_i)\right]",
        r"\tilde{c}_i = c_i + \operatorname{Laplace}\!\left(0,\, \frac{\Delta f}{\epsilon}\right)",
        r"\hat{f}(x_i) = \phi_0 + \sum_{j=1}^{M} \phi_{i,j}",
    ],
}


def run_example_a(
    n_ensemble: int = 5,
    k_min: int = 50,
    epsilon: float = 1.0,
    risk_thresh: float = 0.55,
    entropy_thresh: float = 0.78,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: Ensemble uncertainty, k-anonymity suppression, and Laplace DP noise."""
    rng = make_rng(seed)
    bbox = (-122.38, 47.45, -122.15, 47.62)
    gdf = build_grid_gdf(bbox, nx=10, ny=10, id_prefix="Z")
    n = len(gdf)
    yy, xx = np.mgrid[0:10, 0:10]
    base_risk = np.clip(0.18 + 0.65 * np.exp(-((xx - 3.0) ** 2 + (yy - 5.5) ** 2) / 14.0) + rng.normal(0, 0.06, (10, 10)), 0.05, 0.95).ravel()
    # Higher disagreement near transition zones / eastern hills
    spread = np.clip(0.05 + 0.14 * (xx / 9.0) + rng.uniform(0, 0.06, (10, 10)), 0.04, 0.28).ravel()
    member_probs = np.clip(base_risk[:, None] + rng.normal(0, spread[:, None], (n, n_ensemble)), 0.02, 0.98)

    mean_p = member_probs.mean(axis=1)
    std_p = member_probs.std(axis=1)
    ent = shannon_entropy(mean_p)

    raw_pop = rng.integers(18, 420, size=n)
    suppressed = raw_pop < k_min
    lap_scale = 1.0 / max(epsilon, 0.1)
    dp_pop = np.maximum(0, np.round(raw_pop + rng.laplace(0.0, lap_scale * 10.0, size=n))).astype(int)
    dp_pop_pub = np.where(suppressed, -1, dp_pop)
    mae_dp = float(np.mean(np.abs(dp_pop[~suppressed] - raw_pop[~suppressed]))) if (~suppressed).any() else 0.0

    triage = np.where(
        suppressed,
        "Suppressed (Privacy)",
        np.where(
            (mean_p >= risk_thresh) & (ent < entropy_thresh),
            "High Risk / Confident (Act)",
            np.where(
                (mean_p >= risk_thresh) & (ent >= entropy_thresh),
                "High Risk / Uncertain (Field QA)",
                "Moderate / Low Risk (Monitor)",
            ),
        ),
    )
    gdf["mean_risk"] = np.round(mean_p, 3)
    gdf["ens_std"] = np.round(std_p, 3)
    gdf["entropy_bits"] = np.round(ent, 3)
    gdf["raw_count"] = raw_pop
    gdf["dp_count_pub"] = dp_pop_pub
    gdf["suppressed"] = suppressed
    gdf["triage"] = triage

    triage_df = gdf["triage"].value_counts().rename_axis("category").reset_index(name="cells")
    metrics = {
        "ensemble_k": int(n_ensemble),
        "k_min_privacy": int(k_min),
        "epsilon": float(epsilon),
        "suppressed_cells": int(suppressed.sum()),
        "confident_action_cells": int((triage == "High Risk / Confident (Act)").sum()),
        "field_qa_cells": int((triage == "High Risk / Uncertain (Field QA)").sum()),
        "mean_entropy_bits": round(float(ent.mean()), 3),
        "dp_mae_count": round(mae_dp, 2),
    }
    summary = (
        f"Evaluated K={n_ensemble} ensemble across 100 zones: suppressed {metrics['suppressed_cells']} cells "
        f"(n < {k_min}), flagged {metrics['confident_action_cells']} for immediate action and "
        f"{metrics['field_qa_cells']} for mandatory field QA (mean H={metrics['mean_entropy_bits']:.3f} bits; "
        f"DP ε={epsilon:.1f}, MAE={mae_dp:.1f} persons)."
    )
    return {"metrics": metrics, "tables": {"triage": triage_df}, "gdf": gdf, "summary": summary}


def run_example_b(
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Spatial SHAP Attribution & Differential Privacy Utility-Privacy Frontier."""
    rng = make_rng(seed + 19)
    features = ["Impervious %", "Low Canopy", "Slope / Runoff", "Older Housing", "Transit Gap"]
    # Illustrative local additive SHAP contributions across 4 representative neighborhood archetypes
    shap_matrix = np.array(
        [
            [0.26, 0.14, 0.09, 0.11, 0.05],   # Industrial Valley (Hot + Flood)
            [0.18, 0.11, 0.03, 0.19, 0.14],   # Underserved Transit Tract
            [-0.14, -0.18, 0.12, -0.05, 0.08], # Forested Steep Foothills
            [-0.22, -0.15, -0.09, -0.08, -0.06], # Green Suburban Baseline
        ]
    )
    archetypes = ["Industrial Valley", "Underserved Corridor", "Steep Foothills", "Green Suburb"]
    base_val = 0.35
    preds = base_val + shap_matrix.sum(axis=1)
    shap_df = pd.DataFrame(shap_matrix, index=archetypes, columns=features)
    shap_df["base_value"] = base_val
    shap_df["predicted_risk"] = np.round(preds, 3)

    # DP epsilon sweep (utility vs privacy)
    epsilons = np.array([0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    raw_pop = rng.integers(50, 450, size=200)
    maes, reid_risk = [], []
    for eps in epsilons:
        noisy = np.maximum(0, raw_pop + rng.laplace(0, 10.0 / eps, size=raw_pop.size))
        maes.append(float(np.mean(np.abs(noisy - raw_pop))))
        reid_risk.append(float(100.0 * (1.0 - np.exp(-eps / 2.6))))
    pareto_df = pd.DataFrame(
        {
            "epsilon": epsilons,
            "dp_mae_persons": np.round(maes, 2),
            "relative_reid_risk_pct": np.round(reid_risk, 1),
        }
    )
    metrics = {
        "top_global_driver": features[int(np.argmax(np.abs(shap_matrix).mean(axis=0)))],
        "max_predicted_risk": round(float(preds.max()), 3),
        "recommended_epsilon": 1.0,
        "mae_at_eps_1": float(pareto_df.loc[pareto_df["epsilon"] == 1.0, "dp_mae_persons"].iloc[0]),
        "mae_at_eps_01": float(pareto_df.loc[pareto_df["epsilon"] == 0.1, "dp_mae_persons"].iloc[0]),
    }
    summary = (
        f"Global SHAP identifies '{metrics['top_global_driver']}' as the strongest risk driver across archetypes. "
        f"At recommended privacy budget ε=1.0, Laplace DP MAE drops to {metrics['mae_at_eps_1']:.1f} persons "
        f"(vs {metrics['mae_at_eps_01']:.1f} at ε=0.1)."
    )
    return {"metrics": metrics, "tables": {"shap": shap_df.reset_index(names="archetype"), "pareto": pareto_df}, "shap_matrix": shap_matrix, "features": features, "archetypes": archetypes, "summary": summary}


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 4.1: Uncertainty, XAI & Privacy Governance Pipeline
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    ax.text(5.0, 4.18, "Four-Layer Responsible GeoAI Governance & Uncertainty Pipeline", ha="center",
            fontsize=13, fontweight="bold", color=NAVY)
    layers = [
        (0.3, 1.35, 2.15, 2.2, "#E3F2FD", TEAL, "Layer 1: Ensemble\nUncertainty", "K-member predictions\nPredictive entropy H_i\nSeparate aleatoric vs.\nepistemic spread"),
        (2.72, 1.35, 2.15, 2.2, "#E8F5E9", GREEN, "Layer 2: Local\nExplainability (XAI)", "Spatial SHAP values\nPhysical driver checks\nPlain-language reasons\nfor each priority tract"),
        (5.14, 1.35, 2.15, 2.2, "#F3E5F5", PURPLE, "Layer 3: Privacy\nby Design", "Polygon aggregation\nk-anonymity (n ≥ 50)\nLaplace DP noise (ε)\nSVI face/plate blurring"),
        (7.56, 1.35, 2.15, 2.2, "#FFF3E0", ORANGE, "Layer 4: Adaptive\nDecision Triage", "Confident → Act now\nUncertain → Field QA\nSuppressed → Merge\nHuman sign-off logged"),
    ]
    for x, y, w, h, fc, ec, title, body in layers:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1",
                                       facecolor=fc, edgecolor=ec, lw=1.7)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.45, title, ha="center", va="center", fontsize=9.1, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.85, body, ha="center", va="center", fontsize=7.8, color="#1E293B", linespacing=1.45)
    for xa in (2.5, 4.92, 7.34):
        ax.annotate("", xy=(xa + 0.2, 2.45), xytext=(xa - 0.02, 2.45),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", color=SLATE, lw=1.6))
    ax.text(5.0, 0.65, "Governance Principle: Never hide low-confidence zones or re-identifiable households behind a single opaque score.",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F0F8", edgecolor=NAVY, lw=1.0))
    paths.append(save_figure(fig, output_dir / "ch04_fig01_uncertainty_privacy_pipeline.png"))

    # Figure 4.2: Bivariate Risk vs Uncertainty Triage Map (Example A)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    gdf = res_a["gdf"]
    gdf.plot(column="mean_risk", cmap="YlOrRd", ax=axes[0], edgecolor="white", lw=0.4, legend=True,
             legend_kwds={"label": "Mean Risk", "shrink": 0.78})
    axes[0].set_title("(a) Ensemble Mean Risk")
    axes[0].set_xlabel("Longitude (°)")
    axes[0].set_ylabel("Latitude (°)")

    gdf.plot(column="entropy_bits", cmap="PuBu", ax=axes[1], edgecolor="white", lw=0.4, legend=True,
             legend_kwds={"label": "Entropy (bits)", "shrink": 0.78})
    axes[1].set_title("(b) Predictive Entropy Hᵢ")
    axes[1].set_xlabel("Longitude (°)")

    cmap_t = {
        "High Risk / Confident (Act)": CRIMSON,
        "High Risk / Uncertain (Field QA)": AMBER,
        "Moderate / Low Risk (Monitor)": TEAL,
        "Suppressed (Privacy)": LIGHT_GRAY,
    }
    gdf.plot(color=gdf["triage"].map(cmap_t), ax=axes[2], edgecolor="white", lw=0.4)
    axes[2].set_title("(c) Privacy-Safe Governance Triage")
    axes[2].set_xlabel("Longitude (°)")
    handles = [mpatches.Patch(color=c, label=k) for k, c in cmap_t.items()]
    axes[2].legend(handles=handles, loc="lower left", fontsize=6.6)
    fig.suptitle("Chapter 4 — Example A: Privacy-Preserving Risk Surface & Uncertainty Triage", fontsize=12.2, fontweight="bold", color=NAVY, y=1.03)
    paths.append(save_figure(fig, output_dir / "ch04_fig02_bivariate_risk_uncertainty_triage.png"))

    # Figure 4.3: Spatial SHAP & DP Pareto Frontier (Example B)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    sm = res_b["shap_matrix"]
    feats = res_b["features"]
    archs = res_b["archetypes"]
    im = axes[0].imshow(sm, cmap="RdBu_r", vmin=-0.3, vmax=0.3, aspect="auto")
    axes[0].set_xticks(range(len(feats)))
    axes[0].set_xticklabels(feats, rotation=22, ha="right", fontsize=8.4)
    axes[0].set_yticks(range(len(archs)))
    axes[0].set_yticklabels(archs, fontsize=8.6)
    for i in range(sm.shape[0]):
        for j in range(sm.shape[1]):
            axes[0].text(j, i, f"{sm[i, j]:+.2f}", ha="center", va="center", fontsize=8.2,
                         color="white" if abs(sm[i, j]) > 0.16 else NAVY, fontweight="bold")
    fig.colorbar(im, ax=axes[0], label="SHAP Contribution (Δ Risk)")
    axes[0].set_title("(a) Local SHAP Contributions by Archetype")

    pdf = res_b["tables"]["pareto"]
    ax2 = axes[1].twinx()
    l1 = axes[1].plot(pdf["epsilon"], pdf["dp_mae_persons"], "o-", color=NAVY, lw=2.2, label="MAE Error (persons)")
    l2 = ax2.plot(pdf["epsilon"], pdf["relative_reid_risk_pct"], "s--", color=CRIMSON, lw=2.0, label="Relative Re-ID Risk (%)")
    axes[1].axvline(1.0, color=GREEN, ls=":", lw=1.8, label="Recommended ε = 1.0")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Differential Privacy Budget ε (log scale)")
    axes[1].set_ylabel("Mean Absolute Error (persons)", color=NAVY)
    ax2.set_ylabel("Relative Re-Identification Risk (%)", color=CRIMSON)
    axes[1].set_title("(b) Privacy–Utility Pareto Frontier")
    lines = l1 + l2
    axes[1].legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.0)
    axes[1].grid(True, alpha=0.4)
    fig.suptitle("Chapter 4 — Example B: Spatial SHAP Attribution & Differential Privacy Trade-Off", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch04_fig03_shap_drivers_dp_pareto.png"))
    return paths
