"""Chapter 16: Critical Infrastructure, Mobility & 3D Digital Twins."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Polygon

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
    "chapter": 16,
    "part": 5,
    "title": "Critical Infrastructure, Mobility & 3D Digital Twins",
    "slug": "ch16_infrastructure_twins",
    "opengeos_tools": ["leafmap", "anymap", "geoai", "whitebox-python", "MapLibre/Cesium"],
    "example_a_name": "Corridor Asset Extraction & Flood-Stress Twin",
    "example_b_name": "Network Betweenness Redundancy & Maintenance Budget Optimization",
    "equations_latex": [
        r"\operatorname{CSS}_i = 100\left(0.40\left(1 - \frac{\operatorname{PCI}_i}{100}\right) + 0.35\, F_i + 0.25\,\frac{\operatorname{ADT}_i}{\max(\operatorname{ADT})}\right)",
        r"C_B(v) = \sum_{s \ne v \ne t} \frac{\sigma_{st}(v)}{\sigma_{st}}",
        r"\max_{\mathbf{x}\in\{0,1\}^m} \sum_{i=1}^{m} x_i \Delta R_i \quad \text{s.t.} \quad \sum_{i=1}^{m} c_i x_i \le B",
    ],
}


def run_example_a(
    flood_weight: float = 0.35,
    pci_weight: float = 0.40,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: 12-segment arterial corridor PCI defect & flood-stress digital twin."""
    rng = make_rng(seed)
    n_seg = 12
    lons = np.linspace(-122.36, -122.24, n_seg + 1)
    lats = 47.54 + 0.008 * np.sin(np.linspace(0, 2.2 * np.pi, n_seg + 1))
    lines = [LineString([(lons[i], lats[i]), (lons[i + 1], lats[i + 1])]) for i in range(n_seg)]
    pci = np.array([82, 74, 65, 42, 34, 48, 71, 63, 39, 44, 78, 86], dtype=float)
    adt = np.array([18500, 22400, 26000, 31500, 34000, 28900, 21000, 23200, 29800, 27500, 19600, 16200], dtype=float)
    elev_m = np.array([24, 21, 18, 9, 7, 11, 19, 17, 10, 12, 20, 25], dtype=float)
    flood_poly = Polygon([(-122.33, 47.52), (-122.30, 47.52), (-122.30, 47.56), (-122.33, 47.56)])
    flood_flag = np.array([1 if ln.intersects(flood_poly) or i in (8, 9) else 0 for i, ln in enumerate(lines)], dtype=float)

    adt_weight = max(1.0 - flood_weight - pci_weight, 0.05)
    wt_sum = flood_weight + pci_weight + adt_weight
    css = 100.0 * (
        (pci_weight / wt_sum) * (1.0 - pci / 100.0)
        + (flood_weight / wt_sum) * flood_flag
        + (adt_weight / wt_sum) * (adt / adt.max())
    )
    tier = np.where(css >= 65.0, "Critical (Immediate)", np.where(css >= 40.0, "Elevated (Monitor)", "Normal"))

    gdf = gpd.GeoDataFrame(
        {
            "seg_id": [f"SEG-{i+1:02d}" for i in range(n_seg)],
            "pci": pci.astype(int),
            "adt": adt.astype(int),
            "elev_m": elev_m,
            "flood_exposed": flood_flag.astype(bool),
            "css": np.round(css, 1),
            "tier": tier,
        },
        geometry=lines,
        crs="EPSG:4326",
    )
    metrics = {
        "segments_total": n_seg,
        "flood_exposed_segments": int(flood_flag.sum()),
        "critical_segments": int((tier == "Critical (Immediate)").sum()),
        "mean_pci": round(float(pci.mean()), 1),
        "max_css": round(float(css.max()), 1),
        "affected_daily_vehicles": int(adt[flood_flag == 1].sum()),
    }
    summary = (
        f"Corridor stress test flagged {metrics['flood_exposed_segments']}/{n_seg} flood-exposed segments "
        f"and {metrics['critical_segments']} Critical assets (peak CSS={metrics['max_css']:.1f}/100, "
        f"{metrics['affected_daily_vehicles']:,} ADT impacted)."
    )
    return {"metrics": metrics, "tables": {"corridor": gdf.drop(columns="geometry")}, "gdf": gdf, "summary": summary}


def run_example_b(
    budget_m: float = 10.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Graph betweenness redundancy & knapsack budget rehabilitation schedule."""
    G = nx.Graph()
    edges = [
        ("A", "B", 2.4), ("B", "C", 2.1), ("C", "D", 2.8), ("D", "E", 2.0),
        ("A", "F", 3.2), ("F", "G", 2.5), ("G", "H", 2.3), ("H", "E", 3.0),
        ("B", "F", 1.9), ("C", "G", 1.7), ("D", "H", 2.1), ("B", "G", 3.1),
    ]
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)
    base_len = nx.shortest_path_length(G, "A", "E", weight="weight")
    eb = nx.edge_betweenness_centrality(G, weight="weight")
    # Compute detour penalty if each link fails
    detour_rows = []
    for u, v, w in edges:
        H = G.copy()
        H.remove_edge(u, v)
        new_len = nx.shortest_path_length(H, "A", "E", weight="weight") if nx.has_path(H, "A", "E") else 99.0
        penalty_pct = 100.0 * (new_len - base_len) / base_len
        eb_val = eb.get((u, v), eb.get((v, u), 0.0))
        cost = round(1.8 + 0.65 * w, 2)
        risk_red = round(12.0 + 42.0 * eb_val + 1.4 * penalty_pct, 1)
        detour_rows.append(
            {
                "link": f"{u}-{v}",
                "length_km": w,
                "betweenness": round(eb_val, 3),
                "detour_penalty_pct": round(penalty_pct, 1),
                "cost_m": cost,
                "risk_reduction": risk_red,
                "ratio": round(risk_red / cost, 2),
            }
        )
    link_df = pd.DataFrame(detour_rows).sort_values("ratio", ascending=False).reset_index(drop=True)
    # Greedy value/cost selection under budget
    spent = 0.0
    selected = []
    for _, r in link_df.iterrows():
        if spent + r["cost_m"] <= budget_m:
            selected.append(True)
            spent += r["cost_m"]
        else:
            selected.append(False)
    link_df["selected"] = selected

    # Budget sweep curve
    budgets = np.linspace(4.0, 26.0, 12)
    gains = []
    for b in budgets:
        s_tmp, g_tmp = 0.0, 0.0
        for _, r in link_df.iterrows():
            if s_tmp + r["cost_m"] <= b:
                s_tmp += r["cost_m"]
                g_tmp += r["risk_reduction"]
        gains.append(round(g_tmp, 1))

    metrics = {
        "budget_m": float(budget_m),
        "budget_used_m": round(spent, 2),
        "links_funded": int(sum(selected)),
        "total_links": len(link_df),
        "risk_reduction_total": round(float(link_df.loc[link_df["selected"], "risk_reduction"].sum()), 1),
        "top_critical_link": str(link_df.sort_values("betweenness", ascending=False).iloc[0]["link"]),
        "max_detour_pct": round(float(link_df["detour_penalty_pct"].max()), 1),
    }
    summary = (
        f"Betweenness identified link '{metrics['top_critical_link']}' as the key corridor spine "
        f"(max detour penalty={metrics['max_detour_pct']:.1f}%). A ${budget_m:.1f}M budget funds "
        f"{metrics['links_funded']}/{len(link_df)} upgrades (${spent:.2f}M used, {metrics['risk_reduction_total']:.1f} risk pts reduced)."
    )
    return {
        "metrics": metrics,
        "tables": {"links": link_df},
        "graph": G,
        "budgets": budgets,
        "gains": gains,
        "summary": summary,
    }


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 16.1: Corridor 3D Digital Twin Architecture
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.1)
    ax.axis("off")
    ax.text(5.0, 3.78, "Infrastructure Corridor & 3D Digital Twin Stress-Testing Stack", ha="center", fontsize=12.5, fontweight="bold", color=NAVY)
    boxes = [
        (0.3, 1.15, 2.1, 2.0, "#E8F0F8", NAVY, "MTLS LiDAR &\nCorridor Imagery", "laspy / whitebox\nRoad surface cracks\nOverhead clearance"),
        (2.75, 1.15, 2.1, 2.0, "#E3F2FD", TEAL, "Asset Condition\n& PCI Scoring", "Pavement PCI (0–100)\nADT traffic volume\nBridge / culvert IDs"),
        (5.20, 1.15, 2.1, 2.0, "#FDECEC", CRIMSON, "Multi-Hazard\nStress Overlay", "SAR flood depth\nSeismic debris buffer\nLink detour penalty"),
        (7.65, 1.15, 2.1, 2.0, "#E8F5E9", GREEN, "3D WebGIS Twin\n& Capital Plan", "MapLibre / Cesium / PyDeck\nBudget optimization\nMaintenance schedule"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1", facecolor=fc, edgecolor=ec, lw=1.7))
        ax.text(x + w / 2, y + h - 0.48, title, ha="center", va="center", fontsize=9.0, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.72, body, ha="center", va="center", fontsize=7.8, color="#1E293B", linespacing=1.42)
    for xa in (2.45, 4.90, 7.35):
        ax.annotate("", xy=(xa + 0.25, 2.15), xytext=(xa - 0.02, 2.15), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", color=SLATE, lw=1.6))
    ax.text(5.0, 0.50, "Digital twins transform static asset inventories into living stress-test platforms for capital planning.", ha="center", fontsize=8.4, fontweight="bold", color=NAVY)
    paths.append(save_figure(fig, output_dir / "ch16_fig01_digital_twin_architecture.png"))

    # Figure 16.2: Corridor PCI & Flood-Stress Ranking (Example A)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
    gdf = res_a["gdf"]
    tcol = {"Normal": GREEN, "Elevated (Monitor)": AMBER, "Critical (Immediate)": CRIMSON}
    axes[0].bar(gdf["seg_id"], gdf["css"], color=[tcol[t] for t in gdf["tier"]], edgecolor="white")
    axes[0].axhline(65.0, color=CRIMSON, ls="--", lw=1.4, label="Critical Threshold (65)")
    axes[0].set_title("(a) Corridor Criticality Stress Score (CSS)")
    axes[0].set_ylabel("Stress Score (0–100)")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].legend(fontsize=8.0)
    axes[0].grid(axis="y", alpha=0.45)

    sc = axes[1].scatter(gdf["pci"], gdf["css"], s=gdf["adt"] / 180.0, c=gdf["flood_exposed"].astype(int), cmap="coolwarm", edgecolor=NAVY, lw=0.7, alpha=0.9)
    for _, r in gdf.iterrows():
        if r["css"] >= 60:
            axes[1].text(r["pci"] + 1.2, r["css"] + 1.2, r["seg_id"], fontsize=7.2, color=NAVY)
    axes[1].set_title("(b) PCI vs. Stress (Size=ADT, Red=Flood)")
    axes[1].set_xlabel("Pavement Condition Index (PCI, 0–100)")
    axes[1].set_ylabel("Criticality Stress Score (CSS)")
    axes[1].grid(True, alpha=0.45)
    fig.suptitle("Chapter 16 — Example A: Arterial Corridor Asset Condition & Flood-Stress Twin", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch16_fig02_corridor_pci_flood_stress.png"))

    # Figure 16.3: Network Graph & Budget Pareto Curve (Example B)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    G = res_b["graph"]
    pos = {"A": (0, 1), "B": (1, 1.1), "C": (2, 1.05), "D": (3, 1.0), "E": (4, 1.0), "F": (0.8, 0), "G": (2.0, -0.05), "H": (3.1, 0.02)}
    ldf = res_b["tables"]["links"].set_index("link")
    ecol = []
    ew = []
    for u, v in G.edges():
        key = f"{u}-{v}" if f"{u}-{v}" in ldf.index else f"{v}-{u}"
        ecol.append(GREEN if ldf.loc[key, "selected"] else SLATE)
        ew.append(2.0 + 6.0 * ldf.loc[key, "betweenness"])
    nx.draw_networkx(G, pos, ax=axes[0], node_color=NAVY, font_color="white", node_size=460, edge_color=ecol, width=ew, font_weight="bold")
    axes[0].set_title(f"(a) Corridor Graph (Green = Funded, ${res_b['metrics']['budget_m']:.0f}M)")
    axes[0].axis("off")

    axes[1].plot(res_b["budgets"], res_b["gains"], "o-", color=TEAL, lw=2.3, label="Cumulative Risk Reduction")
    axes[1].axvline(res_b["metrics"]["budget_m"], color=CRIMSON, ls="--", lw=1.6, label=f"Budget = ${res_b['metrics']['budget_m']:.0f}M")
    axes[1].scatter([res_b["metrics"]["budget_m"]], [res_b["metrics"]["risk_reduction_total"]], s=120, color=AMBER, edgecolor=NAVY, zorder=5)
    axes[1].set_title("(b) Rehabilitation Budget vs. Risk Reduction")
    axes[1].set_xlabel("Annual Capital Budget ($ Millions)")
    axes[1].set_ylabel("Total Network Risk Reduction (pts)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.45)
    fig.suptitle("Chapter 16 — Example B: Network Redundancy & Budget-Constrained Rehabilitation", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch16_fig03_network_detour_budget_pareto.png"))
    return paths
