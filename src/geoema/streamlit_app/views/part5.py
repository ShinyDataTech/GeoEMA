"""Streamlit views for Part V (Chapters 15-17): Urban Resilience, Twins & Briefings."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from geoema import ch15_urban_growth, ch16_infrastructure_twins, ch17_webgis
from geoema.streamlit_app.components import (
    render_chapter_header,
    render_code_snippet,
    render_equations_expander,
    render_figure_gallery,
    render_gdf_folium,
    render_heatmap,
    render_metrics_row,
)


def render_ch15() -> None:
    render_chapter_header(ch15_urban_growth.CHAPTER_META)
    render_equations_expander(ch15_urban_growth.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: 2040 Sprawl & Encroachment", "Example B: CA-Logistic Growth Simulation"])
    with tab_a:
        c1, c2 = st.columns(2)
        growth = c1.slider("Projected 2025→2040 Growth (%)", 10.0, 40.0, 20.0, 2.0, key="ch15_gr")
        zf = c2.slider("Managed-Zoning Encroachment Factor", 0.1, 0.8, 0.25, 0.05, key="ch15_zf")
        res = ch15_urban_growth.run_example_a(horizon_growth_pct=growth, zoning_reduction_factor=zf)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            fig = px.line(res["tables"]["epochs"], x="year", y=["built_km2", "hazard_zone_km2"], markers=True, title="Historical Urban Footprint (2000–2025)")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.bar(res["tables"]["scenarios"], x="scenario", y=["hazard_encroach_km2", "new_agri_loss_km2"], barmode="group", title="2040 Zoning Trade-Offs (km²)")
            st.plotly_chart(fig, use_container_width=True)
        render_code_snippet("ch15_urban_growth", "a", f"horizon_growth_pct={growth}, zoning_reduction_factor={zf}")
    with tab_b:
        strict = st.slider("Floodplain Zoning Strictness", 0.0, 1.0, 0.8, 0.1, key="ch15_st")
        res = ch15_urban_growth.run_example_b(zoning_strictness=strict)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["bau_2040"], "BAU 2040 Simulated Urban Form", "YlOrRd", 0, 1)
        with c2:
            render_heatmap(res["mgd_2040"], "Managed Zoning 2040 Urban Form", "YlGn", 0, 1)
        render_code_snippet("ch15_urban_growth", "b", f"zoning_strictness={strict}")
    render_figure_gallery(15)


def render_ch16() -> None:
    render_chapter_header(ch16_infrastructure_twins.CHAPTER_META)
    render_equations_expander(ch16_infrastructure_twins.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: Corridor PCI & Flood-Stress Twin", "Example B: Network Redundancy & Budget"])
    with tab_a:
        c1, c2 = st.columns(2)
        fw = c1.slider("Flood Exposure Weight", 0.1, 0.7, 0.35, 0.05, key="ch16_fw")
        pw = c2.slider("Pavement Defect (PCI) Weight", 0.1, 0.7, 0.40, 0.05, key="ch16_pw")
        res = ch16_infrastructure_twins.run_example_a(flood_weight=fw, pci_weight=pw)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(res["tables"]["corridor"], x="seg_id", y="css", color="tier", title="Corridor Criticality Stress Score (0–100)")
            fig.add_hline(y=65.0, line_dash="dash", line_color="#B22222")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.dataframe(res["tables"]["corridor"], use_container_width=True)
        render_code_snippet("ch16_infrastructure_twins", "a", f"flood_weight={fw}, pci_weight={pw}")
    with tab_b:
        budget = st.slider("Annual Rehabilitation Budget ($M)", 4.0, 26.0, 10.0, 1.0, key="ch16_bud")
        res = ch16_infrastructure_twins.run_example_b(budget_m=budget)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Scatter(x=res["budgets"], y=res["gains"], mode="lines+markers", name="Risk Reduction"))
            fig.add_vline(x=budget, line_dash="dash", line_color="#B22222")
            fig.update_layout(title="Budget vs. Cumulative Risk Reduction", xaxis_title="Budget ($M)", yaxis_title="Risk Points Reduced")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.dataframe(res["tables"]["links"], use_container_width=True)
        render_code_snippet("ch16_infrastructure_twins", "b", f"budget_m={budget}")
    render_figure_gallery(16)


def render_ch17() -> None:
    render_chapter_header(ch17_webgis.CHAPTER_META)
    render_equations_expander(ch17_webgis.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: Executive Resilience Briefing", "Example B: Weight Sensitivity & Readiness"])
    with tab_a:
        c1, c2, c3, c4 = st.columns(4)
        wf = c1.slider("Flood Weight", 0.0, 1.0, 0.40, 0.05, key="ch17_wf")
        wh = c2.slider("Heat Weight", 0.0, 1.0, 0.30, 0.05, key="ch17_wh")
        we = c3.slider("Equity Weight", 0.0, 1.0, 0.30, 0.05, key="ch17_we")
        mu = c4.slider("Max Uncertainty", 0.15, 0.50, 0.50, 0.05, key="ch17_mu")
        res = ch17_webgis.run_example_a(w_flood=wf, w_heat=wh, w_equity=we, max_uncertainty=mu)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns([1.25, 0.95])
        with c1:
            render_gdf_folium(res["gdf"], "priority_score", ["cell_id", "flood_risk", "heat_risk", "svi_equity", "uncertainty", "priority_score"], key="ch17_map")
        with c2:
            st.markdown("**Top-5 Priority Zones (Filtered by Uncertainty)**")
            st.dataframe(res["tables"]["top5"], use_container_width=True)
        render_code_snippet("ch17_webgis", "a", f"w_flood={wf}, w_heat={wh}, w_equity={we}, max_uncertainty={mu}")
    with tab_b:
        n_mc = st.slider("Monte Carlo Dirichlet Draws", 100, 1000, 400, 100, key="ch17_mc")
        res = ch17_webgis.run_example_b(n_mc=n_mc)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            sdf = res["tables"]["stability"].head(10)
            fig = px.bar(sdf, x="top5_prob_pct", y="zone_id", orientation="h", color="robust_tier",
                         title=f"Top-5 Rank Stability ({n_mc} Policy Draws)")
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.bar(res["tables"]["adoption"], x="readiness_score", y="barrier", orientation="h",
                         title="Municipal GeoAI Adoption Readiness Scorecard")
            st.plotly_chart(fig, use_container_width=True)
        render_code_snippet("ch17_webgis", "b", f"n_mc={n_mc}")
    render_figure_gallery(17)
