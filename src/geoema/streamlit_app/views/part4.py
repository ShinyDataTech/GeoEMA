"""Streamlit views for Part IV (Chapters 12-14): Public Health & Equity."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from geoema import ch12_air_heat_epi, ch13_vector_disease, ch14_built_env_equity
from geoema.streamlit_app.components import (
    render_chapter_header,
    render_code_snippet,
    render_equations_expander,
    render_figure_gallery,
    render_gdf_folium,
    render_heatmap,
    render_metrics_row,
)


def render_ch12() -> None:
    render_chapter_header(ch12_air_heat_epi.CHAPTER_META)
    render_equations_expander(ch12_air_heat_epi.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: SUHI & Cooling-Center Gaps", "Example B: PM2.5 Downscaling"])
    with tab_a:
        c1, c2 = st.columns(2)
        hot_c = c1.slider("SUHI Hotspot Threshold (°C)", 1.5, 6.0, 3.5, 0.25, key="ch12_hot")
        rad_km = c2.slider("Cooling-Center Buffer (km)", 0.5, 2.5, 1.0, 0.25, key="ch12_rad")
        res = ch12_air_heat_epi.run_example_a(suhi_hotspot_c=hot_c, service_radius_km=rad_km)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["suhi_c"], "Surface Urban Heat Island (°C)", "Inferno", -2, 9)
        with c2:
            render_heatmap(res["gap_mask"].astype(int), "Underserved Hotspot Gaps", "Reds", 0, 1)
        render_code_snippet("ch12_air_heat_epi", "a", f"suhi_hotspot_c={hot_c}, service_radius_km={rad_km}")
    with tab_b:
        n_m = st.slider("Ground Monitoring Stations", 10, 45, 24, 2, key="ch12_nm")
        res = ch12_air_heat_epi.run_example_b(n_monitors=n_m)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["pred_pm25"], "Hybrid LUR+IDW PM2.5 (µg/m³)", "YlOrRd", 5, 26)
        with c2:
            st.dataframe(res["tables"]["coefficients"], use_container_width=True)
        render_code_snippet("ch12_air_heat_epi", "b", f"n_monitors={n_m}")
    render_figure_gallery(12)


def render_ch13() -> None:
    render_chapter_header(ch13_vector_disease.CHAPTER_META)
    render_equations_expander(ch13_vector_disease.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: Vector Receptivity Surface", "Example B: EB Smoothing & Rainfall Lags"])
    with tab_a:
        c1, c2 = st.columns(2)
        thr = c1.slider("Priority Trapping Threshold (VRI)", 0.45, 0.85, 0.65, 0.05, key="ch13_thr")
        ww = c2.slider("Standing-Water Weight", 0.2, 0.7, 0.45, 0.05, key="ch13_ww")
        res = ch13_vector_disease.run_example_a(vri_thresh=thr, w_water=ww)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["vri"], "Composite Vector Receptivity Index", "YlOrRd", 0.1, 0.95)
        with c2:
            render_heatmap(res["priority"].astype(int), "Priority Larval Surveillance Zones", "Reds", 0, 1)
        render_code_snippet("ch13_vector_disease", "a", f"vri_thresh={thr}, w_water={ww}")
    with tab_b:
        alpha = st.slider("LISA Significance α", 0.01, 0.10, 0.05, 0.01, key="ch13_alpha")
        res = ch13_vector_disease.run_example_b(alpha=alpha)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            render_gdf_folium(res["gdf"], "eb_per_1k", ["cell_id", "population", "raw_per_1k", "eb_per_1k", "lisa_cluster"], key="ch13_map")
        with c2:
            fig = px.line(res["tables"]["lags"], x="lag_weeks", y="relative_risk", markers=True, title="Distributed-Lag Rainfall Risk")
            fig.add_hline(y=1.0, line_dash="dash")
            st.plotly_chart(fig, use_container_width=True)
        render_code_snippet("ch13_vector_disease", "b", f"alpha={alpha}")
    render_figure_gallery(13)


def render_ch14() -> None:
    render_chapter_header(ch14_built_env_equity.CHAPTER_META)
    render_equations_expander(ch14_built_env_equity.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: Greenspace Equity Audit", "Example B: Walkability & 2SFCA Clinic Access"])
    with tab_a:
        who = st.slider("WHO Greenspace Target (m²/person)", 5.0, 15.0, 9.0, 0.5, key="ch14_who")
        res = ch14_built_env_equity.run_example_a(who_target_m2=who)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns([1.25, 0.95])
        with c1:
            render_gdf_folium(res["gdf"], "priority_score", ["cell_id", "green_m2_cap", "svi", "priority_score", "quintile"], key="ch14_map")
        with c2:
            fig = px.bar(res["tables"]["quintiles"], x="quintile", y="green_m2_cap", title="Mean Greenspace by Equity Quintile")
            fig.add_hline(y=who, line_dash="dash", line_color="#1B365D")
            st.plotly_chart(fig, use_container_width=True)
        render_code_snippet("ch14_built_env_equity", "a", f"who_target_m2={who}")
    with tab_b:
        catch = st.slider("Clinic Catchment Radius (km)", 1.0, 4.0, 2.0, 0.25, key="ch14_catch")
        res = ch14_built_env_equity.run_example_b(catchment_km=catch)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(res["df"], x="walkability", y="access_2sfca", size="population", color="gvi",
                             title="Walkability vs. 2SFCA Clinic Access")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Equality", line=dict(dash="dash", color="black")))
            fig.add_trace(go.Scatter(x=res["lx"], y=res["ly"], mode="lines", name="Lorenz Curve"))
            fig.update_layout(title=f"Lorenz Curve (Gini = {res['metrics']['gini_clinic_access']:.3f})")
            st.plotly_chart(fig, use_container_width=True)
        render_code_snippet("ch14_built_env_equity", "b", f"catchment_km={catch}")
    render_figure_gallery(14)
