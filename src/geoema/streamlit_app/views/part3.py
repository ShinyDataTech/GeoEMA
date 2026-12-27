"""Streamlit views for Part III (Chapters 9-11): Natural Hazards & Disaster Response."""

from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from geoema import ch09_flood_sar, ch10_wildfire, ch11_seismic_landslide
from geoema.streamlit_app.components import (
    render_chapter_header,
    render_code_snippet,
    render_equations_expander,
    render_figure_gallery,
    render_gdf_folium,
    render_heatmap,
    render_metrics_row,
)


def render_ch09() -> None:
    render_chapter_header(ch09_flood_sar.CHAPTER_META)
    render_equations_expander(ch09_flood_sar.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: SAR Flood & Look-Alikes", "Example B: HAND Depth & Exposure"])
    with tab_a:
        c1, c2, c3 = st.columns(3)
        diff_t = c1.slider("Δσ⁰ Threshold (dB)", -6.0, -1.0, -3.0, 0.5, key="ch9_diff")
        post_t = c2.slider("Post-Flood Ceiling (dB)", -20.0, -11.0, -15.0, 0.5, key="ch9_post")
        slope_t = c3.slider("Slope Mask (°)", 2.0, 15.0, 5.0, 1.0, key="ch9_slp")
        res = ch09_flood_sar.run_example_a(diff_thresh_db=diff_t, post_thresh_db=post_t, slope_mask_deg=slope_t)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["diff_db"], "Backscatter Change Δσ⁰ (dB)", "RdBu_r", -12, 6)
        with c2:
            render_heatmap(res["clean_flood"].astype(int), "Refined Flood Mask (Look-Alikes Removed)", "Blues", 0, 1)
        render_code_snippet("ch09_flood_sar", "a", f"diff_thresh_db={diff_t}, post_thresh_db={post_t}, slope_mask_deg={slope_t}")
    with tab_b:
        crest = st.slider("River Crest Height Above Drainage (m)", 0.5, 6.0, 3.2, 0.2, key="ch9_crest")
        res = ch09_flood_sar.run_example_b(crest_height_m=crest)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["depth_m"], "HAND Inundation Depth (m)", "Blues", 0, 5.0)
        with c2:
            st.markdown("**Exposed Assets by Facility Type & Severity**")
            st.dataframe(res["tables"]["exposure_by_type"], use_container_width=True)
        render_code_snippet("ch09_flood_sar", "b", f"crest_height_m={crest}")
    render_figure_gallery(9)


def render_ch10() -> None:
    render_chapter_header(ch10_wildfire.CHAPTER_META)
    render_equations_expander(ch10_wildfire.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: dNBR Burn Severity & Erosion", "Example B: Spread Rate & Recovery"])
    with tab_a:
        slp = st.slider("Debris-Flow Slope Threshold (°)", 10.0, 35.0, 20.0, 2.0, key="ch10_slp")
        res = ch10_wildfire.run_example_a(slope_risk_deg=slp)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["dnbr"], "Differenced NBR (dNBR × 1000)", "Inferno_r", -50, 800)
        with c2:
            render_heatmap(res["erosion_risk"].astype(int), f"Priority Erosion Risk (Slope ≥ {slp:.0f}°)", "Reds", 0, 1)
        st.dataframe(res["tables"]["severity"], use_container_width=True)
        render_code_snippet("ch10_wildfire", "a", f"slope_risk_deg={slp}")
    with tab_b:
        c1, c2 = st.columns(2)
        wind = c1.slider("Wind Speed (m/s)", 0.0, 25.0, 12.0, 1.0, key="ch10_wind")
        slp_b = c2.slider("Terrain Slope (°)", 0.0, 40.0, 22.0, 2.0, key="ch10_slpb")
        res = ch10_wildfire.run_example_b(wind_ms=wind, slope_deg=slp_b)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=res["years"], y=res["rec_low"], mode="lines+markers", name="Low Severity"))
        fig.add_trace(go.Scatter(x=res["years"], y=res["rec_mod"], mode="lines+markers", name="Moderate Severity"))
        fig.add_trace(go.Scatter(x=res["years"], y=res["rec_high"], mode="lines+markers", name="High Severity"))
        fig.add_hline(y=res["baseline"], line_dash="dash", annotation_text="Pre-Fire Baseline")
        fig.update_layout(title="5-Year Post-Fire NDVI Recovery Trajectory", height=370)
        st.plotly_chart(fig, use_container_width=True)
        render_code_snippet("ch10_wildfire", "b", f"wind_ms={wind}, slope_deg={slp_b}")
    render_figure_gallery(10)


def render_ch11() -> None:
    render_chapter_header(ch11_seismic_landslide.CHAPTER_META)
    render_equations_expander(ch11_seismic_landslide.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: EMS98 Damage & Blocked Roads", "Example B: Landslide & InSAR Fusion"])
    with tab_a:
        buf = st.slider("Debris Blockage Buffer (m)", 5.0, 40.0, 18.0, 2.0, key="ch11_buf")
        res = ch11_seismic_landslide.run_example_a(debris_buffer_m=buf)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns([1.25, 0.85])
        with c1:
            render_gdf_folium(res["bldgs"], "damage_prob", ["bldg_id", "damage_prob", "ems98_tier", "confidence"], zoom=14, key="ch11_map")
        with c2:
            st.dataframe(res["tables"]["tiers"], use_container_width=True)
            st.dataframe(res["tables"]["roads"], use_container_width=True)
        render_code_snippet("ch11_seismic_landslide", "a", f"debris_buffer_m={buf}")
    with tab_b:
        pga = st.slider("Peak Ground Acceleration (g)", 0.10, 0.90, 0.45, 0.05, key="ch11_pga")
        res = ch11_seismic_landslide.run_example_b(pga_g=pga)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["susc"], "Landslide Susceptibility Probability", "YlOrRd", 0, 1)
        with c2:
            render_heatmap(res["insar_mm"], "InSAR LOS Displacement (mm/yr)", "RdBu", -30, 10)
        render_code_snippet("ch11_seismic_landslide", "b", f"pga_g={pga}")
    render_figure_gallery(11)
