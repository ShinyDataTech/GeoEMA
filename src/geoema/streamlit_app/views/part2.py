"""Streamlit views for Part II (Chapters 6-8): Environmental Monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from geoema import ch06_lulc_change, ch07_hydrology_coastal, ch08_biodiversity_carbon
from geoema.streamlit_app.components import (
    render_chapter_header,
    render_code_snippet,
    render_equations_expander,
    render_figure_gallery,
    render_heatmap,
    render_metrics_row,
)


def render_ch06() -> None:
    render_chapter_header(ch06_lulc_change.CHAPTER_META)
    render_equations_expander(ch06_lulc_change.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: Bi-Temporal Deforestation", "Example B: Cloud Gap-Fill & Breakpoint"])
    with tab_a:
        c1, c2 = st.columns(2)
        thr = c1.slider("ΔNDVI Disturbance Threshold", -0.45, -0.10, -0.25, 0.02, key="ch6_thr")
        min_px = c2.slider("Minimum Patch Size (pixels)", 2, 30, 8, 2, key="ch6_minpx")
        res = ch06_lulc_change.run_example_a(dndvi_thresh=thr, min_patch_px=min_px)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["dndvi"], "ΔNDVI (2025 − 2020)", "RdYlGn", -0.6, 0.25)
        with c2:
            render_heatmap(res["clean_loss"].astype(int), "Filtered Disturbance Parcels", "Reds", 0, 1)
        st.dataframe(res["tables"]["patches"], use_container_width=True)
        render_code_snippet("ch06_lulc_change", "a", f"dndvi_thresh={thr}, min_patch_px={min_px}")
    with tab_b:
        gap = st.slider("Cloud Gap Percentage (%)", 10.0, 65.0, 35.0, 5.0, key="ch6_gap")
        res = ch06_lulc_change.run_example_b(cloud_gap_pct=gap)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=res["t"], y=res["true_ndvi"], mode="lines", name="True NDVI"))
        fig.add_trace(go.Scatter(x=res["t"], y=res["harmonic_pred"], mode="lines", name="Harmonic Baseline", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=res["t"], y=res["interp"], mode="lines", name="Gap-Filled Series"))
        fig.update_layout(title="Cloud-Masked Time Series & Breakpoint Detection", height=390)
        st.plotly_chart(fig, use_container_width=True)
        render_code_snippet("ch06_lulc_change", "b", f"cloud_gap_pct={gap}")
    render_figure_gallery(6)


def render_ch07() -> None:
    render_chapter_header(ch07_hydrology_coastal.CHAPTER_META)
    render_equations_expander(ch07_hydrology_coastal.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: Estuarine HAB & Water Mask", "Example B: Hyperspectral Unmixing & Retreat"])
    with tab_a:
        c1, c2 = st.columns(2)
        ndci_t = c1.slider("NDCI Algal Bloom Threshold", 0.05, 0.35, 0.15, 0.02, key="ch7_ndci")
        mndwi_t = c2.slider("MNDWI Water Threshold", -0.10, 0.30, 0.05, 0.02, key="ch7_mndwi")
        res = ch07_hydrology_coastal.run_example_a(ndci_thresh=ndci_t, mndwi_thresh=mndwi_t)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["mndwi"], "MNDWI Open-Water Index", "RdBu", -0.8, 0.8)
        with c2:
            render_heatmap(np.where(res["bloom_mask"], 2, np.where(res["water_mask"], 1, 0)), "Land / Water / HAB Plume", "Turbo", 0, 2)
        render_code_snippet("ch07_hydrology_coastal", "a", f"ndci_thresh={ndci_t}, mndwi_thresh={mndwi_t}")
    with tab_b:
        res = ch07_hydrology_coastal.run_example_b()
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            for name, spec in res["endmembers"].items():
                fig.add_trace(go.Scatter(x=res["wl"], y=spec, mode="lines", name=name))
            fig.add_trace(go.Scatter(x=res["wl"], y=res["obs_spec"], mode="markers", name="Mixed Pixel"))
            fig.update_layout(title="Hyperspectral Endmembers (400–900 nm)", height=360)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.bar(res["transect_df"], x="transect", y="lrr_m_yr", color="status", title="20-Year Shoreline Retreat Rate (m/yr)")
            fig.update_layout(height=360)
            st.plotly_chart(fig, use_container_width=True)
        render_code_snippet("ch07_hydrology_coastal", "b")
    render_figure_gallery(7)


def render_ch08() -> None:
    render_chapter_header(ch08_biodiversity_carbon.CHAPTER_META)
    render_equations_expander(ch08_biodiversity_carbon.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: LiDAR CHM & Carbon Inventory", "Example B: FHD & Habitat Suitability"])
    with tab_a:
        c1, c2 = st.columns(2)
        a_coef = c1.slider("Allometric Coefficient (a)", 0.5, 1.5, 0.92, 0.04, key="ch8_a")
        b_coef = c2.slider("Allometric Exponent (b)", 1.2, 2.0, 1.62, 0.04, key="ch8_b")
        res = ch08_biodiversity_carbon.run_example_a(allom_a=a_coef, allom_b=b_coef)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["chm"], "Canopy Height Model (m)", "YlGn", 0, 40)
        with c2:
            fig = px.histogram(x=res["det_h"], nbins=16, title="Detected Crown Height Distribution (m)")
            fig.update_layout(height=390)
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(res["tables"]["height_classes"], use_container_width=True)
        render_code_snippet("ch08_biodiversity_carbon", "a", f"allom_a={a_coef}, allom_b={b_coef}")
    with tab_b:
        res = ch08_biodiversity_carbon.run_example_b()
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            render_heatmap(res["fhd_grid"], "Foliage Height Diversity (H')", "Viridis")
        with c2:
            render_heatmap(res["hsi_grid"], "Habitat Suitability Index (HSI)", "YlGn", 0.3, 0.95)
        st.dataframe(res["tables"]["plots"], use_container_width=True)
        render_code_snippet("ch08_biodiversity_carbon", "b")
    render_figure_gallery(8)
