"""Streamlit views for Part I (Chapters 1-5): Foundations & Responsible GeoAI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from geoema import (
    ch01_paradigms,
    ch02_stac_cog,
    ch03_dataset_foundation,
    ch04_xai_uncertainty_privacy,
    ch05_operational_pipelines,
)
from geoema.streamlit_app.components import (
    render_chapter_header,
    render_code_snippet,
    render_equations_expander,
    render_figure_gallery,
    render_gdf_folium,
    render_metrics_row,
)


def render_ch01() -> None:
    render_chapter_header(ch01_paradigms.CHAPTER_META)
    render_equations_expander(ch01_paradigms.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: Watershed Baseline Audit", "Example B: MAUP & LISA Hotspots"])
    with tab_a:
        c1, c2 = st.columns(2)
        grid_size = c1.slider("Analysis Grid Resolution (N×N)", 6, 16, 10, key="ch1_grid")
        cluster_str = c2.slider("Urban Clustering Strength", 0.4, 1.5, 1.0, 0.1, key="ch1_cluster")
        res = ch01_paradigms.run_example_a(grid_size=grid_size, cluster_strength=cluster_str)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        col_map, col_bar = st.columns([1.2, 1.0])
        with col_map:
            render_gdf_folium(res["gdf"], "built_frac", ["cell_id", "built_frac", "tree_frac", "spatial_lag"], key="ch1_map")
        with col_bar:
            lc = res["tables"]["land_cover"]
            fig = px.bar(lc, y="label", x="area_km2", orientation="h", color="label",
                         color_discrete_map={r["label"]: r["color"] for _, r in lc.iterrows()},
                         title="Watershed Land-Cover Area (km²)")
            fig.update_layout(showlegend=False, height=390)
            st.plotly_chart(fig, use_container_width=True)
        render_code_snippet("ch01_paradigms", "a", f"grid_size={grid_size}, cluster_strength={cluster_str}")
    with tab_b:
        alpha = st.slider("LISA Significance Threshold (α)", 0.01, 0.10, 0.05, 0.01, key="ch1_alpha")
        res = ch01_paradigms.run_example_b(alpha=alpha)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(res["tables"]["maup"], x="grid", y="morans_i", text="morans_i", title="MAUP Scale Sensitivity (Global Moran's I)")
            fig.update_layout(height=360)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown("**LISA Cluster Counts**")
            st.dataframe(pd.Series(res["lisa_counts"], name="cells"), use_container_width=True)
            st.markdown("**GeoAI Paradigm Triage Matrix**")
            st.dataframe(res["tables"]["triage"], use_container_width=True)
        render_code_snippet("ch01_paradigms", "b", f"alpha={alpha}")
    render_figure_gallery(1)


def render_ch02() -> None:
    render_chapter_header(ch02_stac_cog.CHAPTER_META)
    render_equations_expander(ch02_stac_cog.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: STAC-to-COG & Normalization", "Example B: Harmonization & Overture/OSM"])
    with tab_a:
        c1, c2, c3 = st.columns(3)
        p_low = c1.slider("Lower Percentile", 0.5, 5.0, 2.0, 0.5, key="ch2_pl")
        p_high = c2.slider("Upper Percentile", 95.0, 99.5, 98.0, 0.5, key="ch2_ph")
        tile_sz = c3.select_slider("COG Tile Size (px)", [256, 512, 1024], value=512, key="ch2_tile")
        res = ch02_stac_cog.run_example_a(p_low=p_low, p_high=p_high, tile_size=tile_sz)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=res["bands_raw"]["B08_NIR"].ravel(), name="Raw NIR DN", marker_color="#475569"))
            fig.update_layout(title="Raw Sentinel-2 B08 NIR (with cloud outliers)", height=340)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=res["norm_pct"]["B08_NIR"].ravel(), name="P2-P98 Norm", marker_color="#0E6BA8"))
            fig.update_layout(title="Normalized NIR [0, 1] (Sidecar Applied)", height=340)
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(res["tables"]["normalization"], use_container_width=True)
        render_code_snippet("ch02_stac_cog", "a", f"p_low={p_low}, p_high={p_high}, tile_size={tile_sz}")
    with tab_b:
        n_b = st.slider("Building Footprints to Audit", 400, 2400, 1200, 200, key="ch2_nb")
        res = ch02_stac_cog.run_example_b(n_buildings=n_b)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            df_sc = pd.DataFrame({"S2_NIR": res["s2_nir"], "L9_Raw": res["l9_nir_raw"], "L9_Harmonized": res["l9_nir_harm"]})
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_sc["S2_NIR"], y=df_sc["L9_Raw"], mode="markers", name="Raw L9", opacity=0.5))
            fig.add_trace(go.Scatter(x=df_sc["S2_NIR"], y=df_sc["L9_Harmonized"], mode="markers", name="Harmonized L9", opacity=0.6))
            fig.add_trace(go.Scatter(x=[0, 0.7], y=[0, 0.7], mode="lines", name="1:1 Line", line=dict(dash="dash", color="#1B365D")))
            fig.update_layout(title="Landsat-9 → Sentinel-2 NIR Harmonization", height=360)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown("**Overture Maps vs. OSM Conflation Table**")
            st.dataframe(res["tables"]["conflation"], use_container_width=True)
        render_code_snippet("ch02_stac_cog", "b", f"n_buildings={n_b}")
    render_figure_gallery(2)


def render_ch03() -> None:
    render_chapter_header(ch03_dataset_foundation.CHAPTER_META)
    render_equations_expander(ch03_dataset_foundation.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: Spatial Split & ECE Calibration", "Example B: Embeddings & LoRA Efficiency"])
    with tab_a:
        buf = st.slider("Spatial Buffer Distance (m)", 0, 1200, 500, 100, key="ch3_buf")
        res = ch03_dataset_foundation.run_example_a(buffer_m=float(buf))
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            ch = res["chips"]
            df_c = pd.DataFrame({"x_km": ch["x"] / 1000, "y_km": ch["y"] / 1000, "split": ch["spatial"]})
            fig = px.scatter(df_c, x="x_km", y="y_km", color="split", title=f"Buffered Spatial Blocking ({buf} m)")
            fig.update_layout(height=360)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            bb, ba = res["bins_before"], res["bins_after"]
            mb, ma = bb["bin_count"] > 0, ba["bin_count"] > 0
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal", line=dict(dash="dash", color="black")))
            fig.add_trace(go.Scatter(x=bb["bin_conf"][mb], y=bb["bin_acc"][mb], mode="lines+markers", name="Uncalibrated"))
            fig.add_trace(go.Scatter(x=ba["bin_conf"][ma], y=ba["bin_acc"][ma], mode="lines+markers", name="Temp-Scaled"))
            fig.update_layout(title="Reliability Diagram", xaxis_title="Confidence", yaxis_title="Accuracy", height=360)
            st.plotly_chart(fig, use_container_width=True)
        render_code_snippet("ch03_dataset_foundation", "a", f"buffer_m={buf}")
    with tab_b:
        rank = st.select_slider("LoRA Rank (r)", [2, 4, 8, 16, 32], value=8, key="ch3_r")
        res = ch03_dataset_foundation.run_example_b(lora_rank=rank)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            df_e = pd.DataFrame({"PC1": res["embedding_2d"][:, 0], "PC2": res["embedding_2d"][:, 1], "Class": res["labels"]})
            fig = px.scatter(df_e, x="PC1", y="PC2", color="Class", title="Foundation Embedding Space (PCA)")
            fig.update_layout(height=360)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.dataframe(res["tables"]["benchmark"], use_container_width=True)
        render_code_snippet("ch03_dataset_foundation", "b", f"lora_rank={rank}")
    render_figure_gallery(3)


def render_ch04() -> None:
    render_chapter_header(ch04_xai_uncertainty_privacy.CHAPTER_META)
    render_equations_expander(ch04_xai_uncertainty_privacy.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: Uncertainty & Privacy Triage", "Example B: Spatial SHAP & DP Pareto"])
    with tab_a:
        c1, c2, c3 = st.columns(3)
        k_min = c1.slider("k-Anonymity Min Count", 20, 150, 50, 10, key="ch4_k")
        eps = c2.slider("Laplace DP Budget (ε)", 0.2, 4.0, 1.0, 0.2, key="ch4_eps")
        eth = c3.slider("Entropy Field-QA Threshold", 0.4, 0.95, 0.78, 0.02, key="ch4_ent")
        res = ch04_xai_uncertainty_privacy.run_example_a(k_min=k_min, epsilon=eps, entropy_thresh=eth)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns([1.25, 0.85])
        with c1:
            render_gdf_folium(res["gdf"], "mean_risk", ["cell_id", "mean_risk", "entropy_bits", "triage"], key="ch4_map")
        with c2:
            st.dataframe(res["tables"]["triage"], use_container_width=True)
        render_code_snippet("ch04_xai_uncertainty_privacy", "a", f"k_min={k_min}, epsilon={eps}, entropy_thresh={eth}")
    with tab_b:
        res = ch04_xai_uncertainty_privacy.run_example_b()
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            fig = px.imshow(res["shap_matrix"], x=res["features"], y=res["archetypes"], color_continuous_scale="RdBu_r",
                            zmin=-0.3, zmax=0.3, text_auto=".2f", title="Local SHAP Contributions")
            fig.update_layout(height=360)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.line(res["tables"]["pareto"], x="epsilon", y=["dp_mae_persons", "relative_reid_risk_pct"],
                          markers=True, log_x=True, title="Privacy–Utility Pareto Frontier")
            fig.update_layout(height=360)
            st.plotly_chart(fig, use_container_width=True)
        render_code_snippet("ch04_xai_uncertainty_privacy", "b")
    render_figure_gallery(4)


def render_ch05() -> None:
    render_chapter_header(ch05_operational_pipelines.CHAPTER_META)
    render_equations_expander(ch05_operational_pipelines.CHAPTER_META)
    tab_a, tab_b = st.tabs(["Example A: YAML Batch & Checkpoints", "Example B: VRAM Profiler & Agent Audit"])
    with tab_a:
        c1, c2 = st.columns(2)
        fail_s = c1.slider("Simulated Failure Stage", 1, 5, 3, key="ch5_fail")
        chk = c2.checkbox("Enable Checkpoint / Resume", value=True, key="ch5_chk")
        res = ch05_operational_pipelines.run_example_a(fail_at_step=fail_s, enable_checkpoint=chk)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        st.dataframe(res["tables"]["pipeline"], use_container_width=True)
        render_code_snippet("ch05_operational_pipelines", "a", f"fail_at_step={fail_s}, enable_checkpoint={chk}")
    with tab_b:
        vram = st.slider("GPU VRAM Budget (GB)", 4.0, 32.0, 12.0, 2.0, key="ch5_vram")
        res = ch05_operational_pipelines.run_example_b(vram_budget_gb=vram)
        st.success(res["summary"])
        render_metrics_row(res["metrics"])
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(res["tables"]["vram_profile"], x="tile_size", y="peak_vram_gb", color="fits_budget",
                         title=f"Peak VRAM vs. Tile Size (Cap={vram:.0f} GB)")
            fig.add_hline(y=vram, line_dash="dash", line_color="#1B365D")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown("**GeoAgent / MCP Guardrail Audit Log**")
            st.dataframe(res["tables"]["agent_audit"], use_container_width=True)
        render_code_snippet("ch05_operational_pipelines", "b", f"vram_budget_gb={vram}")
    render_figure_gallery(5)
