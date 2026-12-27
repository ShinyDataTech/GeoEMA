"""Reusable UI helpers for the bundled GeoEMA Streamlit workbench."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import folium
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from geoema import get_chapter_module

DEFAULT_FIG_DIRS = [
    Path.cwd() / "Book Manuscript" / "figures",
    Path.cwd() / "figures",
    Path.home() / ".geoema" / "figures",
]


def _find_chapter_figures(chapter_num: int) -> list[Path]:
    pattern = f"ch{chapter_num:02d}_fig*.png"
    for d in DEFAULT_FIG_DIRS:
        if d.exists():
            figs = sorted(d.glob(pattern))
            if figs:
                return figs
    return []


def render_chapter_header(meta: dict[str, Any]) -> None:
    st.markdown(
        f"""
        <div style="background:linear-gradient(90deg,#1B365D 0%,#0E6BA8 100%);padding:18px 22px;border-radius:10px;margin-bottom:14px;">
          <div style="color:#BAE6FD;font-size:0.82rem;font-weight:600;letter-spacing:0.06em;text-transform:uppercase;">
            GeoEMA &bull; Part {meta['part']} &bull; Chapter {meta['chapter']} &bull; OpenGeos Stack: {', '.join(meta['opengeos_tools'][:5])}
          </div>
          <h2 style="color:white;margin:4px 0 6px 0;font-size:1.55rem;">{meta['title']}</h2>
          <div style="color:#E0F2FE;font-size:0.9rem;">
            <b>Example A:</b> {meta['example_a_name']} &nbsp;|&nbsp; <b>Example B:</b> {meta['example_b_name']}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics_row(metrics: dict[str, Any], max_cols: int = 4) -> None:
    items = list(metrics.items())
    for start in range(0, len(items), max_cols):
        chunk = items[start : start + max_cols]
        cols = st.columns(len(chunk))
        for col, (k, v) in zip(cols, chunk):
            label = k.replace("_", " ").title()
            val = f"{v:,}" if isinstance(v, int) else (f"{v:.3f}" if isinstance(v, float) else str(v))
            col.metric(label=label, value=val)


def render_equations_expander(meta: dict[str, Any]) -> None:
    with st.expander("Core LaTeX Equations (aligned with book manuscript)", expanded=False):
        for eq in meta.get("equations_latex", []):
            st.latex(eq)


def render_code_snippet(module_name: str, example: str = "a", kwargs_str: str = "") -> None:
    fn = "run_example_a" if example == "a" else "run_example_b"
    code = (
        f"from geoema import {module_name}\n\n"
        f"res = {module_name}.{fn}({kwargs_str})\n"
        f"print(res['summary'])\n"
        f"print(res['metrics'])\n"
    )
    with st.expander("Reproduce in Python (`GeoEMA` / `geoema`)", expanded=False):
        st.code(code, language="python")


def render_figure_gallery(chapter_num: int) -> None:
    figs = _find_chapter_figures(chapter_num)
    with st.expander(f"Book Figures for Chapter {chapter_num} ({len(figs) or 3} high-res PNGs)", expanded=False):
        if not figs:
            st.info(
                f"Pre-generated figures were not found locally. Generate Chapter {chapter_num} figures "
                "into `~/.geoema/figures/` on demand below:"
            )
            if st.button(f"Generate Chapter {chapter_num} Figures", key=f"gen_figs_ch{chapter_num}"):
                out_dir = Path.home() / ".geoema" / "figures"
                figs = get_chapter_module(chapter_num).generate_figures(out_dir)
                st.success(f"Generated {len(figs)} figures in `{out_dir}`.")
        for fp in figs:
            st.image(str(fp), caption=fp.stem, use_container_width=True)


def render_gdf_folium(
    gdf: Any,
    value_col: str,
    popup_cols: list[str],
    cmap_colors: tuple[str, str] = ("#FEF3C7", "#B91C1C"),
    zoom: int = 11,
    key: str = "map",
    height: int = 410,
) -> None:
    bounds = gdf.total_bounds
    center = [(bounds[1] + bounds[3]) / 2.0, (bounds[0] + bounds[2]) / 2.0]
    m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)
    vmin = float(gdf[value_col].min())
    vmax = float(gdf[value_col].max())
    span = max(vmax - vmin, 1e-9)

    def hex_interp(t: float) -> str:
        t = max(0.0, min(1.0, t))
        c1 = tuple(int(cmap_colors[0].lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
        c2 = tuple(int(cmap_colors[1].lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
        rgb = tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))
        return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"

    def style_fn(feat: dict[str, Any]) -> dict[str, Any]:
        val = float(feat["properties"].get(value_col, vmin))
        return {"fillColor": hex_interp((val - vmin) / span), "color": "#FFFFFF", "weight": 0.8, "fillOpacity": 0.72}

    folium.GeoJson(
        gdf.to_json(),
        name=value_col,
        style_function=style_fn,
        tooltip=folium.GeoJsonTooltip(fields=popup_cols),
    ).add_to(m)
    folium.LayerControl().add_to(m)
    components.html(m._repr_html_(), height=height, scrolling=False)


def render_heatmap(arr: Any, title: str, colorscale: str = "Viridis", zmin: float | None = None, zmax: float | None = None) -> None:
    fig = px.imshow(arr, origin="lower", color_continuous_scale=colorscale, zmin=zmin, zmax=zmax, title=title)
    fig.update_layout(height=390, margin=dict(l=10, r=10, t=42, b=10))
    st.plotly_chart(fig, use_container_width=True)
