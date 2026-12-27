"""Bundled GeoEMA Streamlit Workbench — GeoAI Cookbook for Environmental Monitoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from geoema import __version__, list_chapters
from geoema.opengeos_adapters import check_environment
from geoema.streamlit_app.views import part1, part2, part3, part4, part5

st.set_page_config(
    page_title="GeoEMA — GeoAI Cookbook Workbench",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGE_HANDLERS = {
    1: part1.render_ch01,
    2: part1.render_ch02,
    3: part1.render_ch03,
    4: part1.render_ch04,
    5: part1.render_ch05,
    6: part2.render_ch06,
    7: part2.render_ch07,
    8: part2.render_ch08,
    9: part3.render_ch09,
    10: part3.render_ch10,
    11: part3.render_ch11,
    12: part4.render_ch12,
    13: part4.render_ch13,
    14: part4.render_ch14,
    15: part5.render_ch15,
    16: part5.render_ch16,
    17: part5.render_ch17,
}

PART_NAMES = {
    1: "Part I: Foundations & Responsible GeoAI",
    2: "Part II: Environmental Monitoring",
    3: "Part III: Natural Hazards & Disasters",
    4: "Part IV: Public Health & Epidemiology",
    5: "Part V: Urban Resilience & Digital Twins",
}


def render_home() -> None:
    st.markdown(
        """
        <div style="background:linear-gradient(120deg,#1B365D 0%,#0E6BA8 65%,#1CA3EC 100%);
                    padding:28px 32px;border-radius:12px;margin-bottom:20px;color:white;">
          <h1 style="color:white;margin:0 0 8px 0;font-size:2.1rem;">
            GeoEMA — GeoAI Cookbook Companion App
          </h1>
          <p style="font-size:1.05rem;color:#E0F2FE;margin:0;">
            Interactive execution workbench bundled in <b>GeoEMA</b> (<code>import geoema</code>) for
            <b>all 17 chapters (34 end-to-end recipes)</b> of
            <i>GeoAI Cookbook for Environmental Monitoring, Natural Hazards, Public Health, and Urban Resilience</i>.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chapters", "17 (Parts I–V)")
    c2.metric("Executable Recipes", "34 (A & B / ch)")
    c3.metric("Book Figures", "51 (300 DPI)")
    c4.metric("GeoEMA Version", f"v{__version__}")

    st.subheader("Complete Chapter & Recipe Directory")
    metas = list_chapters()
    df = pd.DataFrame(
        [
            {
                "Ch": m["chapter"],
                "Part": PART_NAMES[m["part"]],
                "Title": m["title"],
                "Example A": m["example_a_name"],
                "Example B": m["example_b_name"],
                "OpenGeos Tools": ", ".join(m["opengeos_tools"][:4]),
            }
            for m in metas
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.info(
        "Use the sidebar to jump directly to any chapter (Chapters 1–17) or run **System Doctor** "
        "to inspect core Python dependencies and optional OpenGeos cloud/desktop packages. "
        "Source: https://github.com/ShinyDataTech/GeoEMA"
    )


def render_doctor() -> None:
    st.title("System & OpenGeos Environment Doctor")
    report = check_environment()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Python", report["python_version"])
    c2.metric("Core Stack", f"{report['core_installed']}/{report['core_total']}")
    c3.metric("OpenGeos / App", f"{report['opengeos_installed']}/{report['opengeos_total']}")
    c4.metric("Pandoc", "Installed" if report["pandoc_available"] else "Missing")
    st.caption(f"Executable: `{report['python_executable']}` | Pandoc: `{report['pandoc_path']}`")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Core Runtime Dependencies")
        st.dataframe(pd.DataFrame(report["core"]), use_container_width=True, hide_index=True)
    with col2:
        st.subheader("Optional OpenGeos & App Stack")
        st.dataframe(pd.DataFrame(report["opengeos"]), use_container_width=True, hide_index=True)


def main() -> None:
    with st.sidebar:
        st.markdown("### 🌍 GeoEMA Workbench")
        st.caption(f"ShinyDataTech • `GeoEMA` v{__version__}")
        nav_options = ["🏠 Home & Overview", "🩺 System Doctor"]
        metas = list_chapters()
        ch_map: dict[str, int] = {}
        for m in metas:
            label = f"Ch {m['chapter']:02d}: {m['title'][:34]}"
            nav_options.append(label)
            ch_map[label] = m["chapter"]
        choice = st.radio("Navigate Chapters", nav_options, index=0)
        st.divider()
        st.caption(
            "Launch anytime via `geoema-app` or `geoema app`.\n\n"
            "Repo: [ShinyDataTech/GeoEMA](https://github.com/ShinyDataTech/GeoEMA)"
        )

    if choice == "🏠 Home & Overview":
        render_home()
    elif choice == "🩺 System Doctor":
        render_doctor()
    else:
        PAGE_HANDLERS[ch_map[choice]]()


if __name__ == "__main__":
    main()
