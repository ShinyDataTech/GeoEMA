"""Smoke tests for the bundled GeoEMA Streamlit workbench using AppTest."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from geoema.cli import get_streamlit_app_path


def test_streamlit_home_and_doctor() -> None:
    app_path = str(get_streamlit_app_path())
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception, f"Home page raised: {at.exception}"

    at.sidebar.radio[0].set_value("🩺 System Doctor").run()
    assert not at.exception, f"Doctor page raised: {at.exception}"


def test_streamlit_all_chapters() -> None:
    app_path = str(get_streamlit_app_path())
    at = AppTest.from_file(app_path, default_timeout=30).run()
    options = at.sidebar.radio[0].options
    for opt in options[2:]:
        at.sidebar.radio[0].set_value(opt).run()
        assert not at.exception, f"Page '{opt}' raised: {at.exception}"
