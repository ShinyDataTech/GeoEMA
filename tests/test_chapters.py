"""Automated test suite covering all 17 chapters of GeoEMA (geoema) and CLI."""

from __future__ import annotations

import pytest

from geoema import CHAPTER_REGISTRY, get_chapter_module, list_chapters, run_chapter
from geoema.cli import get_streamlit_app_path, main as cli_main
from geoema.opengeos_adapters import check_environment


def test_registry_has_17_chapters() -> None:
    assert sorted(CHAPTER_REGISTRY.keys()) == list(range(1, 18))
    metas = list_chapters()
    assert len(metas) == 17
    for m in metas:
        assert {
            "chapter",
            "part",
            "title",
            "slug",
            "opengeos_tools",
            "example_a_name",
            "example_b_name",
            "equations_latex",
        }.issubset(m.keys())


@pytest.mark.parametrize("chapter", list(range(1, 18)))
def test_chapter_examples_run_cleanly(chapter: int) -> None:
    res = run_chapter(chapter, example="both")
    assert res["chapter"] == chapter
    for key in ("example_a", "example_b"):
        assert key in res
        ex = res[key]
        assert isinstance(ex["metrics"], dict) and len(ex["metrics"]) >= 4
        assert isinstance(ex["tables"], dict) and len(ex["tables"]) >= 1
        assert isinstance(ex["summary"], str) and len(ex["summary"]) > 25


def test_domain_mathematical_invariants() -> None:
    r1 = get_chapter_module(1).run_example_a()
    assert r1["metrics"]["morans_i"] > 0.45
    assert r1["metrics"]["p_sim"] < 0.05

    r2b = get_chapter_module(2).run_example_b()
    assert r2b["metrics"]["rmse_after"] < r2b["metrics"]["rmse_before"]

    r3a = get_chapter_module(3).run_example_a()
    assert r3a["metrics"]["ece_after"] < r3a["metrics"]["ece_before"]

    r4a = get_chapter_module(4).run_example_a(k_min=80)
    assert r4a["metrics"]["suppressed_cells"] > 0

    r5a = get_chapter_module(5).run_example_a(fail_at_step=4, enable_checkpoint=True)
    assert r5a["metrics"]["resume_runtime_s"] < r5a["metrics"]["cold_runtime_s"]

    r12b = get_chapter_module(12).run_example_b()
    assert r12b["metrics"]["rmse_hybrid_lur_idw"] <= r12b["metrics"]["rmse_lur_only"]

    r13b = get_chapter_module(13).run_example_b()
    assert r13b["metrics"]["eb_rate_std_per_1k"] <= r13b["metrics"]["raw_rate_std_per_1k"]

    r15a = get_chapter_module(15).run_example_a()
    assert r15a["metrics"]["managed_2040_hazard_km2"] < r15a["metrics"]["bau_2040_hazard_km2"]

    r17b = get_chapter_module(17).run_example_b()
    assert 0.0 <= r17b["metrics"]["most_stable_top5_pct"] <= 100.0


def test_bundled_streamlit_app_and_cli() -> None:
    app_path = get_streamlit_app_path()
    assert app_path.exists(), f"Bundled Streamlit app missing at {app_path}"
    assert app_path.name == "app.py"
    assert "geoema" in str(app_path)

    report = check_environment()
    assert report["core_installed"] == report["core_total"]
    assert cli_main(["list"]) == 0
    assert cli_main(["doctor"]) == 0
    assert cli_main(["run", "--chapter", "9", "--example", "a", "--json"]) == 0
