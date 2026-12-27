"""GeoEMA — Companion Python package and bundled Streamlit workbench.

Supports GeoAI Cookbook for Environmental Monitoring, Natural Hazards,
Public Health, and Urban Resilience across all 17 chapters (34 recipes,
51 300-DPI figures).
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "1.0.0"

CHAPTER_REGISTRY: dict[int, str] = {
    1: "geoema.ch01_paradigms",
    2: "geoema.ch02_stac_cog",
    3: "geoema.ch03_dataset_foundation",
    4: "geoema.ch04_xai_uncertainty_privacy",
    5: "geoema.ch05_operational_pipelines",
    6: "geoema.ch06_lulc_change",
    7: "geoema.ch07_hydrology_coastal",
    8: "geoema.ch08_biodiversity_carbon",
    9: "geoema.ch09_flood_sar",
    10: "geoema.ch10_wildfire",
    11: "geoema.ch11_seismic_landslide",
    12: "geoema.ch12_air_heat_epi",
    13: "geoema.ch13_vector_disease",
    14: "geoema.ch14_built_env_equity",
    15: "geoema.ch15_urban_growth",
    16: "geoema.ch16_infrastructure_twins",
    17: "geoema.ch17_webgis",
}


def get_chapter_module(chapter: int) -> Any:
    """Import and return the module for chapter number 1..17."""
    if chapter not in CHAPTER_REGISTRY:
        raise ValueError(f"Unknown chapter {chapter}. Expected 1..17.")
    return importlib.import_module(CHAPTER_REGISTRY[chapter])


def list_chapters() -> list[dict[str, Any]]:
    """Return metadata dicts for all 17 chapters in numerical order."""
    return [get_chapter_module(n).CHAPTER_META for n in sorted(CHAPTER_REGISTRY)]


def run_chapter(chapter: int, example: str = "both", **kwargs: Any) -> dict[str, Any]:
    """Execute Example A, Example B, or both for a given chapter."""
    mod = get_chapter_module(chapter)
    ex = example.lower()
    out: dict[str, Any] = {"chapter": chapter, "module": mod.__name__}
    if ex in ("a", "both"):
        out["example_a"] = mod.run_example_a(**kwargs.get("a_params", {})) if ex == "both" else mod.run_example_a(**kwargs)
    if ex in ("b", "both"):
        out["example_b"] = mod.run_example_b(**kwargs.get("b_params", {})) if ex == "both" else mod.run_example_b(**kwargs)
    if ex not in ("a", "b", "both"):
        raise ValueError(f"Invalid example selector '{example}'. Use 'a', 'b', or 'both'.")
    return out


__all__ = [
    "__version__",
    "CHAPTER_REGISTRY",
    "get_chapter_module",
    "list_chapters",
    "run_chapter",
]
