"""Optional OpenGeos, STAC, and environment diagnostic adapters.

All external OpenGeos / Earth Engine imports are safely guarded so the core
package and companion Streamlit app work cleanly in offline environments.
"""

from __future__ import annotations

import importlib.util
import platform
import shutil
import sys
from typing import Any

CORE_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "geopandas",
    "shapely",
    "rasterio",
    "pyproj",
    "sklearn",
    "networkx",
    "matplotlib",
    "plotly",
    "folium",
    "yaml",
]

OPENGEOS_PACKAGES = [
    "leafmap",
    "geemap",
    "geoai",
    "samgeo",
    "hypercoast",
    "whitebox",
    "pystac_client",
    "libpysal",
    "esda",
    "streamlit",
    "streamlit_folium",
    "pydeck",
]


def _pkg_status(name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(name)
    installed = spec is not None
    version = None
    if installed:
        try:
            mod = __import__(name)
            version = getattr(mod, "__version__", "installed")
        except Exception:
            version = "installed (import error)"
    return {"package": name, "installed": installed, "version": version}


def check_environment() -> dict[str, Any]:
    """Run diagnostic check mirroring `geoai doctor` across core and OpenGeos stacks."""
    core_status = [_pkg_status(p) for p in CORE_PACKAGES]
    opengeos_status = [_pkg_status(p) for p in OPENGEOS_PACKAGES]
    pandoc_path = shutil.which("pandoc")
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "pandoc_available": pandoc_path is not None,
        "pandoc_path": pandoc_path,
        "core_installed": sum(1 for s in core_status if s["installed"]),
        "core_total": len(core_status),
        "opengeos_installed": sum(1 for s in opengeos_status if s["installed"]),
        "opengeos_total": len(opengeos_status),
        "core": core_status,
        "opengeos": opengeos_status,
    }


def optional_stac_search(
    url: str,
    collections: list[str],
    bbox: list[float],
    datetime_range: str,
    cloud_cover_lt: float = 20.0,
    max_items: int = 5,
) -> dict[str, Any]:
    """Attempt a live STAC query via pystac_client; gracefully report if offline."""
    if importlib.util.find_spec("pystac_client") is None:
        return {"ok": False, "reason": "pystac_client not installed", "items": []}
    try:
        from pystac_client import Client

        catalog = Client.open(url)
        search = catalog.search(
            collections=collections,
            bbox=bbox,
            datetime=datetime_range,
            query={"eo:cloud_cover": {"lt": cloud_cover_lt}},
            max_items=max_items,
        )
        items = [
            {
                "id": it.id,
                "datetime": str(it.datetime.date()) if it.datetime else None,
                "cloud_cover": it.properties.get("eo:cloud_cover"),
                "assets": sorted(list(it.assets.keys()))[:10],
            }
            for it in search.items()
        ]
        return {"ok": True, "count": len(items), "items": items}
    except Exception as exc:
        return {"ok": False, "reason": str(exc), "items": []}


def build_base_folium_map(
    center: list[float], zoom: int = 11, tiles: str = "OpenStreetMap"
) -> Any:
    """Build a Folium map with standard layer controls."""
    import folium

    m = folium.Map(location=center, zoom_start=zoom, tiles=tiles, control_scale=True)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Esri WorldImagery",
    ).add_to(m)
    return m
