# GeoEMA

**GeoEMA** is the companion Python package and **bundled interactive Streamlit workbench** for *GeoAI Cookbook for Environmental Monitoring, Natural Hazards, Public Health, and Urban Resilience*.

It implements deterministic, reproducible Python recipes (**34 end-to-end examples — Examples A & B for all 17 chapters**), publication-grade 300-DPI figure generators (**51 figures**), spatial statistics, SAR speckle filtering, terrain/HAND approximations, privacy & uncertainty utilities, and optional **OpenGeos** cloud/desktop adapters (`geoai`, `leafmap`, `geemap`, `segment-geospatial`, `HyperCoast`, `whitebox-python`, `pystac-client`).

---

## Installation

Install directly from GitHub (includes the bundled Streamlit workbench):

```bash
pip install git+https://github.com/ShinyDataTech/GeoEMA.git
```

For local development:

```bash
git clone https://github.com/ShinyDataTech/GeoEMA.git
cd GeoEMA
pip install -e ".[dev]"
```

Optional cloud Earth observation, OpenGeos, and Google Earth Engine extras:

```bash
pip install "GeoEMA[opengeos,gee]"
```

---

## Quick Start

### Launch the Bundled Streamlit Workbench

```bash
geoema-app
# or specify a port:
geoema-app --port 8501
# or via main CLI:
geoema app --port 8501
```

### Command-Line Interface (`geoema`)

```bash
# Inspect Python, core dependencies, optional OpenGeos packages, and Pandoc
geoema doctor

# List all 17 chapters and dual example titles
geoema list

# Run any chapter's Example A, Example B, or both (supports --json)
geoema run --chapter 9 --example both
geoema run --chapter 12 --example b --json

# Generate all 51 publication-grade 300-DPI book figures
geoema build-figures --output-dir figures

# Also works via python -m
python -m geoema list
```

### Python API

```python
import geoema
from geoema import ch09_flood_sar

# Inspect all 17 chapters
for meta in geoema.list_chapters():
    print(meta["chapter"], meta["title"])

# Run Chapter 9 Example A (SAR Flood Mapping & Look-Alike Elimination)
res = ch09_flood_sar.run_example_a(diff_thresh_db=-3.0, slope_mask_deg=5.0)
print(res["summary"])
print(res["metrics"])
```

---

## Package Architecture

```text
GeoEMA/
├── pyproject.toml
├── LICENSE
├── README.md
├── .github/workflows/ci.yml
├── src/geoema/
│   ├── __init__.py              # CHAPTER_REGISTRY, get_chapter_module, run_chapter
│   ├── __main__.py              # Enables `python -m geoema`
│   ├── cli.py                   # `geoema` and `geoema-app` CLI entry points
│   ├── core.py                  # Moran's I, LISA, Lee filter, ECE, EB smoothing, Gini, plotting
│   ├── opengeos_adapters.py     # Optional STAC/OpenGeos/Folium adapters & doctor()
│   ├── ch01_paradigms.py        # ... through ch17_webgis.py (17 chapters, 34 examples, 51 figures)
│   └── streamlit_app/           # Bundled interactive Streamlit workbench
│       ├── app.py
│       ├── components.py
│       └── views/part1.py .. part5.py
└── tests/
    ├── test_chapters.py
    └── test_streamlit_smoke.py
```

---

## Complete 17-Chapter / 34-Recipe Directory

| Ch | Part | Module | Example A | Example B |
| :-: | :-: | :--- | :--- | :--- |
| **1** | I | `geoema.ch01_paradigms` | Multi-Tool Baseline Audit of a Regional Watershed | Multi-Scale MAUP & Local LISA Hotspot Audit |
| **2** | I | `geoema.ch02_stac_cog` | Reproducible STAC-to-COG Ingestion & Sidecar Normalization | Multi-Sensor Harmonization & Overture/OSM Conflation |
| **3** | I | `geoema.ch03_dataset_foundation` | Leakage-Free Building Chip Pipeline & Calibration Audit | Foundation Model Embedding Clusters & LoRA Trade-Off |
| **4** | I | `geoema.ch04_xai_uncertainty_privacy` | Privacy-Preserving Risk Surface & Uncertainty Review | Spatial SHAP Attribution & Utility–Privacy Pareto Frontier |
| **5** | I | `geoema.ch05_operational_pipelines` | Guardrailed Batch YAML Pipeline from CLI to QGIS | VRAM Tiling Throughput Profiler & Agent Guardrail Audit |
| **6** | II | `geoema.ch06_lulc_change` | Deforestation & Disturbance Tracking in a Forested Basin | Cloud Gap-Filling & Harmonic Breakpoint Detection |
| **7** | II | `geoema.ch07_hydrology_coastal` | Estuarine Algal Bloom & Shoreline Change Assessment | Hyperspectral Water Unmixing & Shoreline Retreat Transects |
| **8** | II | `geoema.ch08_biodiversity_carbon` | Canopy Height & Crown Inventory for Carbon Accounting | Multi-Sensor Habitat Suitability & Vertical Diversity (FHD) |
| **9** | III | `geoema.ch09_flood_sar` | Rapid Post-Storm SAR Flood Mapping & Look-Alike Removal | HAND Depth & Compound Asset Exposure Triage |
| **10** | III | `geoema.ch10_wildfire` | Burn-Severity Mapping & Watershed Erosion Risk | Fire Spread Rate & 5-Year Post-Fire Recovery Trajectory |
| **11** | III | `geoema.ch11_seismic_landslide` | Post-Event Building Damage & Access Screening | Co-Seismic Landslide Susceptibility & InSAR Fusion |
| **12** | IV | `geoema.ch12_air_heat_epi` | Intra-Urban Heat Risk & Cooling-Center Gap Analysis | Land-Use Regression Downscaling of PM2.5 & NO2 Exposure |
| **13** | IV | `geoema.ch13_vector_disease` | Standing-Water & Vegetation Vector Receptivity Surface | Empirical Bayes Smoothing, LISA & Rainfall Lag Forecast |
| **14** | IV | `geoema.ch14_built_env_equity` | Greenspace Equity Audit Across Neighborhoods | Streetscape Walkability, 2SFCA Clinic Access & Lorenz Curve |
| **15** | V | `geoema.ch15_urban_growth` | Multi-Decade Sprawl & Hazard-Encroachment Scenarios | Hybrid Cellular Automata–Logistic Growth Simulation |
| **16** | V | `geoema.ch16_infrastructure_twins` | Corridor Asset Extraction & Flood-Stress Twin | Network Betweenness Redundancy & Budget Optimization |
| **17** | V | `geoema.ch17_webgis` | End-to-End Resilience Briefing App | Policy Weight Sensitivity & Rank-Stability Audit |

---

## Testing

```bash
pytest -v
```

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 ShinyDataTech.
