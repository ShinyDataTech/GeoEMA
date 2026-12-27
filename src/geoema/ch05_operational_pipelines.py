"""Chapter 5: Operationalizing Recipes: CLI, Pipelines, QGIS & AI Agents."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geoema.core import (
    AMBER,
    CRIMSON,
    CYAN,
    GREEN,
    NAVY,
    ORANGE,
    PURPLE,
    SLATE,
    TEAL,
    apply_book_style,
    save_figure,
)

CHAPTER_META: dict[str, Any] = {
    "chapter": 5,
    "part": 1,
    "title": "Operationalizing Recipes: CLI, Pipelines, QGIS & AI Agents",
    "slug": "ch05_operational_pipelines",
    "opengeos_tools": ["geoai.pipeline", "geoai-mcp-server", "GeoAgent", "QGIS GeoAI Plugin", "RustGIS"],
    "example_a_name": "Guardrailed Batch YAML Pipeline from CLI to QGIS",
    "example_b_name": "VRAM Tiling Throughput Profiler & Guardrailed Agentic Orchestration",
    "equations_latex": [
        r"M_{\text{peak}} = M_{\text{weights}} + M_{\text{opt}} + B \cdot C \cdot T^2 \cdot b_{\text{dtype}} \cdot \kappa_{\text{act}}",
        r"N_{\text{tiles}} = \left\lceil \frac{W - O}{T - O} \right\rceil \cdot \left\lceil \frac{H - O}{T - O} \right\rceil",
        r"T_{\text{resume}} = \sum_{s \notin \mathcal{C}} t_s \ll \sum_{s \in \mathcal{S}} t_s",
    ],
}


def run_example_a(
    fail_at_step: int = 3,
    enable_checkpoint: bool = True,
) -> dict[str, Any]:
    """Run Example A: Validated YAML batch DAG, dry-run, and checkpoint/resume recovery."""
    stages = [
        {"stage": 1, "name": "stac_search", "tool": "geoai.download.stac_search", "runtime_s": 4.2, "artifact": "stac_items.json"},
        {"stage": 2, "name": "windowed_cog", "tool": "geoai.utils.write_cog", "runtime_s": 18.6, "artifact": "s2_aoi_norm.tif"},
        {"stage": 3, "name": "chip_export", "tool": "geoai.export_geotiff_tiles", "runtime_s": 12.4, "artifact": "chips_256.parquet"},
        {"stage": 4, "name": "model_infer", "tool": "geoai.semantic_segmentation", "runtime_s": 28.5, "artifact": "pred_mask.tif"},
        {"stage": 5, "name": "vectorize_qa", "tool": "geoai.raster_to_vector", "runtime_s": 6.8, "artifact": "features_qa.gpkg"},
    ]
    total_s = sum(s["runtime_s"] for s in stages)
    if enable_checkpoint and 1 < fail_at_step <= len(stages):
        saved_s = sum(s["runtime_s"] for s in stages if s["stage"] < fail_at_step)
        resume_s = total_s - saved_s
        mode = "Resumed from checkpoint"
    else:
        saved_s = 0.0
        resume_s = total_s
        mode = "Full cold rerun"

    dag_df = pd.DataFrame(stages)
    dag_df["checkpoint_status"] = [
        "SKIPPED (Cached)" if (enable_checkpoint and s["stage"] < fail_at_step) else ("RETRIED → OK" if s["stage"] == fail_at_step else "RUN → OK")
        for s in stages
    ]
    metrics = {
        "schema_valid": True,
        "stages_total": len(stages),
        "cold_runtime_s": round(total_s, 1),
        "resume_runtime_s": round(resume_s, 1),
        "time_saved_s": round(saved_s, 1),
        "time_saved_pct": round(100.0 * saved_s / total_s, 1),
        "recovery_mode": mode,
    }
    summary = (
        f"Validated 5-stage YAML recipe (dry_run OK). After simulated failure at stage {fail_at_step}, "
        f"{mode.lower()} completed in {resume_s:.1f} s instead of {total_s:.1f} s "
        f"(saved {saved_s:.1f} s, {metrics['time_saved_pct']:.1f}%)."
    )
    return {"metrics": metrics, "tables": {"pipeline": dag_df}, "summary": summary}


def run_example_b(
    vram_budget_gb: float = 12.0,
    raster_px: int = 8192,
) -> dict[str, Any]:
    """Run Example B: VRAM tiling profiler & guardrailed GeoAgent/MCP tool audit."""
    tile_sizes = np.array([128, 256, 512, 768, 1024, 1536])
    overlap = 64
    rows = []
    for t in tile_sizes:
        stride = max(int(t - overlap), 32)
        n_1d = int(np.ceil((raster_px - overlap) / stride))
        n_tiles = n_1d * n_1d
        # Realistic ViT/UNet fp16 VRAM curve (GB)
        vram_gb = 2.6 + 0.0000115 * (t ** 2) * 1.4
        throughput_mpx_s = (raster_px ** 2 / 1e6) / (1.8 + 0.0085 * n_tiles + 1400.0 / t)
        fits = bool(vram_gb <= vram_budget_gb)
        rows.append(
            {
                "tile_size": int(t),
                "n_tiles": n_tiles,
                "peak_vram_gb": round(float(vram_gb), 2),
                "throughput_mpx_s": round(float(throughput_mpx_s), 2),
                "fits_budget": fits,
            }
        )
    prof_df = pd.DataFrame(rows)
    valid = prof_df[prof_df["fits_budget"]]
    best_row = valid.sort_values("throughput_mpx_s", ascending=False).iloc[0] if len(valid) else prof_df.iloc[0]

    audit_df = pd.DataFrame(
        [
            {"step": 1, "agent_tool": "stac_search", "guardrail": "Allowlisted URL + bbox cap", "status": "APPROVED"},
            {"step": 2, "agent_tool": "verify_crs", "guardrail": "Auto-check EPSG consistency", "status": "APPROVED"},
            {"step": 3, "agent_tool": "run_pipeline(dry_run=True)", "guardrail": "VRAM & disk pre-flight", "status": "APPROVED"},
            {"step": 4, "agent_tool": "delete_raw_rasters", "guardrail": "Destructive op blocked", "status": "BLOCKED"},
            {"step": 5, "agent_tool": "publish_public_map", "guardrail": "Human sign-off required", "status": "AWAITING HUMAN"},
        ]
    )
    metrics = {
        "vram_budget_gb": float(vram_budget_gb),
        "recommended_tile_px": int(best_row["tile_size"]),
        "recommended_vram_gb": float(best_row["peak_vram_gb"]),
        "max_throughput_mpx_s": float(best_row["throughput_mpx_s"]),
        "agent_calls_total": len(audit_df),
        "agent_calls_blocked": int((audit_df["status"] == "BLOCKED").sum()),
        "agent_human_gates": int((audit_df["status"] == "AWAITING HUMAN").sum()),
    }
    summary = (
        f"Under a {vram_budget_gb:.1f} GB VRAM budget on an {raster_px}×{raster_px} scene, "
        f"optimal tile size is {metrics['recommended_tile_px']} px ({metrics['recommended_vram_gb']:.2f} GB, "
        f"{metrics['max_throughput_mpx_s']:.2f} MPx/s). Agent guardrail audit blocked "
        f"{metrics['agent_calls_blocked']} destructive call and paused {metrics['agent_human_gates']} for human sign-off."
    )
    return {"metrics": metrics, "tables": {"vram_profile": prof_df, "agent_audit": audit_df}, "summary": summary}


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 5.1: Checkpointed Batch Pipeline DAG
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    ax.text(5.0, 4.18, "Guardrailed YAML Batch Pipeline with Checkpoint/Resume & QGIS Parity", ha="center",
            fontsize=12.8, fontweight="bold", color=NAVY)
    p_df = res_a["tables"]["pipeline"]
    xs = [0.35, 2.25, 4.15, 6.05, 7.95]
    colors = [GREEN, GREEN, AMBER, TEAL, NAVY]
    for x, (_, r), col in zip(xs, p_df.iterrows(), colors):
        fc = "#E8F5E9" if col == GREEN else ("#FFF8E1" if col == AMBER else "#E3F2FD")
        rect = mpatches.FancyBboxPatch((x, 1.55), 1.68, 2.0, boxstyle="round,pad=0.06,rounding_size=0.1",
                                       facecolor=fc, edgecolor=col, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + 0.84, 3.22, f"Stage {r['stage']}: {r['name']}", ha="center", fontsize=8.1, fontweight="bold", color=col)
        ax.text(x + 0.84, 2.58, f"{r['runtime_s']:.1f} s\n{r['artifact']}", ha="center", fontsize=7.4, color="#1E293B", linespacing=1.35)
        ax.text(x + 0.84, 1.92, r["checkpoint_status"], ha="center", fontsize=6.9, fontweight="bold",
                color=CRIMSON if "RETRIED" in r["checkpoint_status"] else col)
    for xa in (2.06, 3.96, 5.86, 7.76):
        ax.annotate("", xy=(xa + 0.16, 2.55), xytext=(xa - 0.02, 2.55),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.38", color=SLATE, lw=1.5))
    ax.text(5.0, 0.72, f"Resume Efficiency: Cold run = {res_a['metrics']['cold_runtime_s']:.1f} s  |  Checkpointed resume = {res_a['metrics']['resume_runtime_s']:.1f} s  |  Saved = {res_a['metrics']['time_saved_pct']:.1f}%",
            ha="center", fontsize=8.8, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#E8F0F8", edgecolor=NAVY, lw=1.0))
    paths.append(save_figure(fig, output_dir / "ch05_fig01_pipeline_dag_checkpoints.png"))

    # Figure 5.2: VRAM Tiling Throughput Profiler (Example B)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    pdf = res_b["tables"]["vram_profile"]
    cols = [GREEN if ok else CRIMSON for ok in pdf["fits_budget"]]
    axes[0].bar(pdf["tile_size"].astype(str), pdf["peak_vram_gb"], color=cols, edgecolor="white", width=0.58)
    axes[0].axhline(res_b["metrics"]["vram_budget_gb"], color=NAVY, ls="--", lw=1.8, label=f"VRAM Cap ({res_b['metrics']['vram_budget_gb']:.0f} GB)")
    axes[0].set_title("(a) Peak GPU VRAM vs. Tile Size")
    axes[0].set_xlabel("Tile Size (pixels)")
    axes[0].set_ylabel("Peak VRAM (GB)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.45)

    axes[1].plot(pdf["tile_size"], pdf["throughput_mpx_s"], "o-", color=TEAL, lw=2.2, label="Throughput (MPx/s)")
    rec_t = res_b["metrics"]["recommended_tile_px"]
    rec_y = res_b["metrics"]["max_throughput_mpx_s"]
    axes[1].scatter([rec_t], [rec_y], s=140, color=AMBER, edgecolor=NAVY, zorder=5, label=f"Optimal: {rec_t} px")
    axes[1].set_title("(b) Inference Throughput (Overlap = 64 px)")
    axes[1].set_xlabel("Tile Size (pixels)")
    axes[1].set_ylabel("Throughput (Megapixels / s)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.45)
    fig.suptitle("Chapter 5 — Example B: Hardware-Aware VRAM & Tile-Size Profiling", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch05_fig02_vram_tiling_profile.png"))

    # Figure 5.3: Agentic GeoAI Guardrail Audit Timeline
    fig, ax = plt.subplots(figsize=(10.2, 3.8))
    adf = res_b["tables"]["agent_audit"]
    scol = {"APPROVED": GREEN, "BLOCKED": CRIMSON, "AWAITING HUMAN": AMBER}
    y_pos = np.arange(len(adf))[::-1]
    for y, (_, r) in zip(y_pos, adf.iterrows()):
        c = scol[r["status"]]
        ax.barh(y, 1.0, color=c, alpha=0.22, edgecolor=c, lw=1.6, height=0.62)
        ax.text(0.03, y, f"Step {r['step']}:  {r['agent_tool']}", va="center", fontsize=9.2, fontweight="bold", color=NAVY)
        ax.text(0.46, y, r["guardrail"], va="center", fontsize=8.6, color="#1E293B")
        ax.text(0.97, y, r["status"], va="center", ha="right", fontsize=8.4, fontweight="bold", color=c)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, len(adf) - 0.4)
    ax.axis("off")
    ax.set_title("Chapter 5 — Example B: GeoAgent / MCP Server Guardrail & Approval Audit Log", fontsize=12.0, fontweight="bold", color=NAVY, pad=12)
    paths.append(save_figure(fig, output_dir / "ch05_fig03_agent_guardrail_audit.png"))
    return paths
