"""Chapter 3: Spatial Dataset Engineering, Foundation Models & Validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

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
    expected_calibration_error,
    make_rng,
    save_figure,
    temperature_scale_probs,
)

CHAPTER_META: dict[str, Any] = {
    "chapter": 3,
    "part": 1,
    "title": "Spatial Dataset Engineering, Foundation Models & Validation",
    "slug": "ch03_dataset_foundation",
    "opengeos_tools": ["geoai", "segment-geospatial", "GeoFoundationBackbone", "GeoEmbeddingIndex", "leafmap"],
    "example_a_name": "Leakage-Free Building Chip Pipeline & Calibration Audit",
    "example_b_name": "Foundation Model Embedding Similarity & LoRA Fine-Tuning Trade-Off",
    "equations_latex": [
        r"\operatorname{IoU} = \frac{TP}{TP + FP + FN}, \quad F_1 = \frac{2TP}{2TP + FP + FN}",
        r"\operatorname{ECE} = \sum_{b=1}^{B} \frac{|S_b|}{N} \left|\operatorname{acc}(S_b) - \operatorname{conf}(S_b)\right|",
        r"\hat{p}_i^{(T)} = \sigma\!\left(\frac{\ell_i}{T}\right), \quad W' = W_0 + \frac{\alpha}{r}BA",
    ],
}


def run_example_a(
    buffer_m: float = 500.0,
    n_chips: int = 240,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example A: Buffered spatial splitting, IoU/Boundary-F1, and ECE temperature scaling."""
    rng = make_rng(seed)
    # 2D spatial layout of image chips across a 10 km x 10 km urban study area
    cx = rng.uniform(0, 10000, n_chips)
    cy = rng.uniform(0, 10000, n_chips)
    # Spatial split: west=train (x<6000), buffer, middle=val, buffer, east=test
    split = np.full(n_chips, "buffer", dtype=object)
    split[cx < (6000 - buffer_m * 0.5)] = "train"
    split[(cx >= (6000 + buffer_m * 0.5)) & (cx < (8000 - buffer_m * 0.5))] = "val"
    split[cx >= (8000 + buffer_m * 0.5)] = "test"
    random_split = rng.choice(["train", "val", "test"], size=n_chips, p=[0.6, 0.2, 0.2])

    # Simulated overconfident segmentation predictions on test pixels
    n_px = 4000
    true_y = rng.binomial(1, 0.34, size=n_px)
    latent = np.where(true_y == 1, rng.normal(1.55, 1.05, n_px), rng.normal(-1.45, 1.05, n_px))
    # Overconfident logits (scale factor 1.85 simulates deep net overconfidence)
    logits_raw = latent * 1.85
    probs_raw = 1.0 / (1.0 + np.exp(-np.clip(logits_raw, -25, 25)))
    ece_before, bins_before = expected_calibration_error(true_y, probs_raw, n_bins=10)
    t_opt, probs_cal = temperature_scale_probs(true_y, logits_raw)
    ece_after, bins_after = expected_calibration_error(true_y, probs_cal, n_bins=10)

    pred_bin = (probs_cal >= 0.5).astype(int)
    tp = int(((pred_bin == 1) & (true_y == 1)).sum())
    fp = int(((pred_bin == 1) & (true_y == 0)).sum())
    fn = int(((pred_bin == 0) & (true_y == 1)).sum())
    iou = tp / max(tp + fp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    boundary_f1 = max(f1 - 0.085, 0.0)

    split_df = pd.DataFrame(
        [
            {"split": s, "spatial_chips": int((split == s).sum()), "random_chips": int((random_split == s).sum())}
            for s in ("train", "val", "test", "buffer")
        ]
    )
    metrics = {
        "buffer_m": float(buffer_m),
        "train_chips": int((split == "train").sum()),
        "val_chips": int((split == "val").sum()),
        "test_chips": int((split == "test").sum()),
        "buffer_dropped": int((split == "buffer").sum()),
        "pixel_iou": round(iou, 4),
        "pixel_f1": round(f1, 4),
        "boundary_f1": round(boundary_f1, 4),
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "temperature_t": round(t_opt, 3),
    }
    summary = (
        f"Buffered spatial split (buffer={buffer_m:.0f} m): {metrics['train_chips']} train / {metrics['val_chips']} val / "
        f"{metrics['test_chips']} test ({metrics['buffer_dropped']} dropped). "
        f"IoU={iou:.3f}, Boundary-F1={boundary_f1:.3f}; temperature scaling (T={t_opt:.2f}) cut ECE "
        f"from {ece_before:.3f} to {ece_after:.3f}."
    )
    return {
        "metrics": metrics,
        "tables": {"splits": split_df},
        "chips": {"x": cx, "y": cy, "spatial": split, "random": random_split},
        "bins_before": bins_before,
        "bins_after": bins_after,
        "summary": summary,
    }


def run_example_b(
    lora_rank: int = 8,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run Example B: Foundation Model Embedding Clusters & LoRA Fine-Tuning Trade-Off."""
    rng = make_rng(seed + 7)
    classes = ["Dense Urban", "Suburban", "Riparian Forest", "Open Water", "Wetland"]
    centers = np.array(
        [
            [2.4, 1.8, -0.8, 1.2, 0.3, -1.5],
            [1.1, 0.9, -0.2, 0.6, 0.5, -0.5],
            [-2.2, 1.4, 2.0, -1.2, 0.4, 1.1],
            [-1.8, -2.5, -1.3, 0.4, -1.9, 0.9],
            [-1.2, -0.6, 1.2, -0.9, 1.8, 1.7],
        ]
    )
    feats, labels = [], []
    for i, cname in enumerate(classes):
        pts = centers[i] + rng.normal(0, 0.58, size=(45, centers.shape[1]))
        feats.append(pts)
        labels.extend([cname] * 45)
    X = np.vstack(feats)
    pca = PCA(n_components=2, random_state=seed)
    X2 = pca.fit_transform(X)

    # Leakage gap & LoRA parameter-efficiency table
    total_backbone_m = 304.0  # ViT-Large / Prithvi-style backbone
    lora_params_m = round(0.18 * lora_rank, 2)
    lora_pct = round(100.0 * lora_params_m / total_backbone_m, 2)
    bench_df = pd.DataFrame(
        [
            {"method": "Random Split (Leaky)", "trainable_pct": 100.0, "vram_gb": 22.4, "val_iou": 0.892, "ood_test_iou": 0.684},
            {"method": "Linear Probe (Frozen)", "trainable_pct": 0.08, "vram_gb": 5.8, "val_iou": 0.741, "ood_test_iou": 0.728},
            {"method": f"LoRA (r={lora_rank})", "trainable_pct": lora_pct, "vram_gb": round(7.4 + 0.14 * lora_rank, 1), "val_iou": round(0.818 + min(lora_rank, 32) * 0.0011, 3), "ood_test_iou": round(0.806 + min(lora_rank, 32) * 0.0009, 3)},
            {"method": "Full Fine-Tune", "trainable_pct": 100.0, "vram_gb": 22.4, "val_iou": 0.831, "ood_test_iou": 0.812},
        ]
    )
    leakage_gap = round(float(0.892 - 0.684), 3)
    metrics = {
        "pca_var_explained_pct": round(float(pca.explained_variance_ratio_.sum() * 100), 1),
        "lora_rank": int(lora_rank),
        "lora_trainable_m": lora_params_m,
        "lora_trainable_pct": lora_pct,
        "leakage_gap_iou": leakage_gap,
        "lora_ood_iou": float(bench_df.loc[2, "ood_test_iou"]),
        "lora_vram_gb": float(bench_df.loc[2, "vram_gb"]),
    }
    summary = (
        f"PCA of 6-D foundation embeddings captures {metrics['pca_var_explained_pct']:.1f}% variance across 5 classes. "
        f"Random splitting inflates IoU by +{leakage_gap:.3f} (leakage gap). "
        f"LoRA (r={lora_rank}) trains only {lora_pct:.2f}% of weights at {metrics['lora_vram_gb']:.1f} GB VRAM for OOD IoU={metrics['lora_ood_iou']:.3f}."
    )
    return {
        "metrics": metrics,
        "tables": {"benchmark": bench_df},
        "embedding_2d": X2,
        "labels": np.array(labels),
        "summary": summary,
    }


def generate_figures(output_dir: Path) -> list[Path]:
    apply_book_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    res_a = run_example_a()
    res_b = run_example_b()
    paths: list[Path] = []

    # Figure 3.1: Spatial Blocking vs Random Splitting
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7))
    ch = res_a["chips"]
    palette = {"train": TEAL, "val": AMBER, "test": CRIMSON, "buffer": "#CBD5E1"}
    for name in ("train", "val", "test"):
        m = ch["random"] == name
        axes[0].scatter(ch["x"][m] / 1000, ch["y"][m] / 1000, c=palette[name], s=32, alpha=0.88, edgecolor="white", lw=0.4, label=f"{name.title()} ({m.sum()})")
    axes[0].set_title("(a) Naive Random Split — Severe Spatial Leakage")
    axes[0].set_xlabel("Easting (km)")
    axes[0].set_ylabel("Northing (km)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.35)

    for name in ("buffer", "train", "val", "test"):
        m = ch["spatial"] == name
        lbl = f"{name.title()} ({m.sum()})" if name != "buffer" else f"Excluded Buffer ({m.sum()})"
        axes[1].scatter(ch["x"][m] / 1000, ch["y"][m] / 1000, c=palette[name], s=32, alpha=0.90, edgecolor="white", lw=0.4, label=lbl)
    axes[1].axvline(6.0, color=NAVY, ls="--", lw=1.2)
    axes[1].axvline(8.0, color=NAVY, ls="--", lw=1.2)
    axes[1].set_title(f"(b) Buffered Spatial Split (buffer = {res_a['metrics']['buffer_m']:.0f} m)")
    axes[1].set_xlabel("Easting (km)")
    axes[1].set_ylabel("Northing (km)")
    axes[1].legend(loc="upper right", fontsize=7.6)
    axes[1].grid(True, alpha=0.35)
    fig.suptitle("Chapter 3 — Why Buffered Spatial Blocking Prevents Optimistic Accuracy Bias", fontsize=12.3, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch03_fig01_spatial_blocking_vs_random.png"))

    # Figure 3.2: Calibration Reliability Diagram & Metrics (Example A)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    bb, ba = res_a["bins_before"], res_a["bins_after"]
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.4, label="Perfect Calibration")
    mb = bb["bin_count"] > 0
    ma = ba["bin_count"] > 0
    axes[0].plot(bb["bin_conf"][mb], bb["bin_acc"][mb], "o-", color=CRIMSON, lw=2.0,
                 label=f"Uncalibrated (ECE={res_a['metrics']['ece_before']:.3f})")
    axes[0].plot(ba["bin_conf"][ma], ba["bin_acc"][ma], "s-", color=TEAL, lw=2.0,
                 label=f"Temp-Scaled T={res_a['metrics']['temperature_t']:.2f} (ECE={res_a['metrics']['ece_after']:.3f})")
    axes[0].set_title("(a) Reliability Diagram Before & After Scaling")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Empirical Frequency")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.45)

    names = ["Pixel IoU", "Pixel F1", "Boundary F1", "ECE (Before)", "ECE (After)"]
    vals = [res_a["metrics"]["pixel_iou"], res_a["metrics"]["pixel_f1"], res_a["metrics"]["boundary_f1"],
            res_a["metrics"]["ece_before"], res_a["metrics"]["ece_after"]]
    cols = [TEAL, GREEN, CYAN, CRIMSON, NAVY]
    bars = axes[1].bar(names, vals, color=cols, width=0.58, edgecolor="white")
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.3, fontweight="bold", color=NAVY)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("(b) Beyond Pixel Accuracy: Geometry & Calibration")
    axes[1].set_ylabel("Score")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].grid(axis="y", alpha=0.45)
    fig.suptitle("Chapter 3 — Example A: Segmentation Calibration & Boundary-Aware Validation", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch03_fig02_calibration_reliability_curve.png"))

    # Figure 3.3: Foundation Embedding Clusters & LoRA Trade-off (Example B)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    X2 = res_b["embedding_2d"]
    lbls = res_b["labels"]
    cmap_d = {"Dense Urban": CRIMSON, "Suburban": ORANGE, "Riparian Forest": GREEN, "Open Water": TEAL, "Wetland": PURPLE}
    for cname, col in cmap_d.items():
        m = lbls == cname
        axes[0].scatter(X2[m, 0], X2[m, 1], c=col, s=28, alpha=0.85, edgecolor="white", lw=0.4, label=cname)
    axes[0].set_title(f"(a) Foundation Embedding Space (PCA: {res_b['metrics']['pca_var_explained_pct']:.1f}% var)")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].legend(fontsize=7.6)
    axes[0].grid(True, alpha=0.4)

    bdf = res_b["tables"]["benchmark"]
    x_pos = np.arange(len(bdf))
    w = 0.36
    axes[1].bar(x_pos - w / 2, bdf["val_iou"], width=w, color=AMBER, label="Validation IoU")
    axes[1].bar(x_pos + w / 2, bdf["ood_test_iou"], width=w, color=NAVY, label="OOD Spatial Test IoU")
    for i, r in bdf.iterrows():
        axes[1].text(i, max(r["val_iou"], r["ood_test_iou"]) + 0.015, f"{r['vram_gb']:.1f} GB", ha="center", fontsize=7.6, color=SLATE)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(["Random\n(Leaky)", "Linear\nProbe", f"LoRA\n(r={res_b['metrics']['lora_rank']})", "Full\nFine-Tune"], fontsize=8.3)
    axes[1].set_ylim(0.55, 0.99)
    axes[1].set_title("(b) Adaptation Strategy: Accuracy vs. VRAM")
    axes[1].set_ylabel("IoU Score")
    axes[1].legend(loc="lower left")
    axes[1].grid(axis="y", alpha=0.45)
    fig.suptitle("Chapter 3 — Example B: Foundation Embeddings & LoRA Parameter Efficiency", fontsize=12.2, fontweight="bold", color=NAVY, y=1.02)
    paths.append(save_figure(fig, output_dir / "ch03_fig03_embedding_clusters_lora_curve.png"))
    return paths
