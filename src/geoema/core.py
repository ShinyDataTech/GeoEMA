"""Shared spatial statistics, signal processing, calibration, and plotting utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from shapely.geometry import Polygon

# Publication color palette (colorblind-friendly, print-safe)
NAVY = "#1B365D"
TEAL = "#0E6BA8"
CYAN = "#1CA3EC"
GREEN = "#2E8B57"
AMBER = "#E69F00"
ORANGE = "#D55E00"
CRIMSON = "#B22222"
PURPLE = "#6A3D9A"
SLATE = "#4A5568"
LIGHT_GRAY = "#E2E8F0"
BG_SOFT = "#F8FAFC"


def make_rng(seed: int = 2026) -> np.random.Generator:
    """Create a deterministic NumPy random generator."""
    return np.random.default_rng(seed)


def apply_book_style() -> None:
    """Apply consistent publication-grade Matplotlib styling for all book figures."""
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFBFD",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": NAVY,
            "axes.labelsize": 9.8,
            "axes.labelcolor": "#1E293B",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.7,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.fontsize": 8.2,
            "font.family": "DejaVu Sans",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, path: Path, dpi: int = 300) -> Path:
    """Save figure safely to disk with anti-overlap spacing and close it."""
    import matplotlib.ticker as mticker

    axes = [ax for ax in fig.axes if ax.get_xlabel() or ax.get_ylabel()]
    # Fix tight colorbar / tick-label overlaps on multi-panel figures automatically
    if len(fig.axes) >= 3:
        n_cols = max(ax.get_subplotspec().get_gridspec().ncols for ax in fig.axes if ax.get_subplotspec() is not None)
        if n_cols >= 3:
            # Remove redundant interior "Pixel Row" y-labels so colorbars have crisp breathing room
            for ax in fig.axes:
                sp = ax.get_subplotspec()
                if sp is not None and sp.colspan.start > 0 and ax.get_ylabel() == "Pixel Row":
                    ax.set_ylabel("")
            fig.subplots_adjust(wspace=0.52, hspace=0.38)
        elif n_cols == 2:
            fig.subplots_adjust(wspace=0.34, hspace=0.36)
    for ax in axes:
        xl = ax.get_xlabel().lower()
        if "longitude" in xl:
            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
            ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
            ax.tick_params(axis="x", labelsize=7.8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white", pad_inches=0.16)
    plt.close(fig)
    return path


def build_grid_gdf(
    bounds: tuple[float, float, float, float],
    nx: int,
    ny: int,
    crs: str = "EPSG:4326",
    id_prefix: str = "C",
) -> gpd.GeoDataFrame:
    """Build a regular rectangular polygon grid inside bounds=(minx, miny, maxx, maxy)."""
    minx, miny, maxx, maxy = bounds
    xs = np.linspace(minx, maxx, nx + 1)
    ys = np.linspace(miny, maxy, ny + 1)
    polys: list[Polygon] = []
    rows: list[int] = []
    cols: list[int] = []
    ids: list[str] = []
    idx = 0
    for r in range(ny):
        for c in range(nx):
            polys.append(
                Polygon(
                    [
                        (xs[c], ys[r]),
                        (xs[c + 1], ys[r]),
                        (xs[c + 1], ys[r + 1]),
                        (xs[c], ys[r + 1]),
                    ]
                )
            )
            rows.append(r)
            cols.append(c)
            ids.append(f"{id_prefix}-{idx + 1:03d}")
            idx += 1
    return gpd.GeoDataFrame(
        {"cell_id": ids, "row": rows, "col": cols}, geometry=polys, crs=crs
    )


def queen_weights_matrix(ny: int, nx: int, row_standardize: bool = True) -> np.ndarray:
    """Construct a Queen contiguity spatial weights matrix for a ny x nx raster grid."""
    n = ny * nx
    W = np.zeros((n, n), dtype=float)
    for r in range(ny):
        for c in range(nx):
            i = r * nx + c
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < ny and 0 <= nc < nx:
                        W[i, nr * nx + nc] = 1.0
    if row_standardize:
        rs = W.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1.0
        W = W / rs
    return W


def global_morans_i(
    values: np.ndarray, W: np.ndarray, permutations: int = 499, seed: int = 2026
) -> dict[str, float]:
    """Compute Global Moran's I statistic with permutation-based pseudo p-value."""
    x = np.asarray(values, dtype=float).ravel()
    n = x.size
    z = x - x.mean()
    denom = float(np.sum(z**2))
    S0 = float(np.sum(W))
    if denom == 0.0 or S0 == 0.0:
        return {"I": 0.0, "expected_I": -1.0 / max(n - 1, 1), "z_score": 0.0, "p_sim": 1.0}
    I_obs = float((n / S0) * (z @ W @ z) / denom)
    rng = make_rng(seed)
    sims = np.empty(permutations, dtype=float)
    for k in range(permutations):
        zp = rng.permutation(z)
        sims[k] = (n / S0) * (zp @ W @ zp) / denom
    sim_mean = float(sims.mean())
    sim_std = float(sims.std(ddof=1)) if permutations > 1 else 1.0
    z_score = (I_obs - sim_mean) / sim_std if sim_std > 0 else 0.0
    p_sim = float((np.sum(np.abs(sims - sim_mean) >= abs(I_obs - sim_mean)) + 1) / (permutations + 1))
    return {
        "I": round(I_obs, 4),
        "expected_I": round(-1.0 / (n - 1), 4),
        "z_score": round(z_score, 3),
        "p_sim": round(p_sim, 4),
    }


def local_morans_i(
    values: np.ndarray, W: np.ndarray, permutations: int = 199, alpha: float = 0.05, seed: int = 2026
) -> dict[str, np.ndarray]:
    """Compute Local Moran's I_i (LISA) values, pseudo p-values, and cluster quadrants."""
    x = np.asarray(values, dtype=float).ravel()
    n = x.size
    z = x - x.mean()
    m2 = float(np.sum(z**2) / n)
    if m2 == 0.0:
        return {
            "Ii": np.zeros(n),
            "lag_z": np.zeros(n),
            "p_sim": np.ones(n),
            "cluster": np.array(["Not Significant"] * n),
        }
    lag_z = W @ z
    Ii = (z / m2) * lag_z
    rng = make_rng(seed)
    exceed = np.zeros(n, dtype=float)
    for _ in range(permutations):
        perm = rng.permutation(z)
        lag_p = W @ perm
        Ii_p = (z / m2) * lag_p
        exceed += (np.abs(Ii_p) >= np.abs(Ii)).astype(float)
    p_sim = (exceed + 1.0) / (permutations + 1.0)
    labels = np.full(n, "Not Significant", dtype=object)
    sig = p_sim <= alpha
    labels[sig & (z >= 0) & (lag_z >= 0)] = "HH (High-High)"
    labels[sig & (z < 0) & (lag_z < 0)] = "LL (Low-Low)"
    labels[sig & (z >= 0) & (lag_z < 0)] = "HL (High-Low)"
    labels[sig & (z < 0) & (lag_z >= 0)] = "LH (Low-High)"
    return {"Ii": Ii, "lag_z": lag_z, "p_sim": p_sim, "cluster": labels}


def lee_speckle_filter(img: np.ndarray, window: int = 5, enl: float = 4.4) -> np.ndarray:
    """Apply classic Lee adaptive speckle filter in linear intensity space."""
    arr = np.asarray(img, dtype=float)
    mean = uniform_filter(arr, size=window, mode="reflect")
    mean_sq = uniform_filter(arr**2, size=window, mode="reflect")
    var = np.maximum(mean_sq - mean**2, 0.0)
    cu = 1.0 / np.sqrt(max(enl, 1e-6))
    noise_var = (mean * cu) ** 2
    weight = np.clip((var - noise_var) / np.maximum(var, 1e-12), 0.0, 1.0)
    return mean + weight * (arr - mean)


def compute_slope_deg(dem: np.ndarray, cell_size_m: float = 30.0) -> np.ndarray:
    """Compute terrain slope in degrees from a 2D elevation grid."""
    gy, gx = np.gradient(dem, cell_size_m)
    return np.degrees(np.arctan(np.sqrt(gx**2 + gy**2)))


def normalize_percentile(
    arr: np.ndarray, p_low: float = 2.0, p_high: float = 98.0
) -> tuple[np.ndarray, dict[str, float]]:
    """Robust percentile min-max normalization returning normalized array and sidecar stats."""
    lo = float(np.nanpercentile(arr, p_low))
    hi = float(np.nanpercentile(arr, p_high))
    span = max(hi - lo, 1e-9)
    norm = np.clip((arr - lo) / span, 0.0, 1.0)
    stats = {"method": "percentile_minmax", "p_low": p_low, "p_high": p_high, "lo": round(lo, 6), "hi": round(hi, 6)}
    return norm, stats


def normalize_zscore(arr: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Z-score standardization returning standardized array and sidecar stats."""
    mu = float(np.nanmean(arr))
    sigma = float(np.nanstd(arr))
    sigma = max(sigma, 1e-9)
    norm = (arr - mu) / sigma
    stats = {"method": "zscore", "mean": round(mu, 6), "std": round(sigma, 6)}
    return norm, stats


def write_json_sidecar(data: dict[str, Any], path: Path) -> Path:
    """Persist metadata or normalization statistics as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[float, dict[str, np.ndarray]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bin statistics."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=float).ravel(), 1e-6, 1 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_conf = np.zeros(n_bins)
    bin_acc = np.zeros(n_bins)
    bin_count = np.zeros(n_bins, dtype=int)
    ece = 0.0
    n = yt.size
    for b in range(n_bins):
        if b < n_bins - 1:
            mask = (yp >= bins[b]) & (yp < bins[b + 1])
        else:
            mask = (yp >= bins[b]) & (yp <= bins[b + 1])
        cnt = int(mask.sum())
        bin_count[b] = cnt
        if cnt > 0:
            bin_conf[b] = float(yp[mask].mean())
            bin_acc[b] = float(yt[mask].mean())
            ece += (cnt / n) * abs(bin_acc[b] - bin_conf[b])
    return float(ece), {
        "bin_centers": 0.5 * (bins[:-1] + bins[1:]),
        "bin_conf": bin_conf,
        "bin_acc": bin_acc,
        "bin_count": bin_count,
    }


def temperature_scale_probs(y_true: np.ndarray, logits: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit post-hoc temperature scalar T > 0 minimizing binary negative log-likelihood."""
    yt = np.asarray(y_true, dtype=float).ravel()
    lg = np.asarray(logits, dtype=float).ravel()

    def nll(t_arr: np.ndarray) -> float:
        t = float(t_arr[0])
        p = 1.0 / (1.0 + np.exp(-np.clip(lg / t, -30, 30)))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))

    res = minimize(nll, x0=np.array([1.0]), bounds=[(0.1, 10.0)], method="L-BFGS-B")
    t_opt = float(res.x[0])
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(lg / t_opt, -30, 30)))
    return t_opt, p_cal


def empirical_bayes_smooth(cases: np.ndarray, pop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Marshall's global Empirical Bayes rate smoother for small-area epidemiology."""
    c = np.asarray(cases, dtype=float)
    p = np.maximum(np.asarray(pop, dtype=float), 1.0)
    raw_rate = c / p
    mu = float(c.sum() / p.sum())
    n_bar = float(p.mean())
    s2 = float(np.sum(p * (raw_rate - mu) ** 2) / p.sum())
    tau2 = max(s2 - mu / n_bar, 0.0)
    if tau2 == 0.0:
        return raw_rate, np.full_like(raw_rate, mu)
    weights = tau2 / (tau2 + mu / p)
    smoothed = weights * raw_rate + (1.0 - weights) * mu
    return raw_rate, smoothed


def shannon_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute binary predictive entropy in bits."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-9, 1.0 - 1e-9)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def gini_coefficient(values: np.ndarray) -> float:
    """Compute Gini inequality coefficient for non-negative values."""
    arr = np.sort(np.maximum(np.asarray(values, dtype=float).ravel(), 0.0))
    total = float(arr.sum())
    if arr.size == 0 or total == 0.0:
        return 0.0
    idx = np.arange(1, arr.size + 1, dtype=float)
    return float((2.0 * np.sum(idx * arr) / (arr.size * total)) - (arr.size + 1.0) / arr.size)


def lorenz_curve(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return cumulative population share and cumulative resource share for Lorenz curve."""
    arr = np.sort(np.maximum(np.asarray(values, dtype=float).ravel(), 0.0))
    total = float(arr.sum())
    x = np.concatenate([[0.0], np.linspace(0.0, 1.0, arr.size + 1)[1:]])
    y = np.concatenate([[0.0], np.cumsum(arr) / total]) if total > 0 else x.copy()
    return x, y
