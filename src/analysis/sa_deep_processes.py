"""Deeper physical process attribution & Dec 2026 vertical soundings (Figs. 8 & 9).

Computes from verified data on disk:
  1. Finite-difference Moisture Flux Convergence (MFC = -div(IVT), kg m-2 d-1 eq.)
     from sa_djfm_era5_1980_2025.nc.
  2. Standardized Cohen's d effect sizes contrasting:
       - Extreme Kashmir Snow (Q4) vs. Dry Kashmir (Q1)
       - Severe IGP Stagnation (Q1 VC) vs. Well-Ventilated IGP (Q4 VC)
  3. Fractional variance decomposition of Ventilation Coefficient (log VC = log BLH + log Wind10).
  4. Real ECMWF pressure-level vertical profiles (1000-200 hPa) for Srinagar & Delhi
     across Pre-WD (23 Dec), Peak WD Snow (26 Dec), and Post-WD Cold Wave (30 Dec 2026).

Outputs:
  - figures/fig8_sa_deep_processes.png (300 dpi)
  - figures/fig9_dec2026_vertical_soundings.png (300 dpi)
  - data/processed/table_sa_cohens_d.csv
  - data/processed/sa_deep_processes_summary.json
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.9,
        "axes.titlesize": 9.9,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.7,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.75,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
    }
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/processed"
FIG_DIR = ROOT / "figures"
RAW_OM = ROOT / "data/raw/openmeteo"


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 5 or len(b) < 5:
        return np.nan
    sp = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    return 0.0 if sp <= 1e-12 else float((np.mean(a) - np.mean(b)) / sp)


def _compute_mfc(ivu: np.ndarray, ivv: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Compute horizontal moisture flux convergence -div(IVU, IVV) in mm day-1."""
    r_earth = 6.371e6
    dlat = np.radians(np.abs(lat[1] - lat[0]))
    dlon = np.radians(np.abs(lon[1] - lon[0]))
    dy = r_earth * dlat
    # lat descending (north -> south)
    lat_asc = lat[0] < lat[-1]
    cos_lat = np.clip(np.cos(np.radians(lat))[:, None], 0.1, 1.0)
    dx = r_earth * cos_lat * dlon

    divu = np.gradient(ivu, axis=2) / dx[None, :, :]
    grad_y = np.gradient(ivv * cos_lat[None, :, :], axis=1) / dy
    if not lat_asc:
        grad_y = -grad_y
    divv = grad_y / cos_lat[None, :, :]
    # -(div) in kg m-2 s-1 -> * 86400 -> mm day-1
    return -(divu + divv) * 86400.0


def main() -> None:
    sa = xr.open_dataset(DATA_DIR / "sa_djfm_era5_1980_2025.nc")
    df = pd.read_csv(DATA_DIR / "sa_regional_djfm_1980_2025.csv")
    lat, lon = sa["lat"].values, sa["lon"].values

    mfc = _compute_mfc(sa["ivu"].values, sa["ivv"].values, lat, lon)
    # Regional MFC for Kashmir_WH and NW_India_IGP
    km = np.ix_((lat >= 32.5) & (lat <= 36.5), (lon >= 73.0) & (lon <= 77.5))
    im = np.ix_((lat >= 25.0) & (lat <= 32.5), (lon >= 72.0) & (lon <= 82.0))
    k_mfc = np.array([float(np.nanmean(mfc[i][km])) for i in range(mfc.shape[0])])
    i_mfc = np.array([float(np.nanmean(mfc[i][im])) for i in range(mfc.shape[0])])

    kdf = df[df["region"] == "Kashmir_WH"].reset_index(drop=True).copy()
    kdf["mfc_mm_d"] = k_mfc
    idf = df[df["region"] == "NW_India_IGP"].reset_index(drop=True).copy()
    idf["mfc_mm_d"] = i_mfc

    # Effect sizes
    hi_k = kdf["sf_mm_h"] >= kdf["sf_mm_h"].quantile(0.75)
    lo_k = kdf["sf_mm_h"] <= kdf["sf_mm_h"].quantile(0.25)
    lo_vc = idf["vc_m2_s"] <= idf["vc_m2_s"].quantile(0.25)
    hi_vc = idf["vc_m2_s"] >= idf["vc_m2_s"].quantile(0.75)

    vlist = [
        ("mfc_mm_d", "MFC (conv.)"),
        ("ivt", "IVT"),
        ("tcwv", "TCWV"),
        ("deg0l_m", "0°C Level"),
        ("t2m_c", "T2m"),
        ("msl_hpa", "MSL"),
        ("blh_m", "BLH"),
        ("wind10", "Wind₁₀"),
    ]
    d_rows = []
    for col, lbl in vlist:
        dk = _cohens_d(kdf.loc[hi_k, col].values, kdf.loc[lo_k, col].values)
        di = _cohens_d(idf.loc[lo_vc, col].values, idf.loc[hi_vc, col].values)
        d_rows.append({"driver": lbl, "kash_snow_d": round(dk, 2), "igp_stag_d": round(di, 2)})
    tab_d = pd.DataFrame(d_rows)
    tab_d.to_csv(DATA_DIR / "table_sa_cohens_d.csv", index=False)

    # Fractional variance decomposition of log(VC) = log(BLH) + log(Wind10)
    blh_pos = idf["blh_m"].clip(lower=1.0).values
    w_pos = idf["wind10"].clip(lower=0.1).values
    lb, lw = np.log(blh_pos), np.log(w_pos)
    lv = lb + lw
    var_v = float(np.var(lv))
    vc_decomp = {
        "blh_share_pct": round(100.0 * float(np.var(lb)) / var_v, 1),
        "wind_share_pct": round(100.0 * float(np.var(lw)) / var_v, 1),
        "cov_share_pct": round(100.0 * 2.0 * float(np.cov(lb, lw)[0, 1]) / var_v, 1),
    }

    # --- Fig. 8: Deep Process Attribution (MFC map + Cohen's d + VC decomposition) ---
    fig = plt.figure(figsize=(15.0, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 0.8], wspace=0.30, left=0.04, right=0.97, top=0.83, bottom=0.17)

    # (a) Extreme Kashmir Snow minus Dry MFC map
    ax1 = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())
    ax1.set_extent([55, 100, 10, 45], crs=ccrs.PlateCarree())
    ax1.coastlines(linewidth=0.62, color="#222222")
    ax1.add_feature(cfeature.BORDERS, linewidth=0.42, edgecolor="#444444", alpha=0.8)
    gl = ax1.gridlines(draw_labels=True, linewidth=0.32, color="#888888", alpha=0.4, linestyle="--")
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {"size": 6.6}; gl.ylabel_style = {"size": 6.6}
    dmfc = mfc[hi_k.values].mean(0) - mfc[lo_k.values].mean(0)
    vl = max(5.0, float(np.nanpercentile(np.abs(dmfc), 98)))
    im1 = ax1.pcolormesh(lon, lat, dmfc, transform=ccrs.PlateCarree(), cmap="BrBG", vmin=-vl, vmax=vl, shading="auto")
    ax1.set_title("(a) Snow − Dry: ΔMFC (mm day⁻¹)", pad=6)
    cax = ax1.inset_axes([0.05, -0.22, 0.90, 0.055])
    cb = fig.colorbar(im1, cax=cax, orientation="horizontal")
    cb.set_label("Δ MFC (mm day⁻¹; + = convergence)", fontsize=7.4)
    cb.ax.tick_params(labelsize=6.8)

    # (b) Cohen's d horizontal bar comparison
    ax2 = fig.add_subplot(gs[1])
    y = np.arange(len(tab_d)); h = 0.36
    ax2.axvline(0, color="#333333", lw=0.8)
    ax2.barh(y + h / 2, tab_d["kash_snow_d"], height=h, color="#2b6cb0", edgecolor="#222222", lw=0.4, label="Kashmir Snow (Q4−Q1)")
    ax2.barh(y - h / 2, tab_d["igp_stag_d"], height=h, color="#c53030", edgecolor="#222222", lw=0.4, label="IGP Stagnation (Q1−Q4 VC)")
    ax2.set_yticks(y); ax2.set_yticklabels(tab_d["driver"], fontsize=7.9)
    ax2.set_xlabel("Standardized Effect Size (Cohen's d)")
    ax2.set_title("(b) Driver Effect Sizes (Snow vs. Stagnation)", pad=6)
    ax2.grid(True, axis="x", alpha=0.28, linestyle="--"); _clean_spines(ax2)
    ax2.legend(fontsize=7.0, loc="lower right")

    # (c) Variance decomposition of log(VC) in NW_India_IGP
    ax3 = fig.add_subplot(gs[2])
    cats = ["BLH\nVariance", "Wind₁₀\nVariance", "2·Cov\n(BLH, W₁₀)"]
    vals = [vc_decomp["blh_share_pct"], vc_decomp["wind_share_pct"], vc_decomp["cov_share_pct"]]
    ax3.bar(cats, vals, color=["#805ad5", "#dd6b20", "#2f855a"], edgecolor="#222222", lw=0.45, width=0.58)
    for i, v in enumerate(vals):
        ax3.text(i, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax3.set_ylim(0, max(vals) + 14)
    ax3.set_ylabel("Share of Var(log VC) (%)")
    ax3.set_title("(c) IGP Ventilation Control", pad=6)
    ax3.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax3)

    fig.suptitle("Deeper Physical Process Drivers: Moisture Convergence, Effect Sizes & Ventilation Control (1980–2025)", fontsize=12.0, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig8_sa_deep_processes.png", dpi=300)
    plt.close(fig)

    # --- Fig. 9: Real Dec 2026 Vertical Pressure-Level Soundings (1000-200 hPa) ---
    vp = pd.read_csv(RAW_OM / "dec2026_vertical_profiles.csv")
    dates = [("2026-12-23", "Pre-WD (23 Dec)", "#dd6b20", "--"), ("2026-12-26", "Peak Snow (26 Dec)", "#2b6cb0", "-"), ("2026-12-30", "Cold Wave (30 Dec)", "#1a365d", ":")]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.2), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.96, top=0.83, bottom=0.14, wspace=0.16)
    for st, ls_marker in [("Srinagar", "o"), ("Delhi", "s")]:
        sub_st = vp[vp["station"] == st]
        for dt, lbl, col, ls in dates:
            s = sub_st[sub_st["date"] == dt].sort_values("level_hpa", ascending=False)
            lw = 2.1 if st == "Srinagar" else 1.4
            alpha = 0.95 if st == "Srinagar" else 0.72
            tag = f"{st} {lbl}" if st == "Srinagar" else f"Delhi {lbl}"
            axes[0].plot(s["temp_c"], s["level_hpa"], ls=ls, lw=lw, alpha=alpha, color=col, marker=ls_marker, ms=3.2, label=tag)
            axes[1].plot(s["rh_pct"], s["level_hpa"], ls=ls, lw=lw, alpha=alpha, color=col, marker=ls_marker, ms=3.2)
            axes[2].plot(s["wind_m_s"], s["level_hpa"], ls=ls, lw=lw, alpha=alpha, color=col, marker=ls_marker, ms=3.2)

    for ax, xl, ti in zip(
        axes,
        ["Temperature (°C)", "Relative Humidity (%)", "Wind Speed (m s⁻¹)"],
        ["(a) Vertical Temperature T(p)", "(b) Moisture Layer RH(p)", "(c) Subtropical Jet Wind(p)"],
    ):
        ax.set_xlabel(xl); ax.set_title(ti, pad=6)
        ax.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax)
    axes[0].set_ylim(1000, 200)
    axes[0].set_ylabel("Pressure Level (hPa)")
    axes[0].legend(fontsize=6.5, loc="upper right")
    fig.suptitle("Vertical Atmospheric Structure During Dec 2026 Kashmir Extreme WD (ECMWF 1000–200 hPa)", fontsize=12.0, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig9_dec2026_vertical_soundings.png", dpi=300)
    plt.close(fig)

    summary = {"vc_log_decomposition_pct": vc_decomp, "cohens_d": d_rows}
    (DATA_DIR / "sa_deep_processes_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Saved fig8 & fig9")


if __name__ == "__main__":
    main()
