"""South Asia winter cold waves, snowfall, moisture transport, ventilation & climate modes (Figs. 1-5).

Consumes the verified 46-winter (1980-2025 DJFM, 184 snapshots) ARCO-ERA5 outputs:
  - data/processed/sa_djfm_era5_1980_2025.nc
  - data/processed/sa_eurasia_wave_1980_2025.nc
  - data/processed/sa_regional_djfm_1980_2025.csv
plus the shared public NOAA/CPC/PSL/BoM climate indices.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import gaussian_filter
from scipy.stats import kendalltau, theilslopes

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
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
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
FIG_DIR.mkdir(parents=True, exist_ok=True)

IDX_MONTHLY = Path(
    "/Users/venu/Library/CloudStorage/GoogleDrive-venux4@gmail.com/My Drive/"
    "Publishing/Working/Global-AR-Climate-Modes-JGR/data/raw/indices/monthly_climate_indices.csv"
)

REGIONS = {
    "Kashmir_WH": (32.5, 36.5, 73.0, 77.5, "#1a365d"),
    "HinduKush_Pak": (30.0, 36.5, 67.0, 73.0, "#6b46c1"),
    "NW_India_IGP": (25.0, 32.5, 72.0, 82.0, "#c53030"),
    "Central_IGP": (23.0, 29.0, 82.0, 90.0, "#dd6b20"),
    "Central_E_Him": (26.5, 31.5, 77.5, 92.0, "#2f855a"),
}
REG_ORDER = ["Kashmir_WH", "HinduKush_Pak", "NW_India_IGP", "Central_IGP", "Central_E_Him"]
MODES = [("nao", "NAO", 0.5), ("ao", "AO", 0.5), ("nino34", "ENSO", 0.5), ("dmi", "IOD", 0.2), ("pna", "PNA", 0.5)]


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _setup_sa(ax) -> None:
    ax.set_extent([55, 100, 10, 45], crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.65, color="#222222")
    ax.add_feature(cfeature.BORDERS, linewidth=0.45, edgecolor="#444444", alpha=0.80)
    gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="#888888", alpha=0.45, linestyle="--")
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {"size": 6.8}; gl.ylabel_style = {"size": 6.8}


def _setup_eu(ax) -> None:
    ax.set_extent([-20, 110, 15, 72], crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.58, color="#222222")
    ax.add_feature(cfeature.BORDERS, linewidth=0.32, edgecolor="#555555", alpha=0.70)
    gl = ax.gridlines(draw_labels=True, linewidth=0.32, color="#888888", alpha=0.42, linestyle="--")
    gl.top_labels = False; gl.right_labels = False
    gl.xlabel_style = {"size": 6.5}; gl.ylabel_style = {"size": 6.5}


def _inset_cbar(fig, im, ax, label: str, orientation: str = "horizontal", pad: float = 0.20) -> None:
    if orientation == "horizontal":
        cax = ax.inset_axes([0.05, -pad, 0.90, 0.055])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    else:
        cax = ax.inset_axes([1.03, 0.05, 0.032, 0.90])
        cb = fig.colorbar(im, cax=cax, orientation="vertical")
    cb.set_label(label, fontsize=7.4)
    cb.ax.tick_params(labelsize=6.9)


def main() -> None:
    sa = xr.open_dataset(DATA_DIR / "sa_djfm_era5_1980_2025.nc")
    eu = xr.open_dataset(DATA_DIR / "sa_eurasia_wave_1980_2025.nc")
    df = pd.read_csv(DATA_DIR / "sa_regional_djfm_1980_2025.csv")
    mi = pd.read_csv(IDX_MONTHLY)
    df = df.merge(mi, on=["year", "month"], how="left")

    lat, lon = sa["lat"].values, sa["lon"].values
    elat, elon = eu["lat"].values, eu["lon"].values
    times = pd.to_datetime(sa["time"].values)
    idx_t = pd.DataFrame({"year": times.year, "month": times.month}).merge(mi, on=["year", "month"], how="left")

    # --- Fig. 1: South Asia Winter (DJFM) Climatology ---
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(left=0.06, right=0.95, top=0.90, bottom=0.09, hspace=0.44, wspace=0.20)

    specs = [
        ("t2m_c", "RdYlBu_r", -15, 25, "(a) Mean Winter 2 m Temperature (°C)", "T2m (°C)"),
        ("sf_mm_h", "Blues", 0, float(np.nanpercentile(sa["sf_mm_h"].mean("time").values, 99)), "(b) Mean Winter Snowfall (mm h⁻¹)", "Snowfall (mm w.e. h⁻¹)"),
        ("blh", "viridis", 0, float(np.nanpercentile(sa["blh"].mean("time").values, 98)), "(c) Mean 00 UTC Boundary Layer Height (m)", "BLH (m)"),
        ("vc", "plasma", 0, float(np.nanpercentile(sa["vc"].mean("time").values, 98)), "(d) Ventilation Coefficient (BLH × Wind₁₀)", "VC (m² s⁻¹)"),
    ]
    for ax, (vn, cmap, vmin, vmax, title, cbl) in zip(axes.flat, specs):
        _setup_sa(ax)
        fld = sa[vn].mean("time").values
        im = ax.pcolormesh(lon, lat, fld, transform=ccrs.PlateCarree(), cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
        if vn == "t2m_c":
            for rn, (la0, la1, lo0, lo1, col) in REGIONS.items():
                rect = mpatches.Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, edgecolor=col, lw=1.4, transform=ccrs.PlateCarree())
                ax.add_patch(rect)
        ax.set_title(title, pad=6)
        _inset_cbar(fig, im, ax, cbl, pad=0.19)
    fig.suptitle("South Asia Winter (DJFM) Climatology: Cold, Snowfall & Pollution-Trapping Conditions (1980–2025)", fontsize=12.0, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig1_sa_winter_climatology.png", dpi=300)
    plt.close(fig)

    # --- Fig. 2: Spatio-Temporal Trends & Monthly Cycle ---
    months = [12, 1, 2, 3]; mlabs = ["Dec", "Jan", "Feb", "Mar"]
    trend_rows = []
    for rn in REG_ORDER:
        sub = df[df["region"] == rn].groupby("year")[["t2m_c", "sf_mm_h", "vc_m2_s", "ivt", "stag_pct"]].mean().reset_index()
        yrs = sub["year"].values.astype(float)
        row = {"region": rn, "mean_t2m": round(float(sub["t2m_c"].mean()), 2), "mean_sf": round(float(sub["sf_mm_h"].mean()), 4), "mean_vc": round(float(sub["vc_m2_s"].mean()), 1), "mean_stag_pct": round(float(sub["stag_pct"].mean()), 1)}
        for col in ["t2m_c", "sf_mm_h", "vc_m2_s", "stag_pct"]:
            res = theilslopes(sub[col].values, yrs)
            _, pv = kendalltau(yrs, sub[col].values)
            row[f"{col}_slope_dec"] = round(float(res.slope * 10.0), 4)
            row[f"{col}_p"] = float(f"{pv:.3g}")
        trend_rows.append(row)
    t_df = pd.DataFrame(trend_rows)
    t_df.to_csv(DATA_DIR / "table_sa_46yr_trends.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    fig.subplots_adjust(left=0.07, right=0.92, top=0.89, bottom=0.10, hspace=0.40, wspace=0.30)

    # (a) Region x Month stagnation (%)
    ax = axes[0, 0]
    mat = np.array([[df[(df["region"] == rn) & (df["month"] == m)]["stag_pct"].mean() for m in months] for rn in REG_ORDER])
    im = ax.imshow(mat, origin="upper", aspect="auto", cmap="YlOrRd")
    for ri in range(len(REG_ORDER)):
        for mi_i in range(4):
            v = mat[ri, mi_i]
            ax.text(mi_i, ri, f"{v:.1f}%", ha="center", va="center", fontsize=7.6, color="white" if v > 92.0 else "#111111", fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(mlabs)
    ax.set_yticks(range(len(REG_ORDER))); ax.set_yticklabels([r.replace("_", " ") for r in REG_ORDER], fontsize=7.8)
    ax.set_title("(a) Region × Month: Severe Stagnation (%)", pad=6)
    _inset_cbar(fig, im, ax, "BLH<250 m & Wind<3 m s⁻¹ (%)", orientation="vertical")

    # (b) Kashmir annual snowfall
    ax = axes[0, 1]
    k_ann = df[df["region"] == "Kashmir_WH"].groupby("year")["sf_mm_h"].mean().reset_index()
    res = theilslopes(k_ann["sf_mm_h"].values, k_ann["year"].values.astype(float))
    _, pv = kendalltau(k_ann["year"].values.astype(float), k_ann["sf_mm_h"].values)
    ax.plot(k_ann["year"], k_ann["sf_mm_h"], "o-", lw=1.2, ms=3.2, color="#2b6cb0", alpha=0.8)
    ax.plot(k_ann["year"], res.intercept + res.slope * k_ann["year"], "--", lw=2.0, color="#c53030", label=f"Theil–Sen: {res.slope*10:+.4f} dec⁻¹ (p={pv:.3g})")
    ax.set_ylabel("Mean Snowfall (mm h⁻¹)")
    ax.set_title("(b) Kashmir_WH Annual Snowfall (1980–2025)", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax); ax.legend(fontsize=7.3)

    # (c) NW_India_IGP T2m
    ax = axes[1, 0]
    i_ann = df[df["region"] == "NW_India_IGP"].groupby("year")["t2m_c"].mean().reset_index()
    res = theilslopes(i_ann["t2m_c"].values, i_ann["year"].values.astype(float))
    _, pv = kendalltau(i_ann["year"].values.astype(float), i_ann["t2m_c"].values)
    ax.plot(i_ann["year"], i_ann["t2m_c"], "o-", lw=1.2, ms=3.2, color="#c53030", alpha=0.8)
    ax.plot(i_ann["year"], res.intercept + res.slope * i_ann["year"], "--", lw=2.0, color="#1a365d", label=f"Theil–Sen: {res.slope*10:+.2f} °C dec⁻¹ (p={pv:.3g})")
    ax.set_ylabel("Mean 00 UTC T2m (°C)"); ax.set_xlabel("Year")
    ax.set_title("(c) NW India / IGP Winter T2m (1980–2025)", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax); ax.legend(fontsize=7.3)

    # (d) NW_India_IGP Ventilation Coefficient
    ax = axes[1, 1]
    v_ann = df[df["region"] == "NW_India_IGP"].groupby("year")["vc_m2_s"].mean().reset_index()
    res = theilslopes(v_ann["vc_m2_s"].values, v_ann["year"].values.astype(float))
    _, pv = kendalltau(v_ann["year"].values.astype(float), v_ann["vc_m2_s"].values)
    ax.plot(v_ann["year"], v_ann["vc_m2_s"], "o-", lw=1.2, ms=3.2, color="#2f855a", alpha=0.8)
    ax.plot(v_ann["year"], res.intercept + res.slope * v_ann["year"], "--", lw=2.0, color="#dd6b20", label=f"Theil–Sen: {res.slope*10:+.1f} m² s⁻¹ dec⁻¹ (p={pv:.3g})")
    ax.set_ylabel("Mean VC (m² s⁻¹)"); ax.set_xlabel("Year")
    ax.set_title("(d) NW India / IGP Ventilation Coeff. (1980–2025)", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax); ax.legend(fontsize=7.3)

    fig.suptitle("Spatio-Temporal Stagnation & 46-Year Winter Trends Across South Asia (1980–2025)", fontsize=12.2, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig2_sa_spatiotemporal_trends.png", dpi=300)
    plt.close(fig)

    # --- Fig. 3: Composite Contrast (Extreme Kashmir Snow minus Dry/Stagnant IGP) ---
    k_sf = df[df["region"] == "Kashmir_WH"].reset_index(drop=True)["sf_mm_h"].values
    i_vc = df[df["region"] == "NW_India_IGP"].reset_index(drop=True)["vc_m2_s"].values
    hi_snow = np.flatnonzero(k_sf >= np.percentile(k_sf, 75))
    lo_snow = np.flatnonzero(k_sf <= np.percentile(k_sf, 25))
    stagnant = np.flatnonzero(i_vc <= np.percentile(i_vc, 25))

    d_t2m = sa["t2m_c"].values[hi_snow].mean(0) - sa["t2m_c"].values[lo_snow].mean(0)
    d_tcwv = sa["tcwv"].values[hi_snow].mean(0) - sa["tcwv"].values[lo_snow].mean(0)
    d_msl = gaussian_filter(sa["msl_hpa"].values[hi_snow].mean(0) - sa["msl_hpa"].values[lo_snow].mean(0), sigma=1.0)
    d_ivu = sa["ivu"].values[hi_snow].mean(0) - sa["ivu"].values[lo_snow].mean(0)
    d_ivv = sa["ivv"].values[hi_snow].mean(0) - sa["ivv"].values[lo_snow].mean(0)
    d_vc = sa["vc"].values[hi_snow].mean(0) - sa["vc"].values[stagnant].mean(0)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(left=0.04, right=0.96, top=0.84, bottom=0.18, wspace=0.16)

    ax = axes[0]; _setup_sa(ax)
    vl = max(3.0, float(np.nanpercentile(np.abs(d_tcwv), 99)))
    im = ax.pcolormesh(lon, lat, d_tcwv, transform=ccrs.PlateCarree(), cmap="BrBG", vmin=-vl, vmax=vl, shading="auto")
    cs = ax.contour(lon, lat, d_msl, levels=[-8, -6, -4, -2, 2, 4, 6], transform=ccrs.PlateCarree(), colors="#111111", lw=0.7)
    ax.clabel(cs, inline=True, fontsize=6.0, fmt="%+d")
    qs = 8
    ax.quiver(lon[::qs], lat[::qs], d_ivu[::qs, ::qs], d_ivv[::qs, ::qs], transform=ccrs.PlateCarree(), scale=900, width=0.0028, color="#1a202c")
    ax.set_title("(a) Extreme Snow − Dry: ΔTCWV, ΔMSL & ΔIVT", pad=6)
    _inset_cbar(fig, im, ax, "Δ TCWV (kg m⁻²)", pad=0.22)

    ax = axes[1]; _setup_sa(ax)
    vl2 = max(2.0, float(np.nanpercentile(np.abs(d_t2m), 99)))
    im2 = ax.pcolormesh(lon, lat, d_t2m, transform=ccrs.PlateCarree(), cmap="RdBu_r", vmin=-vl2, vmax=vl2, shading="auto")
    ax.set_title("(b) Extreme Snow − Dry: ΔT2m (°C)", pad=6)
    _inset_cbar(fig, im2, ax, "Δ T2m (°C)", pad=0.22)

    ax = axes[2]; _setup_sa(ax)
    vl3 = max(100.0, float(np.nanpercentile(np.abs(d_vc), 98)))
    im3 = ax.pcolormesh(lon, lat, d_vc, transform=ccrs.PlateCarree(), cmap="PRGn", vmin=-vl3, vmax=vl3, shading="auto")
    ax.set_title("(c) Active WD Snow − IGP Stagnation: ΔVC", pad=6)
    _inset_cbar(fig, im3, ax, "Δ Ventilation Coeff. (m² s⁻¹)", pad=0.22)

    fig.suptitle("Physical Mechanisms of Extreme Kashmir Snowfall vs. IGP Stagnation (ERA5, 1980–2025)", fontsize=12.2, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig3_wd_snow_vs_stagnation_composites.png", dpi=300)
    plt.close(fig)

    # --- Fig. 4: Climate Mode Modulation (NAO, AO, ENSO, IOD, PNA) ---
    m_rows = []
    for col, lbl, th in MODES:
        ksub = df[df["region"] == "Kashmir_WH"]
        isub = df[df["region"] == "NW_India_IGP"]
        kp, kn = ksub[ksub[col] >= th], ksub[ksub[col] <= -th]
        ip, in_ = isub[isub[col] >= th], isub[isub[col] <= -th]
        m_rows.append(
            {
                "mode": lbl,
                "n_pos": int(len(kp)),
                "n_neg": int(len(kn)),
                "kash_d_sf_pct": round(100.0 * (kp["sf_mm_h"].mean() - kn["sf_mm_h"].mean()) / max(1e-6, ksub["sf_mm_h"].mean()), 1),
                "kash_d_ivt_pct": round(100.0 * (kp["ivt"].mean() - kn["ivt"].mean()) / max(1e-6, ksub["ivt"].mean()), 1),
                "kash_d_t2m": round(float(kp["t2m_c"].mean() - kn["t2m_c"].mean()), 2),
                "igp_d_t2m": round(float(ip["t2m_c"].mean() - in_["t2m_c"].mean()), 2),
                "igp_d_vc_pct": round(100.0 * (ip["vc_m2_s"].mean() - in_["vc_m2_s"].mean()) / max(1e-6, isub["vc_m2_s"].mean()), 1),
            }
        )
    mdf = pd.DataFrame(m_rows)
    mdf.to_csv(DATA_DIR / "table_sa_climate_mode_effects.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.7))
    fig.subplots_adjust(left=0.06, right=0.96, top=0.83, bottom=0.16, wspace=0.30)
    xm = np.arange(len(mdf)); w = 0.36

    ax = axes[0]
    ax.axhline(0, color="#333333", lw=0.8)
    ax.bar(xm - w / 2, mdf["kash_d_sf_pct"], width=w, color="#2b6cb0", edgecolor="#222222", lw=0.45, label="Kashmir Snowfall (%)")
    ax.bar(xm + w / 2, mdf["kash_d_ivt_pct"], width=w, color="#63b3ed", edgecolor="#222222", lw=0.45, label="Kashmir IVT (%)")
    ax.set_xticks(xm); ax.set_xticklabels(mdf["mode"])
    ax.set_ylabel("Relative Change (Pos − Neg, %)")
    ax.set_title("(a) Kashmir Snowfall & IVT Modulation", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax); ax.legend(fontsize=7.3)

    ax = axes[1]
    ax.axhline(0, color="#333333", lw=0.8)
    ax.bar(xm - w / 2, mdf["kash_d_t2m"], width=w, color="#1a365d", edgecolor="#222222", lw=0.45, label="Kashmir ΔT2m (°C)")
    ax.bar(xm + w / 2, mdf["igp_d_t2m"], width=w, color="#c53030", edgecolor="#222222", lw=0.45, label="NW India IGP ΔT2m (°C)")
    ax.set_xticks(xm); ax.set_xticklabels(mdf["mode"])
    ax.set_ylabel("Δ T2m (Pos − Neg, °C)")
    ax.set_title("(b) Winter Cold-Wave Temperature Shift", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax); ax.legend(fontsize=7.3)

    ax = axes[2]
    ax.axhline(0, color="#333333", lw=0.8)
    ax.bar(xm, mdf["igp_d_vc_pct"], width=0.52, color=["#2f855a" if v > 0 else "#c53030" for v in mdf["igp_d_vc_pct"]], edgecolor="#222222", lw=0.45)
    ax.set_xticks(xm); ax.set_xticklabels(mdf["mode"])
    ax.set_ylabel("IGP Ventilation Coeff. Change (%)")
    ax.set_title("(c) NW India IGP Ventilation (Pos − Neg)", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax)

    fig.suptitle("Climate-Mode Modulation of Kashmir Snowfall, Cold Waves & IGP Ventilation (1980–2025 DJFM)", fontsize=12.0, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig4_climate_modes_sa_winter.png", dpi=300)
    plt.close(fig)

    # --- Fig. 5: Eurasian Wave-Train Composites (20W-110E, 15N-72N) ---
    eu_specs = [
        ("nao", 0.5, "(a) NAO+ − NAO−: Wave Train & IVT"),
        ("ao", 0.5, "(b) AO+ − AO−: Polar Vortex & Jet"),
        ("nino34", 0.5, "(c) El Niño − La Niña: Subtropical Moisture"),
        ("kash_snow", None, "(d) Extreme Kashmir Snow − Dry"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.09, hspace=0.48, wspace=0.18)

    for ax, (col, th, title) in zip(axes.flat, eu_specs):
        _setup_eu(ax)
        if col == "kash_snow":
            mp, mn = hi_snow, lo_snow
        else:
            v = idx_t[col].values
            mp = np.flatnonzero(np.isfinite(v) & (v >= th))
            mn = np.flatnonzero(np.isfinite(v) & (v <= -th))
        dm = gaussian_filter(eu["msl_hpa"].values[mp].mean(0) - eu["msl_hpa"].values[mn].mean(0), sigma=1.1)
        dt = gaussian_filter(eu["tcwv"].values[mp].mean(0) - eu["tcwv"].values[mn].mean(0), sigma=1.0)
        du = eu["ivu"].values[mp].mean(0) - eu["ivu"].values[mn].mean(0)
        dv = eu["ivv"].values[mp].mean(0) - eu["ivv"].values[mn].mean(0)
        vl = max(2.0, float(np.nanpercentile(np.abs(dt), 99)))
        im = ax.pcolormesh(elon, elat, dt, transform=ccrs.PlateCarree(), cmap="BrBG", vmin=-vl, vmax=vl, shading="auto")
        cs = ax.contour(elon, elat, dm, levels=[-16, -12, -8, -4, 4, 8, 12, 16], transform=ccrs.PlateCarree(), colors="#111111", linewidths=0.72)
        ax.clabel(cs, inline=True, fontsize=6.0, fmt="%+d")
        qs = 4
        ax.quiver(elon[::qs], elat[::qs], du[::qs, ::qs], dv[::qs, ::qs], transform=ccrs.PlateCarree(), scale=1200, width=0.0024, color="#1a202c")
        ax.set_title(f"{title} (n+={len(mp)}, n−={len(mn)})", pad=6)
        _inset_cbar(fig, im, ax, "Δ TCWV (kg m⁻²); ΔMSL (hPa) & ΔIVT", pad=0.19)

    fig.suptitle("Eurasian–Arabian Sea Wave-Train & Moisture-Corridor Drivers of South Asian Winters", fontsize=12.2, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig5_eurasian_wave_train_composites.png", dpi=300)
    plt.close(fig)

    print("=== 46-yr Trends ===")
    print(t_df.to_string(index=False))
    print("\n=== Climate Mode Effects (Pos - Neg) ===")
    print(mdf.to_string(index=False))
    print("\nSaved fig1-fig5")


if __name__ == "__main__":
    main()
