"""Extreme climate-mode WD activity (Fig. 11) & topographical elevation controls (Fig. 12).

Uses verified 46-winter (1980-2025 DJFM, 184 snapshots) ARCO-ERA5 grids on disk:
  - data/processed/sa_djfm_era5_1980_2025.nc
  - data/processed/sa_eurasia_wave_1980_2025.nc
  - data/processed/sa_regional_djfm_1980_2025.csv
plus one lightweight static ERA5 geopotential_at_surface fetch (cached to data/processed/sa_era5_orography.nc).

Outputs:
  - figures/fig11_wd_extreme_climate_modes.png (300 dpi)
  - figures/fig12_topographical_elevation_controls.png (300 dpi, body-matched)
  - data/processed/table_sa_extreme_modes_wd.csv
  - data/processed/table_sa_topography.csv
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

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
ZARR_URL = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
IDX_MONTHLY = Path(
    "/Users/venu/Library/CloudStorage/GoogleDrive-venux4@gmail.com/My Drive/"
    "Publishing/Working/Global-AR-Climate-Modes-JGR/data/raw/indices/monthly_climate_indices.csv"
)


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _compute_mfc(ivu: np.ndarray, ivv: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    r_earth = 6.371e6
    dlat = np.radians(np.abs(lat[1] - lat[0]))
    dlon = np.radians(np.abs(lon[1] - lon[0]))
    dy = r_earth * dlat
    lat_asc = lat[0] < lat[-1]
    cos_lat = np.clip(np.cos(np.radians(lat))[:, None], 0.1, 1.0)
    dx = r_earth * cos_lat * dlon
    divu = np.gradient(ivu, axis=2) / dx[None, :, :]
    grad_y = np.gradient(ivv * cos_lat[None, :, :], axis=1) / dy
    if not lat_asc:
        grad_y = -grad_y
    divv = grad_y / cos_lat[None, :, :]
    return -(divu + divv) * 86400.0


def _load_orography(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cache = DATA_DIR / "sa_era5_orography.nc"
    if cache.exists():
        ds = xr.open_dataset(cache)
        return ds["elev_m"].values, ds["lsm"].values
    print("Fetching static ERA5 orography & land-sea mask (2020-01-01)...")
    zds = xr.open_zarr(ZARR_URL, consolidated=True)
    sub = zds[["geopotential_at_surface", "land_sea_mask"]].sel(time=pd.Timestamp("2020-01-01T00:00"))
    la_all, lo_all = zds["latitude"].values, zds["longitude"].values
    la_i = np.flatnonzero((la_all >= 10.0) & (la_all <= 45.0))[::2]
    lo_i = np.flatnonzero((lo_all >= 55.0) & (lo_all <= 100.0))[::2]
    elev = np.asarray(sub["geopotential_at_surface"].values, dtype=np.float32)[np.ix_(la_i, lo_i)] / 9.80665
    lsm = np.asarray(sub["land_sea_mask"].values, dtype=np.float32)[np.ix_(la_i, lo_i)]
    zds.close()
    out = xr.Dataset(
        {"elev_m": (("lat", "lon"), elev), "lsm": (("lat", "lon"), lsm)},
        coords={"lat": lat, "lon": lon},
        attrs={"source": "ARCO-ERA5 static fields from 2020-01-01T00:00"},
    )
    out.to_netcdf(cache)
    return elev, lsm


def main() -> None:
    sa = xr.open_dataset(DATA_DIR / "sa_djfm_era5_1980_2025.nc")
    eu = xr.open_dataset(DATA_DIR / "sa_eurasia_wave_1980_2025.nc")
    df = pd.read_csv(DATA_DIR / "sa_regional_djfm_1980_2025.csv")
    mi = pd.read_csv(IDX_MONTHLY)

    lat, lon = sa["lat"].values, sa["lon"].values
    elat, elon = eu["lat"].values, eu["lon"].values
    elev, lsm = _load_orography(lat, lon)
    mfc = _compute_mfc(sa["ivu"].values, sa["ivv"].values, lat, lon)

    times = pd.to_datetime(sa["time"].values)
    idx_t = pd.DataFrame({"year": times.year, "month": times.month}).merge(mi, on=["year", "month"], how="left")

    # ============================================================
    # 1. WD ACTIVITY DURING EXTREME CLIMATE MODES (Fig. 11)
    # ============================================================
    k_df = df[df["region"] == "Kashmir_WH"].reset_index(drop=True)
    # WD trough box: northern Pakistan - Kashmir (30-37N, 68-78E)
    wd_m = np.ix_((lat >= 30.0) & (lat <= 37.0), (lon >= 68.0) & (lon <= 78.0))
    wd_msl = np.array([float(np.nanmean(sa["msl_hpa"].values[i][wd_m])) for i in range(len(times))])
    wd_mfc = np.array([float(np.nanmean(mfc[i][wd_m])) for i in range(len(times))])

    # Ural-Scandinavian blocking box (50-68N, 25-70E)
    blk_m = np.ix_((elat >= 50.0) & (elat <= 68.0), (elon >= 25.0) & (elon <= 70.0))
    blk_msl = np.array([float(np.nanmean(eu["msl_hpa"].values[i][blk_m])) for i in range(len(times))])
    blk_anom = blk_msl - float(np.nanmean(blk_msl))

    active_wd = (wd_msl <= np.percentile(wd_msl, 25)) & (wd_mfc > 0.0)
    ext_sf = k_df["sf_mm_h"].values >= np.percentile(k_df["sf_mm_h"].values, 85)
    ext_ivt = k_df["ivt"].values >= np.percentile(k_df["ivt"].values, 85)

    ext_specs = [
        ("nao", "NAO", 1.0),
        ("ao", "AO", 1.0),
        ("nino34", "ENSO", 1.0),
        ("pna", "PNA", 1.0),
        ("dmi", "IOD", 0.4),
    ]
    em_rows = []
    for col, lbl, th in ext_specs:
        v = idx_t[col].values
        for phase, mask in [
            ("Ext−", np.isfinite(v) & (v <= -th)),
            ("Neutral/Mod", np.isfinite(v) & (v > -th) & (v < th)),
            ("Ext+", np.isfinite(v) & (v >= th)),
        ]:
            if mask.sum() == 0:
                continue
            em_rows.append(
                {
                    "mode": lbl,
                    "thresh": th,
                    "phase": phase,
                    "n": int(mask.sum()),
                    "active_wd_pct": round(100.0 * float(active_wd[mask].mean()), 1),
                    "ext_sf_pct": round(100.0 * float(ext_sf[mask].mean()), 1),
                    "ext_ivt_pct": round(100.0 * float(ext_ivt[mask].mean()), 1),
                    "mean_wd_msl": round(float(wd_msl[mask].mean()), 2),
                    "block_anom_hpa": round(float(blk_anom[mask].mean()), 2),
                    "kash_mean_sf": round(float(k_df["sf_mm_h"].values[mask].mean()), 4),
                }
            )
    em_df = pd.DataFrame(em_rows)
    em_df.to_csv(DATA_DIR / "table_sa_extreme_modes_wd.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    fig.subplots_adjust(left=0.07, right=0.96, top=0.89, bottom=0.10, hspace=0.40, wspace=0.26)
    modes_lbl = [s[1] for s in ext_specs]
    xm = np.arange(len(modes_lbl)); w = 0.25
    ph_colors = {"Ext−": "#2b6cb0", "Neutral/Mod": "#a0aec0", "Ext+": "#c53030"}

    def _grouped(ax, metric, ylabel, title):
        for pi, ph in enumerate(["Ext−", "Neutral/Mod", "Ext+"]):
            vals = [float(em_df[(em_df["mode"] == m) & (em_df["phase"] == ph)][metric].iloc[0]) for m in modes_lbl]
            ax.bar(xm + (pi - 1) * w, vals, width=w, color=ph_colors[ph], edgecolor="#222222", lw=0.42, label=ph)
        ax.set_xticks(xm); ax.set_xticklabels(modes_lbl, fontsize=8.4)
        ax.set_ylabel(ylabel); ax.set_title(title, pad=6)
        ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax)

    _grouped(axes[0, 0], "active_wd_pct", "Active WD Frequency (%)", "(a) Active WD Trough Days (MSL≤p25 & MFC>0)")
    axes[0, 0].legend(fontsize=7.3, loc="upper right", ncol=3)
    axes[0, 0].set_ylim(0, max(em_df["active_wd_pct"]) + 10)

    _grouped(axes[0, 1], "ext_sf_pct", "Extreme Snowfall Rate (%)", "(b) Extreme Kashmir Snowfall (≥p85)")
    axes[0, 1].set_ylim(0, max(em_df["ext_sf_pct"]) + 10)

    _grouped(axes[1, 0], "ext_ivt_pct", "Extreme IVT Rate (%)", "(c) Extreme Arabian Sea/Kashmir IVT (≥p85)")
    axes[1, 0].set_ylim(0, max(em_df["ext_ivt_pct"]) + 10)

    _grouped(axes[1, 1], "block_anom_hpa", "Δ MSL Anomaly (hPa)", "(d) Ural–Scandinavian Blocking Ridge (50–68°N)")
    axes[1, 1].axhline(0, color="#333333", lw=0.8)

    fig.suptitle("Western Disturbance Activity & Blocking Under Extreme Climate Modes (1980–2025 DJFM)", fontsize=12.2, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig11_wd_extreme_climate_modes.png", dpi=300)
    plt.close(fig)

    # ============================================================
    # 2. TOPOGRAPHICAL / ELEVATION CONTROLS (Fig. 12)
    # ============================================================
    # Restrict to South Asia land transect (22-38N, 66-94E, lsm >= 0.5)
    tmask = np.outer((lat >= 22.0) & (lat <= 38.0), (lon >= 66.0) & (lon <= 94.0)) & (lsm >= 0.5)
    bins = [(-100, 300), (300, 1000), (1000, 2500), (2500, 4000), (4000, 9000)]
    blabs = ["Plains\n<300 m", "Foothills\n300–1000 m", "Mid-Mtn\n1–2.5 km", "High Him\n2.5–4 km", "Alpine\n>4 km"]
    bnames = ["Plains (<300 m)", "Foothills (300-1000 m)", "Mid-Mtn (1000-2500 m)", "High Him (2500-4000 m)", "Alpine (>4000 m)"]

    nao_v = idx_t["nao"].values
    nao_neg = np.flatnonzero(np.isfinite(nao_v) & (nao_v <= -0.5))
    nao_pos = np.flatnonzero(np.isfinite(nao_v) & (nao_v >= 0.5))

    sf_all = sa["sf_mm_h"].values
    tp_all = sa["tp_mm_h"].values
    t2m_all = sa["t2m_c"].values
    blh_all = sa["blh"].values
    vc_all = sa["vc"].values
    d0_all = sa["deg0l"].values

    t_rows = []
    for (lo_e, hi_e), bn in zip(bins, bnames):
        bm = tmask & (elev >= lo_e) & (elev < hi_e)
        n_cells = int(bm.sum())
        sf_m = sf_all[:, bm]
        tp_m = tp_all[:, bm]
        t2_m = t2m_all[:, bm]
        blh_m = blh_all[:, bm]
        vc_m = vc_all[:, bm]
        d0_agl = d0_all[:, bm] - elev[bm][None, :]
        mfc_m = mfc[:, bm]
        snow_neg = float(np.nanmean(sf_all[nao_neg][:, bm]))
        snow_pos = float(np.nanmean(sf_all[nao_pos][:, bm]))
        nao_drop_pct = 100.0 * (snow_pos - snow_neg) / max(1e-6, snow_neg)
        t_rows.append(
            {
                "elevation_bin": bn,
                "n_grid_cells": n_cells,
                "mean_sf_mm_h": round(float(np.nanmean(sf_m)), 4),
                "mean_tp_mm_h": round(float(np.nanmean(tp_m)), 4),
                "snow_frac_pct": round(100.0 * float(np.nanmean(sf_m)) / max(1e-6, float(np.nanmean(tp_m))), 1),
                "mean_mfc_mm_d": round(float(np.nanmean(mfc_m)), 2),
                "mean_t2m_c": round(float(np.nanmean(t2_m)), 2),
                "mean_deg0_agl_m": round(float(np.nanmean(d0_agl)), 0),
                "mean_blh_m": round(float(np.nanmean(blh_m)), 1),
                "mean_vc_m2_s": round(float(np.nanmean(vc_m)), 1),
                "nao_pos_vs_neg_sf_pct": round(nao_drop_pct, 1),
            }
        )
    topo_df = pd.DataFrame(t_rows)
    topo_df.to_csv(DATA_DIR / "table_sa_topography.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.3))
    fig.subplots_adjust(left=0.07, right=0.92, top=0.89, bottom=0.11, hspace=0.40, wspace=0.32)
    xe = np.arange(len(topo_df))

    # (a) Orographic Snowfall & Snow Fraction
    ax = axes[0, 0]
    ax.bar(xe, topo_df["mean_sf_mm_h"], color="#2b6cb0", alpha=0.88, edgecolor="#222222", lw=0.45, width=0.55, label="Mean Snowfall (mm h⁻¹)")
    ax2 = ax.twinx()
    ax2.plot(xe, topo_df["snow_frac_pct"], "o-", lw=2.2, color="#1a365d", label="Snow Fraction (%)")
    ax2.spines["top"].set_visible(False)
    ax.set_xticks(xe); ax.set_xticklabels(blabs, fontsize=7.6)
    ax.set_ylabel("Mean Snowfall (mm w.e. h⁻¹)", color="#2b6cb0")
    ax2.set_ylabel("Snow / Total Precip (%)", color="#1a365d")
    ax.set_title("(a) Orographic Snowfall & Phase Fraction", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--")

    # (b) Mean T2m & 0°C freezing level AGL
    ax = axes[0, 1]
    ax.plot(xe, topo_df["mean_t2m_c"], "o-", lw=2.3, color="#c53030", label="Mean 00 UTC T2m (°C)")
    ax.axhline(0, color="#555555", ls=":", lw=0.9)
    ax3 = ax.twinx()
    ax3.plot(xe, topo_df["mean_deg0_agl_m"] / 1000.0, "s--", lw=2.1, color="#2b6cb0", label="0°C Level AGL (km)")
    ax3.spines["top"].set_visible(False)
    ax.set_xticks(xe); ax.set_xticklabels(blabs, fontsize=7.6)
    ax.set_ylabel("Mean T2m (°C)", color="#c53030")
    ax3.set_ylabel("0°C Level Above Ground (km)", color="#2b6cb0")
    ax.set_title("(b) Cold-Wave Temperature & Melting Level", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--")

    # (c) Boundary-Layer Trapping (BLH & VC)
    ax = axes[1, 0]
    ax.bar(xe, topo_df["mean_blh_m"], color="#805ad5", alpha=0.85, edgecolor="#222222", lw=0.45, width=0.55, label="BLH (m)")
    ax4 = ax.twinx()
    ax4.plot(xe, topo_df["mean_vc_m2_s"], "o-", lw=2.2, color="#2f855a", label="VC (m² s⁻¹)")
    ax4.spines["top"].set_visible(False)
    ax.set_xticks(xe); ax.set_xticklabels(blabs, fontsize=7.6)
    ax.set_ylabel("Mean 00 UTC BLH (m)", color="#805ad5")
    ax4.set_ylabel("Mean VC (m² s⁻¹)", color="#2f855a")
    ax.set_title("(c) Elevation Control on BLH & Ventilation", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--")

    # (d) NAO+ vs NAO- snowfall change (%) by elevation (suppress trace Plains <300 m)
    ax = axes[1, 1]
    ax.axhline(0, color="#333333", lw=0.8)
    valid = topo_df["mean_sf_mm_h"].values >= 0.0005
    vals_d = np.where(valid, topo_df["nao_pos_vs_neg_sf_pct"].values, 0.0)
    ax.bar(xe[valid], vals_d[valid], color="#dd6b20", edgecolor="#222222", lw=0.45, width=0.55)
    for i in range(len(topo_df)):
        if not valid[i]:
            ax.text(i, 2.5, "trace\n(<0.0005)", ha="center", va="bottom", fontsize=6.6, color="#555555", style="italic")
        else:
            v = vals_d[i]
            ax.text(i, v - 2.0 if v < 0 else v + 2.0, f"{v:+.0f}%", ha="center", va="top" if v < 0 else "bottom", fontsize=7.6, fontweight="bold")
    ax.set_ylim(-50, 16)
    ax.set_xticks(xe); ax.set_xticklabels(blabs, fontsize=7.6)
    ax.set_ylabel("NAO+ vs. NAO− Snowfall (%)")
    ax.set_title("(d) Climate-Mode (NAO) Sensitivity by Elevation", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax)

    fig.suptitle("Topographical & Elevation Controls on South Asian Winter Hazards (22–38°N, 66–94°E; 1980–2025)", fontsize=12.0, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig12_topographical_elevation_controls.png", dpi=300)
    plt.close(fig)

    print("=== Extreme Climate Modes & WD Activity ===")
    print(em_df.to_string(index=False))
    print("\n=== Topographical Elevation Controls ===")
    print(topo_df.to_string(index=False))
    print("\nSaved fig11 & fig12")


if __name__ == "__main__":
    main()
