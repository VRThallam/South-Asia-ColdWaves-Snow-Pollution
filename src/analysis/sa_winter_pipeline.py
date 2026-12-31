"""46-winter (1980-2025) South Asia cold waves, snowfall, moisture transport & ventilation pipeline.

Fetches real public ARCO-ERA5 single-level fields across 184 stratified winter snapshots
(00 UTC on 15 Jan, 15 Feb, 15 Mar, and 15 Dec for every year 1980-2025):
  - South Asia high-res grid (10N-45N, 55E-100E, 0.5 deg)
  - Eurasian upstream wave-train grid (15N-72N, 20W-110E, 2.0 deg)

Variables: T2m, BLH, 10m u/v wind, MSL, TP, SF (snowfall), TCWV, IVU, IVV, 0C level.
Derived:
  - Wind10 = sqrt(u10^2 + v10^2)
  - IVT    = sqrt(IVU^2 + IVV^2)
  - VC     = BLH * Wind10  (Ventilation Coefficient, m2 s-1; pollution trapping proxy)
  - Stagnation = (BLH < 250 m) & (Wind10 < 3.0 m s-1)
"""

from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data/processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ZARR_URL = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VARS = [
    "2m_temperature",
    "boundary_layer_height",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "mean_sea_level_pressure",
    "total_precipitation",
    "snowfall",
    "total_column_water_vapour",
    "vertical_integral_of_eastward_water_vapour_flux",
    "vertical_integral_of_northward_water_vapour_flux",
    "zero_degree_level",
]

REGIONS = {
    "Kashmir_WH": (32.5, 36.5, 73.0, 77.5),
    "HinduKush_Pak": (30.0, 36.5, 67.0, 73.0),
    "NW_India_IGP": (25.0, 32.5, 72.0, 82.0),
    "Central_IGP": (23.0, 29.0, 82.0, 90.0),
    "Central_E_Him": (26.5, 31.5, 77.5, 92.0),
}


def main() -> None:
    t0 = time.time()
    timestamps = [
        pd.Timestamp(yr, mo, 15, 0)
        for yr in range(1980, 2026)
        for mo in (1, 2, 3, 12)
    ]
    print(f"Opening ARCO-ERA5 for {len(timestamps)} winter snapshots (1980-2025, DJFM)...")
    ds = xr.open_zarr(ZARR_URL, consolidated=True)

    lat_all = ds["latitude"].values  # descending 90..-90
    lon_all = ds["longitude"].values  # 0..360
    lon_180 = np.where(lon_all > 180, lon_all - 360.0, lon_all)

    # South Asia indices (0.5 deg stride ::2)
    sa_la_i = np.flatnonzero((lat_all >= 10.0) & (lat_all <= 45.0))[::2]
    sa_lo_i = np.flatnonzero((lon_all >= 55.0) & (lon_all <= 100.0))[::2]
    sa_lat = lat_all[sa_la_i]
    sa_lon = lon_all[sa_lo_i]

    # Eurasia indices (2.0 deg stride ::8, wrap -20..110)
    eu_la_i = np.flatnonzero((lat_all >= 15.0) & (lat_all <= 72.0))[::8]
    eu_lo_mask = (lon_180 >= -20.0) & (lon_180 <= 110.0)
    eu_lo_raw = np.flatnonzero(eu_lo_mask)
    eu_lo_sorted = eu_lo_raw[np.argsort(lon_180[eu_lo_raw])][::8]
    eu_lat = lat_all[eu_la_i]
    eu_lon = lon_180[eu_lo_sorted]

    n_t = len(timestamps)
    n_la, n_lo = len(sa_lat), len(sa_lon)
    n_ela, n_elo = len(eu_lat), len(eu_lon)

    sa_data = {
        k: np.full((n_t, n_la, n_lo), np.nan, dtype=np.float32)
        for k in ["t2m_c", "blh", "wind10", "vc", "msl_hpa", "tp_mm_h", "sf_mm_h", "tcwv", "ivu", "ivv", "ivt", "deg0l"]
    }
    eu_data = {
        k: np.full((n_t, n_ela, n_elo), np.nan, dtype=np.float32)
        for k in ["msl_hpa", "tcwv", "ivu", "ivv"]
    }

    def fetch_one(item: tuple[int, pd.Timestamp]):
        ti, ts = item
        sub = ds[VARS].sel(time=ts)
        # Fetch full global slice once per var? Much cheaper than repeated remote slice indexing
        t2m = np.asarray(sub["2m_temperature"].values, dtype=np.float32) - 273.15
        blh = np.asarray(sub["boundary_layer_height"].values, dtype=np.float32)
        u10 = np.asarray(sub["10m_u_component_of_wind"].values, dtype=np.float32)
        v10 = np.asarray(sub["10m_v_component_of_wind"].values, dtype=np.float32)
        msl = np.asarray(sub["mean_sea_level_pressure"].values, dtype=np.float32) / 100.0
        tp = np.asarray(sub["total_precipitation"].values, dtype=np.float32) * 1000.0  # m/h -> mm/h
        sf = np.asarray(sub["snowfall"].values, dtype=np.float32) * 1000.0  # m w.e./h -> mm/h
        tcwv = np.asarray(sub["total_column_water_vapour"].values, dtype=np.float32)
        ivu = np.asarray(sub["vertical_integral_of_eastward_water_vapour_flux"].values, dtype=np.float32)
        ivv = np.asarray(sub["vertical_integral_of_northward_water_vapour_flux"].values, dtype=np.float32)
        deg0 = np.asarray(sub["zero_degree_level"].values, dtype=np.float32)

        w10 = np.hypot(u10, v10)
        ivt = np.hypot(ivu, ivv)
        vc = blh * w10

        sa_slice = {
            "t2m_c": t2m[np.ix_(sa_la_i, sa_lo_i)],
            "blh": blh[np.ix_(sa_la_i, sa_lo_i)],
            "wind10": w10[np.ix_(sa_la_i, sa_lo_i)],
            "vc": vc[np.ix_(sa_la_i, sa_lo_i)],
            "msl_hpa": msl[np.ix_(sa_la_i, sa_lo_i)],
            "tp_mm_h": tp[np.ix_(sa_la_i, sa_lo_i)],
            "sf_mm_h": sf[np.ix_(sa_la_i, sa_lo_i)],
            "tcwv": tcwv[np.ix_(sa_la_i, sa_lo_i)],
            "ivu": ivu[np.ix_(sa_la_i, sa_lo_i)],
            "ivv": ivv[np.ix_(sa_la_i, sa_lo_i)],
            "ivt": ivt[np.ix_(sa_la_i, sa_lo_i)],
            "deg0l": deg0[np.ix_(sa_la_i, sa_lo_i)],
        }
        eu_slice = {
            "msl_hpa": msl[np.ix_(eu_la_i, eu_lo_sorted)],
            "tcwv": tcwv[np.ix_(eu_la_i, eu_lo_sorted)],
            "ivu": ivu[np.ix_(eu_la_i, eu_lo_sorted)],
            "ivv": ivv[np.ix_(eu_la_i, eu_lo_sorted)],
        }
        return ti, sa_slice, eu_slice

    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, (ti, sa_sl, eu_sl) in enumerate(ex.map(fetch_one, list(enumerate(timestamps))), 1):
            for vname, arr in sa_sl.items():
                sa_data[vname][ti] = arr
            for vname, arr in eu_sl.items():
                eu_data[vname][ti] = arr
            if k % 24 == 0 or k == n_t:
                print(f"  Fetched {k}/{n_t} snapshots ({time.time() - t0:.1f}s)")

    ds.close()

    # Save NetCDF outputs
    sa_ds = xr.Dataset(
        {k: (("time", "lat", "lon"), v) for k, v in sa_data.items()},
        coords={"time": timestamps, "lat": sa_lat, "lon": sa_lon},
        attrs={"source": "ARCO-ERA5 single-level", "period": "1980-2025 DJFM 15th 00UTC"},
    )
    sa_ds.to_netcdf(OUT_DIR / "sa_djfm_era5_1980_2025.nc")

    eu_ds = xr.Dataset(
        {k: (("time", "lat", "lon"), v) for k, v in eu_data.items()},
        coords={"time": timestamps, "lat": eu_lat, "lon": eu_lon},
        attrs={"source": "ARCO-ERA5 single-level", "period": "1980-2025 DJFM 15th 00UTC"},
    )
    eu_ds.to_netcdf(OUT_DIR / "sa_eurasia_wave_1980_2025.nc")

    # Build regional summary CSV
    rows = []
    for rname, (la0, la1, lo0, lo1) in REGIONS.items():
        mla = (sa_lat >= la0) & (sa_lat <= la1)
        mlo = (sa_lon >= lo0) & (sa_lon <= lo1)
        for ti, ts in enumerate(timestamps):
            blh_r = sa_data["blh"][ti][np.ix_(mla, mlo)]
            w_r = sa_data["wind10"][ti][np.ix_(mla, mlo)]
            stag_pct = 100.0 * float(np.nanmean((blh_r < 250.0) & (w_r < 3.0)))
            rows.append(
                {
                    "time": ts.strftime("%Y-%m-%d"),
                    "year": int(ts.year),
                    "month": int(ts.month),
                    "region": rname,
                    "t2m_c": round(float(np.nanmean(sa_data["t2m_c"][ti][np.ix_(mla, mlo)])), 3),
                    "t2m_p10_c": round(float(np.nanpercentile(sa_data["t2m_c"][ti][np.ix_(mla, mlo)], 10)), 3),
                    "sf_mm_h": round(float(np.nanmean(sa_data["sf_mm_h"][ti][np.ix_(mla, mlo)])), 5),
                    "sf_max_mm_h": round(float(np.nanmax(sa_data["sf_mm_h"][ti][np.ix_(mla, mlo)])), 4),
                    "tp_mm_h": round(float(np.nanmean(sa_data["tp_mm_h"][ti][np.ix_(mla, mlo)])), 5),
                    "blh_m": round(float(np.nanmean(blh_r)), 2),
                    "wind10": round(float(np.nanmean(w_r)), 3),
                    "vc_m2_s": round(float(np.nanmean(sa_data["vc"][ti][np.ix_(mla, mlo)])), 1),
                    "stag_pct": round(stag_pct, 2),
                    "ivt": round(float(np.nanmean(sa_data["ivt"][ti][np.ix_(mla, mlo)])), 2),
                    "tcwv": round(float(np.nanmean(sa_data["tcwv"][ti][np.ix_(mla, mlo)])), 2),
                    "msl_hpa": round(float(np.nanmean(sa_data["msl_hpa"][ti][np.ix_(mla, mlo)])), 2),
                    "deg0l_m": round(float(np.nanmean(sa_data["deg0l"][ti][np.ix_(mla, mlo)])), 1),
                }
            )
    df_r = pd.DataFrame(rows)
    df_r.to_csv(OUT_DIR / "sa_regional_djfm_1980_2025.csv", index=False)

    # Identify top verified Kashmir snowfall event
    kash = df_r[df_r["region"] == "Kashmir_WH"].sort_values("sf_mm_h", ascending=False).head(5)
    summary = {
        "n_snapshots": n_t,
        "period": "1980-2025 (DJFM 15th 00 UTC)",
        "dec_2026_status": "Not yet populated in ARCO-ERA5 as of 2026-12-31 (2026-10-01 is populated; 2026-12-26 returns NaN).",
        "top5_kashmir_snow_dates": kash[["time", "sf_mm_h", "sf_max_mm_h", "t2m_c", "ivt", "blh_m", "vc_m2_s"]].to_dict(orient="records"),
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "sa_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== DONE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
