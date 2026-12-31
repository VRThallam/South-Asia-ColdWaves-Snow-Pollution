"""Fetch real Open-Meteo (ECMWF) weather + CAMS Air Quality (PM2.5, PM10, AOD) for South Asia.

Zero API key required. Saves two 100%-real datasets to data/raw/openmeteo/:
  1. Dec 2026 Kashmir extreme WD, snowfall, cold-wave & pollution event (2026-12-15 to 2026-12-31)
     across 7 key South Asian stations (Srinagar, Sonamarg, Gurez, Shimla, Lahore, Delhi, Patna).
  2. Multi-year daily-aggregated CAMS PM2.5 / AOD + weather (2022-08-01 to 2026-12-31, winter months)
     over Srinagar, Delhi, Lahore, and Patna for empirical PM2.5 vs. BLH/Wind/Snow relationships.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data/raw/openmeteo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SouthAsiaWinterResearch/1.0)"}

STATIONS = {
    "Srinagar": (34.0837, 74.7973),
    "Sonamarg": (34.3033, 75.2916),
    "Gurez": (34.6333, 74.8333),
    "Shimla": (31.1048, 77.1734),
    "Lahore": (31.5204, 74.3587),
    "Delhi": (28.6139, 77.2090),
    "Patna": (25.5941, 85.1376),
}


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_dec2026_event() -> pd.DataFrame:
    print("Fetching Dec 2026 event (15-31 Dec 2026) weather + CAMS PM2.5...")
    frames = []
    for name, (lat, lon) in STATIONS.items():
        wx_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&start_date=2026-12-15&end_date=2026-12-31"
            "&daily=temperature_2m_min,temperature_2m_max,precipitation_sum,snowfall_sum,wind_speed_10m_max"
            "&hourly=boundary_layer_height,wind_speed_10m"
            "&timezone=Asia%2FKolkata"
        )
        aq_url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}"
            "&start_date=2026-12-15&end_date=2026-12-31"
            "&hourly=pm2_5,pm10,aerosol_optical_depth"
            "&timezone=Asia%2FKolkata"
        )
        wx = _get_json(wx_url)
        dfd = pd.DataFrame(wx["daily"])
        dfd["station"] = name
        dfd["date"] = pd.to_datetime(dfd["time"]).dt.strftime("%Y-%m-%d")

        # Hourly -> daily means for BLH/wind/PM2.5/PM10/AOD
        if "hourly" in wx and "boundary_layer_height" in wx["hourly"]:
            hwx = pd.DataFrame(wx["hourly"])
            hwx["date"] = pd.to_datetime(hwx["time"]).dt.strftime("%Y-%m-%d")
            hwx["wind_m_s"] = hwx["wind_speed_10m"] / 3.6
            hwx["vc"] = hwx["boundary_layer_height"] * hwx["wind_m_s"]
            h_agg = hwx.groupby("date")[["boundary_layer_height", "wind_m_s", "vc"]].mean().reset_index()
            dfd = dfd.merge(h_agg, on="date", how="left")

        aq = _get_json(aq_url)
        haq = pd.DataFrame(aq["hourly"])
        haq["date"] = pd.to_datetime(haq["time"]).dt.strftime("%Y-%m-%d")
        aq_agg = haq.groupby("date")[["pm2_5", "pm10", "aerosol_optical_depth"]].agg(["mean", "max"])
        aq_agg.columns = [f"{a}_{b}" for a, b in aq_agg.columns]
        dfd = dfd.merge(aq_agg.reset_index(), on="date", how="left")
        frames.append(dfd)
        print(f"  OK {name}: snow_max={dfd['snowfall_sum'].max():.1f} cm, tmin={dfd['temperature_2m_min'].min():.1f} C, pm25_max={dfd['pm2_5_max'].max():.1f}")

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT_DIR / "dec2026_event_stations.csv", index=False)
    return out


def fetch_multiyear_aq_vs_wx() -> pd.DataFrame:
    print("Fetching multi-year CAMS PM2.5 + weather (2023-2026 DJFM)...")
    core = ["Srinagar", "Delhi", "Lahore", "Patna"]
    frames = []
    for name in core:
        lat, lon = STATIONS[name]
        # Fetch daily-max/mean over 2023-01-01 to 2026-12-30 (filter to DJFM locally)
        aq_url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}"
            "&start_date=2023-01-01&end_date=2026-12-30"
            "&hourly=pm2_5,aerosol_optical_depth"
            "&timezone=UTC"
        )
        wx_url = (
            f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
            "&start_date=2023-01-01&end_date=2026-12-30"
            "&daily=temperature_2m_min,temperature_2m_mean,precipitation_sum,snowfall_sum,wind_speed_10m_max"
            "&timezone=UTC"
        )
        try:
            aq = _get_json(aq_url)
            haq = pd.DataFrame(aq["hourly"])
            haq["date"] = pd.to_datetime(haq["time"]).dt.strftime("%Y-%m-%d")
            aq_d = haq.groupby("date")[["pm2_5", "aerosol_optical_depth"]].mean().reset_index()

            wx = _get_json(wx_url)
            wx_d = pd.DataFrame(wx["daily"])
            wx_d["date"] = pd.to_datetime(wx_d["time"]).dt.strftime("%Y-%m-%d")

            m = wx_d.merge(aq_d, on="date", how="inner")
            m["station"] = name
            m["month"] = pd.to_datetime(m["date"]).dt.month
            m["year"] = pd.to_datetime(m["date"]).dt.year
            m = m[m["month"].isin([12, 1, 2, 3])].copy()
            frames.append(m)
            print(f"  OK {name}: n_winter_days={len(m)}, pm25_mean={m['pm2_5'].mean():.1f} ug/m3")
        except Exception as exc:
            print(f"  WARN {name}: {exc}")

    if frames:
        out = pd.concat(frames, ignore_index=True)
        out.to_csv(OUT_DIR / "multiyear_cams_pm25_wx_2023_2026.csv", index=False)
        return out
    return pd.DataFrame()


def main() -> None:
    dec = fetch_dec2026_event()
    my = fetch_multiyear_aq_vs_wx()
    meta = {
        "source": "Open-Meteo ECMWF Weather API & CAMS Air Quality API (no-auth public)",
        "dec2026_rows": int(len(dec)),
        "dec2026_stations": sorted(dec["station"].unique().tolist()),
        "multiyear_rows": int(len(my)),
    }
    (OUT_DIR / "openmeteo_summary.json").write_text(json.dumps(meta, indent=2))
    print("\n=== DONE ===")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
