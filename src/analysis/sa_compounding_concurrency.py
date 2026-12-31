"""Compounding & concurrency analysis for South Asia winter triple hazards (Fig. 10).

Quantifies:
  1. Compound Cold + Stagnation (T2m <= p25 & VC <= p25) and Compound Snow + Wind
     (SF >= p75 & Wind10 >= p75) risk ratios across 5 South Asian regions (1980-2025 DJFM).
  2. Compound Cold + High PM2.5 (Tmin <= p25 & PM2.5 >= p75) risk ratios across
     Srinagar, Delhi, Lahore, and Patna (2023-2026 DJFM, 1,936 city-days).
  3. Temporal concurrency / lag probability: P(Cold Wave at lag +1..+3 d | Heavy Wet/Snow Day)
     vs. baseline unconditional P(Cold Wave).

Outputs:
  - figures/fig10_compounding_and_concurrency.png (300 dpi)
  - data/processed/table_sa_compounding.csv
  - data/processed/sa_compounding_summary.json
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

warnings.filterwarnings("ignore", category=RuntimeWarning)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.9,
        "axes.titlesize": 9.8,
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
RAW_OM = ROOT / "data/raw/openmeteo"
FIG_DIR = ROOT / "figures"
REG_ORDER = ["Kashmir_WH", "HinduKush_Pak", "NW_India_IGP", "Central_IGP", "Central_E_Him"]


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _risk_ratio(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Return (joint_pct, indep_pct, risk_ratio)."""
    pa = float(np.mean(a))
    pb = float(np.mean(b))
    pab = float(np.mean(a & b))
    indep = pa * pb
    rr = pab / indep if indep > 1e-9 else np.nan
    return round(100.0 * pab, 2), round(100.0 * indep, 2), round(rr, 2)


def main() -> None:
    df = pd.read_csv(DATA_DIR / "sa_regional_djfm_1980_2025.csv")
    my = pd.read_csv(RAW_OM / "multiyear_cams_pm25_wx_2023_2026.csv")

    # 1. ERA5 Regional Compounding (1980-2025 DJFM)
    era_rows = []
    for rn in REG_ORDER:
        sub = df[df["region"] == rn]
        cold = (sub["t2m_c"] <= sub["t2m_c"].quantile(0.25)).values
        stag = (sub["vc_m2_s"] <= sub["vc_m2_s"].quantile(0.25)).values
        snow = (sub["sf_mm_h"] >= sub["sf_mm_h"].quantile(0.75)).values
        windy = (sub["wind10"] >= sub["wind10"].quantile(0.75)).values
        cs_j, cs_i, cs_rr = _risk_ratio(cold, stag)
        sw_j, sw_i, sw_rr = _risk_ratio(snow, windy)
        era_rows.append(
            {
                "region": rn,
                "cold_stag_pct": cs_j,
                "cold_stag_indep_pct": cs_i,
                "cold_stag_rr": cs_rr,
                "snow_wind_pct": sw_j,
                "snow_wind_indep_pct": sw_i,
                "snow_wind_rr": sw_rr,
            }
        )
    era_df = pd.DataFrame(era_rows)
    era_df.to_csv(DATA_DIR / "table_sa_compounding.csv", index=False)

    # 2. CAMS Multi-year Compound Cold + High PM2.5 & Post-Wet Cold-Wave Concurrency
    cities = ["Srinagar", "Delhi", "Lahore", "Patna"]
    aq_rows = []
    for c in cities:
        sub = my[my["station"] == c].sort_values("date").reset_index(drop=True)
        cold = (sub["temperature_2m_min"] <= sub["temperature_2m_min"].quantile(0.25)).values
        pmhi = (sub["pm2_5"] >= sub["pm2_5"].quantile(0.75)).values
        wet = (sub["precipitation_sum"] >= 2.0).values
        cj, ci, crr = _risk_ratio(cold, pmhi)

        # Post-wet cold-wave probability (cold on lag +1, +2, or +3 days inside same winter)
        dates = pd.to_datetime(sub["date"])
        cold_next = np.zeros(len(sub), dtype=bool)
        for i in range(len(sub)):
            for lag in (1, 2, 3):
                j = i + lag
                if j < len(sub) and (dates.iloc[j] - dates.iloc[i]).days == lag and cold[j]:
                    cold_next[i] = True
                    break
        p_base = 100.0 * float(np.mean(cold_next))
        p_wet = 100.0 * float(np.mean(cold_next[wet])) if wet.sum() >= 5 else np.nan
        # Triple hazard same-day or +1..3d: wet day followed by cold & high PM2.5
        triple = wet & cold_next & pmhi
        aq_rows.append(
            {
                "city": c,
                "cold_pm25_pct": cj,
                "cold_pm25_indep_pct": ci,
                "cold_pm25_rr": crr,
                "p_cold_next3_base_pct": round(p_base, 1),
                "p_cold_next3_after_wet_pct": round(p_wet, 1) if np.isfinite(p_wet) else None,
                "n_wet_days": int(wet.sum()),
                "n_triple_days": int(triple.sum()),
            }
        )
    aq_df = pd.DataFrame(aq_rows)

    # --- Plot Fig. 10 (3-panel compounding & concurrency figure) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.18, wspace=0.28)

    # (a) Compound Cold+Stagnation & Snow+Wind Risk Ratio (ERA5 1980-2025)
    ax = axes[0]
    x = np.arange(len(era_df)); w = 0.36
    ax.axhline(1.0, color="#333333", ls="--", lw=1.0, label="Independence (RR = 1.0)")
    ax.bar(x - w / 2, era_df["cold_stag_rr"], width=w, color="#c53030", edgecolor="#222222", lw=0.45, label="Cold + Stagnation")
    ax.bar(x + w / 2, era_df["snow_wind_rr"], width=w, color="#2b6cb0", edgecolor="#222222", lw=0.45, label="Snow + High Wind")
    ax.set_xticks(x); ax.set_xticklabels([r.replace("_", "\n") for r in era_df["region"]], fontsize=7.0)
    ax.set_ylim(0, 2.45)
    ax.set_ylabel("Compound Risk Ratio (Obs / Indep.)")
    ax.set_title("(a) Regional Compounding Risk Ratios (ERA5)", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax)
    ax.legend(fontsize=7.0, loc="upper left")

    # (b) Compound Cold + Extreme PM2.5 (Observed vs Independent, %)
    ax = axes[1]
    xc = np.arange(len(aq_df))
    ax.bar(xc - w / 2, aq_df["cold_pm25_pct"], width=w, color="#805ad5", edgecolor="#222222", lw=0.45, label="Observed Joint (%)")
    ax.bar(xc + w / 2, aq_df["cold_pm25_indep_pct"], width=w, color="#a0aec0", edgecolor="#222222", lw=0.45, label="Expected Indep. (6.25%)")
    for i, rr in enumerate(aq_df["cold_pm25_rr"]):
        ax.text(i - w / 2, aq_df["cold_pm25_pct"].iloc[i] + 0.4, f"{rr:.2f}×", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#44337a")
    ax.set_xticks(xc); ax.set_xticklabels(aq_df["city"], fontsize=8.3)
    ax.set_ylim(0, max(aq_df["cold_pm25_pct"]) + 4.5)
    ax.set_ylabel("Joint Frequency (%)")
    ax.set_title("(b) Compound Cold + Extreme PM2.5 (2023–2026)", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax)
    ax.legend(fontsize=7.2, loc="upper left")

    # (c) Temporal Concurrency: P(Cold in next 1-3 d | Wet/Snow day) vs Baseline
    ax = axes[2]
    ax.bar(xc - w / 2, aq_df["p_cold_next3_base_pct"], width=w, color="#cbd5e0", edgecolor="#222222", lw=0.45, label="Baseline P(Cold t+1..3)")
    ax.bar(xc + w / 2, aq_df["p_cold_next3_after_wet_pct"], width=w, color="#1a365d", edgecolor="#222222", lw=0.45, label="After Wet/Snow ≥2 mm")
    ax.set_xticks(xc); ax.set_xticklabels(aq_df["city"], fontsize=8.3)
    ax.set_ylabel("Probability (%)")
    ax.set_title("(c) Post-Storm Cold-Wave Concurrency (Lag +1–3 d)", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax)
    ax.legend(fontsize=7.1, loc="upper right")

    fig.suptitle("Compounding & Temporal Concurrency of Cold Waves, Snowfall, Wind & PM2.5 Across South Asia", fontsize=12.0, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig10_compounding_and_concurrency.png", dpi=300)
    plt.close(fig)

    summary = {"era5_compounding": era_rows, "cams_aq_compounding": aq_rows}
    (DATA_DIR / "sa_compounding_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Saved fig10")


if __name__ == "__main__":
    main()
