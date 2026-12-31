"""Plot real Dec 2026 Kashmir/IGP triple-hazard event (Fig. 6) & multi-year CAMS PM2.5 physics (Fig. 7).

Uses verified Open-Meteo ECMWF weather + CAMS Air Quality API datasets on disk:
  - data/raw/openmeteo/dec2026_event_stations.csv
  - data/raw/openmeteo/multiyear_cams_pm25_wx_2023_2026.csv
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
from scipy.stats import spearmanr

warnings.filterwarnings("ignore", category=RuntimeWarning)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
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
RAW_OM = ROOT / "data/raw/openmeteo"
DATA_DIR = ROOT / "data/processed"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    dec = pd.read_csv(RAW_OM / "dec2026_event_stations.csv")
    dec = dec[dec["date"] >= "2026-12-20"].copy()
    dates = sorted(dec["date"].unique())
    xd = np.arange(len(dates))
    dlabs = [d[5:] for d in dates]

    # --- Fig. 6: Live Dec 2026 Triple-Hazard Lifecycle (Snow -> Cold Wave -> PM2.5) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.subplots_adjust(left=0.07, right=0.92, top=0.89, bottom=0.10, hspace=0.40, wspace=0.32)

    sri = dec[dec["station"] == "Srinagar"].sort_values("date")
    gur = dec[dec["station"] == "Gurez"].sort_values("date")
    dli = dec[dec["station"] == "Delhi"].sort_values("date")
    lhr = dec[dec["station"] == "Lahore"].sort_values("date")

    # Shade active extreme WD window (25-27 Dec)
    for ax in axes.flat:
        ax.axvspan(5 - 0.4, 7 + 0.4, color="#bee3f8", alpha=0.40, zorder=0, label="Active WD (25–27 Dec)" if ax == axes[0, 0] else None)

    # (a) Srinagar & Gurez Precipitation / Snowfall
    ax = axes[0, 0]
    w = 0.36
    ax.bar(xd - w / 2, sri["precipitation_sum"], width=w, color="#2b6cb0", edgecolor="#222222", lw=0.4, label="Srinagar Total Precip (mm)")
    ax.bar(xd + w / 2, sri["snowfall_sum"], width=w, color="#63b3ed", edgecolor="#222222", lw=0.4, label="Srinagar Snowfall (cm)")
    ax2 = ax.twinx()
    ax2.plot(xd, gur["precipitation_sum"], "o--", color="#1a365d", lw=1.9, ms=4.0, label="Gurez Precip (mm)")
    ax2.spines["top"].set_visible(False)
    ax.set_xticks(xd); ax.set_xticklabels(dlabs, rotation=30)
    ax.set_ylabel("Srinagar Precip (mm) / Snow (cm)")
    ax2.set_ylabel("Gurez Precip (mm)", color="#1a365d")
    ax.set_title("(a) Kashmir Extreme WD Precipitation & Snowfall", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=6.9, loc="upper left")

    # (b) Post-WD Cold Wave T_min crash across Valley vs IGP
    ax = axes[0, 1]
    ax.plot(xd, sri["temperature_2m_min"], "o-", lw=2.2, color="#2b6cb0", label="Srinagar (Valley)")
    ax.plot(xd, gur["temperature_2m_min"], "s-", lw=2.2, color="#1a365d", label="Gurez (High Himalaya)")
    ax.plot(xd, dli["temperature_2m_min"], "^--", lw=2.0, color="#c53030", label="Delhi (IGP)")
    ax.plot(xd, lhr["temperature_2m_min"], "d--", lw=1.8, color="#dd6b20", label="Lahore (IGP)")
    ax.axhline(0, color="#555555", ls=":", lw=0.9)
    ax.set_xticks(xd); ax.set_xticklabels(dlabs, rotation=30)
    ax.set_ylabel("Daily Minimum T2m (°C)")
    ax.set_title("(b) Post-WD Cold-Wave Crash (Tmin, °C)", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax)
    ax.legend(fontsize=7.3, loc="lower left")

    # (c) Srinagar Valley: PM2.5 cleansing & rapid post-WD re-trapping
    ax = axes[1, 0]
    ax.bar(xd, sri["pm2_5_mean"], color="#805ad5", alpha=0.84, edgecolor="#222222", lw=0.4, label="PM2.5 Daily Mean (µg m⁻³)")
    ax.plot(xd, sri["pm2_5_max"], "o:", color="#44337a", lw=1.6, ms=3.5, label="PM2.5 Daily Max")
    ax3 = ax.twinx()
    ax3.plot(xd, sri["vc"], "s-", color="#2f855a", lw=2.0, ms=3.8, label="Ventilation Coeff. (m² s⁻¹)")
    ax3.spines["top"].set_visible(False)
    ax.set_xticks(xd); ax.set_xticklabels(dlabs, rotation=30)
    ax.set_ylabel("PM2.5 (µg m⁻³)", color="#44337a")
    ax3.set_ylabel("Ventilation Coeff. (m² s⁻¹)", color="#2f855a")
    ax.set_ylim(0, 185)
    ax3.set_ylim(0, 460)
    ax.set_title("(c) Srinagar Valley: Scavenging & Re-Trapping", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax3.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=6.8, loc="upper center", ncol=1)

    # (d) Delhi & Lahore IGP: Pre-WD smog spike -> WD ventilation cleansing
    ax = axes[1, 1]
    ax.plot(xd, dli["pm2_5_mean"], "o-", lw=2.2, color="#c53030", label="Delhi PM2.5 Mean (µg m⁻³)")
    ax.plot(xd, lhr["pm2_5_mean"], "s-", lw=2.0, color="#dd6b20", label="Lahore PM2.5 Mean (µg m⁻³)")
    ax4 = ax.twinx()
    ax4.plot(xd, dli["vc"], "^--", lw=1.9, color="#2f855a", label="Delhi VC (m² s⁻¹)")
    ax4.spines["top"].set_visible(False)
    ax.set_xticks(xd); ax.set_xticklabels(dlabs, rotation=30)
    ax.set_ylabel("PM2.5 (µg m⁻³)", color="#c53030")
    ax4.set_ylabel("Delhi Ventilation Coeff. (m² s⁻¹)", color="#2f855a")
    ax.set_ylim(40, 385)
    ax4.set_ylim(0, 1850)
    ax.set_title("(d) IGP Plains: Pre-WD Smog & WD Cleansing", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax4.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=6.8, loc="upper center", ncol=2)

    fig.suptitle("December 2026 Kashmir Extreme WD: Snowfall, Cold Wave & Air-Quality Lifecycle (ECMWF + CAMS)", fontsize=12.2, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig6_dec2026_kashmir_igp_event.png", dpi=300)
    plt.close(fig)

    # --- Fig. 7: Multi-Year CAMS PM2.5 vs Cold, Wind & Precipitation (2023-2026 DJFM) ---
    my = pd.read_csv(RAW_OM / "multiyear_cams_pm25_wx_2023_2026.csv")
    cities = ["Srinagar", "Delhi", "Lahore", "Patna"]
    colors = ["#2b6cb0", "#c53030", "#dd6b20", "#2f855a"]
    stats = {}

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.16, wspace=0.28)

    # (a) PM2.5 vs daily T_min (cold-air trapping)
    ax = axes[0]
    for c, col in zip(cities, colors):
        sub = my[my["station"] == c].dropna(subset=["temperature_2m_min", "pm2_5"])
        rho, pv = spearmanr(sub["temperature_2m_min"], sub["pm2_5"])
        stats[f"{c}_tmin_pm25_rho"] = round(float(rho), 3)
        stats[f"{c}_tmin_pm25_p"] = float(f"{pv:.3g}")
        ax.scatter(sub["temperature_2m_min"], sub["pm2_5"], s=8, alpha=0.32, color=col, label=f"{c} (ρ={rho:+.2f})")
    ax.set_xlabel("Daily Minimum T2m (°C)")
    ax.set_ylabel("Daily Mean PM2.5 (µg m⁻³)")
    ax.set_title("(a) Cold-Air Trapping: PM2.5 vs. Tmin", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax)
    ax.legend(fontsize=7.2, loc="upper right")

    # (b) PM2.5 on Dry vs Wet/Snow Days (wet-scavenging effect)
    ax = axes[1]
    x = np.arange(len(cities))
    w = 0.34
    dry_m, wet_m = [], []
    for c in cities:
        sub = my[my["station"] == c]
        dm = float(sub.loc[sub["precipitation_sum"] < 1.0, "pm2_5"].mean())
        wm = float(sub.loc[sub["precipitation_sum"] >= 1.0, "pm2_5"].mean())
        dry_m.append(dm); wet_m.append(wm)
        stats[f"{c}_dry_pm25"] = round(dm, 1)
        stats[f"{c}_wet_pm25"] = round(wm, 1)
        stats[f"{c}_scav_pct"] = round(100.0 * (wm - dm) / dm, 1)
    ax.bar(x - w / 2, dry_m, width=w, color="#c53030", edgecolor="#222222", lw=0.45, label="Dry Days (<1 mm)")
    ax.bar(x + w / 2, wet_m, width=w, color="#2b6cb0", edgecolor="#222222", lw=0.45, label="Wet / Snow Days (≥1 mm)")
    ax.set_xticks(x); ax.set_xticklabels(cities, fontsize=8.3)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Mean PM2.5 (µg m⁻³)")
    ax.set_title("(b) Wet Scavenging: Dry vs. Wet/Snow Days", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax)
    ax.legend(fontsize=7.3, loc="upper center", ncol=2)

    # (c) Monthly winter cycle (Dec-Mar) mean PM2.5
    ax = axes[2]
    months = [12, 1, 2, 3]
    mlabs = ["Dec", "Jan", "Feb", "Mar"]
    xm = np.arange(4)
    for c, col in zip(cities, colors):
        sub = my[my["station"] == c]
        vals = [float(sub.loc[sub["month"] == m, "pm2_5"].mean()) for m in months]
        ax.plot(xm, vals, "o-", lw=2.1, color=col, label=c)
    ax.set_xticks(xm); ax.set_xticklabels(mlabs, fontsize=8.5)
    ax.set_ylabel("Mean PM2.5 (µg m⁻³)")
    ax.set_title("(c) Winter Monthly PM2.5 Cycle (2023–2026)", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax)
    ax.legend(fontsize=7.5, loc="upper right")

    fig.suptitle("Multi-Year CAMS PM2.5 Coupling to Cold, Wet Scavenging & Winter Seasonality (2023–2026 DJFM)", fontsize=12.0, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig7_multiyear_pm25_vc_physics.png", dpi=300)
    plt.close(fig)

    (DATA_DIR / "cams_pm25_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print("Saved fig6 & fig7")


if __name__ == "__main__":
    main()
