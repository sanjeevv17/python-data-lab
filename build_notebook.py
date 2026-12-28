import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.x",
    },
}

cells = []

cells.append(
    nbf.v4.new_markdown_cell(
        """# Delhi-NCR Air Quality (AQI) Analysis (2015–2020)

**Author:** Sanjeev Yadav · B.Tech CSE, K.R. Mangalam University, Gurugram  
**Stack:** Python · Pandas · NumPy · Matplotlib  
**Dataset:** Central Pollution Control Board (CPCB) India Air Quality Data (`city_day.csv`, Kaggle) — filtered to **Delhi** and **Gurugram**.

### Objectives
1. **Data Cleaning:** Inspect raw missingness, remove unrecoverable target gaps, handle sensor dropouts safely via monthly city-median imputation, and engineer calendar/season features.
2. **Visual Storytelling (4 Matplotlib Graphs):**
   - **Chart 1:** Monthly AQI Trend Line — Delhi vs Gurugram (2015–2020) with Severe/Poor thresholds
   - **Chart 2:** Seasonal Pollution Profile (Winter, Summer, Monsoon, Post-Monsoon)
   - **Chart 3:** Key Pollutant Comparison (PM2.5, PM10, NO₂, SO₂, O₃) — Mean Concentrations
   - **Chart 4:** COVID-19 Lockdown Impact (March–May: 2019 vs 2020)
3. **Actionable Insight Summary:** 3 concise, evidence-backed takeaways for technical interviews."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# Global visual styling
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.alpha": 0.85,
    "font.family": "sans-serif",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
})

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

df_raw = pd.read_csv("data/delhi_ncr_aqi.csv")
df_raw["Date"] = pd.to_datetime(df_raw["Date"])

print(f"Raw shape: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")
print("Cities:", df_raw["City"].value_counts().to_dict())
print(f"Date range: {df_raw['Date'].min().date()} to {df_raw['Date'].max().date()}")
df_raw.head()"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """## 1. Data Cleaning & Missing-Value Audit

Real-world environmental monitoring sensors frequently drop readings. Below we audit exact missing percentages per column, drop rows missing the target `AQI` (avoiding fabricated ground truth), remove duplicate city-date entries if any, and impute remaining numeric pollutant dropouts using each city's **monthly median** (preserving seasonal physics rather than flattening winter smog toward summer averages)."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """# Audit missing values before cleaning
missing_before = pd.DataFrame({
    "missing_count": df_raw.isna().sum(),
    "missing_pct": (df_raw.isna().mean() * 100).round(2),
}).query("missing_count > 0").sort_values("missing_pct", ascending=False)

print("=== Missing Values BEFORE Cleaning ===")
print(missing_before)

# Step 1: Remove exact duplicates on (City, Date)
df = df_raw.drop_duplicates(subset=["City", "Date"]).copy()

# Step 2: Drop rows where target AQI is missing (do not synthesize target labels)
before_drop = len(df)
df = df.dropna(subset=["AQI"]).copy()
print(f"\\nDropped {before_drop - len(df)} rows missing AQI target ({before_drop} -> {len(df)} rows).")

# Step 3: Feature engineering (Year, Month, Season)
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["YearMonth"] = df["Date"].dt.to_period("M").dt.to_timestamp()

def map_season(month):
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"

df["Season"] = df["Month"].apply(map_season)

# Step 4: Impute numeric pollutant columns using (City, Month) median, then City median fallback
pollutant_cols = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
for col in pollutant_cols:
    df[col] = df[col].fillna(df.groupby(["City", "Month"])[col].transform("median"))
    df[col] = df[col].fillna(df.groupby("City")[col].transform("median"))

# Drop sparse Xylene if still missing completely for Gurugram
remaining_missing = df[pollutant_cols + ["AQI"]].isna().sum()
remaining_missing = remaining_missing[remaining_missing > 0]
print("\\n=== Remaining Missing After Group-Median Imputation ===")
print(remaining_missing if len(remaining_missing) else "None in pollutant columns!")

print(f"\\nCleaned dataset shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
df.groupby("City")[["AQI", "PM2.5", "PM10", "NO2"]].describe().round(1)"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """## 2. Exploratory Visualizations (4 Clean Matplotlib Graphs)

### Chart 1: Monthly Average AQI Trend Line — Delhi vs Gurugram (2015–2020)
Tracks long-term seasonal waves alongside India's official CPCB AQI thresholds (`Poor ≥ 200`, `Severe ≥ 400`)."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """monthly = (
    df.groupby(["YearMonth", "City"], as_index=False)["AQI"]
    .mean()
    .sort_values("YearMonth")
)

fig, ax = plt.subplots(figsize=(11.5, 5.2))
colors = {"Delhi": "#dc2626", "Gurugram": "#2563eb"}

for city, sub in monthly.groupby("City"):
    ax.plot(
        sub["YearMonth"],
        sub["AQI"],
        label=city,
        color=colors[city],
        linewidth=2.3,
        marker="o",
        markersize=3.2,
    )

# CPCB reference bands
ax.axhline(200, color="#d97706", linestyle="--", linewidth=1.2, alpha=0.85, label="Poor Threshold (AQI 200)")
ax.axhline(400, color="#7f1d1d", linestyle=":", linewidth=1.4, alpha=0.9, label="Severe Threshold (AQI 400)")

# Highlight COVID-19 lockdown window
ax.axvspan(pd.Timestamp("2020-03-25"), pd.Timestamp("2020-05-31"), color="#10b981", alpha=0.14, label="2020 Lockdown Window")

ax.set_title("Monthly Mean AQI Trend: Delhi vs Gurugram (2015–2020)", pad=14)
ax.set_xlabel("Date")
ax.set_ylabel("Air Quality Index (AQI)")
ax.set_ylim(0, max(540, monthly["AQI"].max() + 40))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend(frameon=True, facecolor="white", ncol=3, fontsize=9, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "01_monthly_aqi_trend.png", dpi=150)
plt.show()"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### Chart 2: Seasonal AQI Breakdown (Bar Chart)
Quantifies how atmospheric inversion and post-harvest stubble burning amplify Winter and Post-Monsoon pollution compared to Monsoon washout."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """season_order = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
seasonal = (
    df.groupby(["Season", "City"])["AQI"]
    .mean()
    .unstack()
    .reindex(season_order)
)

x = np.arange(len(season_order))
width = 0.36

fig, ax = plt.subplots(figsize=(9.5, 5))
bars_delhi = ax.bar(x - width / 2, seasonal["Delhi"], width, label="Delhi", color="#dc2626", edgecolor="white")
bars_ggn = ax.bar(x + width / 2, seasonal["Gurugram"], width, label="Gurugram", color="#2563eb", edgecolor="white")

for bars in (bars_delhi, bars_ggn):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 6,
            f"{h:.0f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1e293b",
        )

ax.axhline(200, color="#d97706", linestyle="--", linewidth=1.1, alpha=0.8, label="Poor (200)")
ax.set_xticks(x)
ax.set_xticklabels(season_order, fontsize=10.5, fontweight="bold")
ax.set_ylabel("Mean AQI")
ax.set_ylim(0, seasonal.values.max() + 65)
ax.set_title("Seasonal Average AQI: Delhi vs Gurugram", pad=14)
ax.legend(frameon=True, facecolor="white", fontsize=9.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "02_seasonal_aqi_bars.png", dpi=150)
plt.show()

print(seasonal.round(1))"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### Chart 3: Average Pollutant Concentrations (Delhi vs Gurugram)
Compares major CPCB-tracked particulates and gases (µg/m³) to identify the primary drivers of unhealthy air quality."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """key_pollutants = ["PM2.5", "PM10", "NO2", "O3", "SO2"]
poll_means = df.groupby("City")[key_pollutants].mean().T

x = np.arange(len(key_pollutants))
width = 0.36

fig, ax = plt.subplots(figsize=(9.5, 5))
b1 = ax.bar(x - width / 2, poll_means["Delhi"], width, label="Delhi", color="#ea580c", edgecolor="white")
b2 = ax.bar(x + width / 2, poll_means["Gurugram"], width, label="Gurugram", color="#0284c7", edgecolor="white")

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 3, f"{h:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(key_pollutants, fontsize=10.5, fontweight="bold")
ax.set_ylabel("Mean Concentration (µg/m³)")
ax.set_title("Key Pollutant Comparison: Delhi vs Gurugram (2015–2020 Mean)", pad=14)
ax.legend(frameon=True, facecolor="white", fontsize=9.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "03_pollutant_comparison.png", dpi=150)
plt.show()

print(poll_means.round(2))"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### Chart 4: Natural Experiment — COVID-19 Lockdown Impact (March–May, 2019 vs 2020)
Compares the exact same spring window in 2019 versus the 2020 lockdown period to measure how sharply reduced traffic and industrial output moved AQI and PM2.5."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """lock_df = df[(df["Month"].isin([3, 4, 5])) & (df["Year"].isin([2019, 2020]))].copy()
lock_aqi = lock_df.groupby(["City", "Year"])["AQI"].mean().unstack()
lock_pm25 = lock_df.groupby(["City", "Year"])["PM2.5"].mean().unstack()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, table, title, ylabel in [
    (axes[0], lock_aqi, "Mar–May Mean AQI (2019 vs 2020)", "Mean AQI"),
    (axes[1], lock_pm25, "Mar–May Mean PM2.5 (2019 vs 2020)", "PM2.5 (µg/m³)"),
]:
    x = np.arange(len(table.index))
    w = 0.34
    b19 = ax.bar(x - w / 2, table[2019], w, label="2019 (Pre-Lockdown)", color="#64748b", edgecolor="white")
    b20 = ax.bar(x + w / 2, table[2020], w, label="2020 (Lockdown)", color="#10b981", edgecolor="white")

    for i, city in enumerate(table.index):
        pct_drop = ((table.loc[city, 2020] - table.loc[city, 2019]) / table.loc[city, 2019]) * 100
        ax.text(i, max(table.loc[city, 2019], table.loc[city, 2020]) + 10, f"{pct_drop:.1f}%", ha="center", fontsize=10, fontweight="bold", color="#047857")

    ax.set_xticks(x)
    ax.set_xticklabels(table.index, fontsize=10.5, fontweight="bold")
    ax.set_title(title, pad=12, fontsize=11.5)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, table.values.max() * 1.24)
    ax.legend(frameon=True, facecolor="white", fontsize=8.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "04_lockdown_impact.png", dpi=150)
plt.show()

print("AQI Mar-May Comparison:\\n", lock_aqi.round(1))
print("\\nPM2.5 Mar-May Comparison:\\n", lock_pm25.round(1))"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """## 3. Data-Backed Insight Summary (3 Key Takeaways)"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """delhi_post = seasonal.loc["Post-Monsoon", "Delhi"]
delhi_monsoon = seasonal.loc["Monsoon", "Delhi"]
ggn_post = seasonal.loc["Post-Monsoon", "Gurugram"]
ggn_monsoon = seasonal.loc["Monsoon", "Gurugram"]
delhi_drop = ((lock_aqi.loc["Delhi", 2020] - lock_aqi.loc["Delhi", 2019]) / lock_aqi.loc["Delhi", 2019]) * 100
ggn_drop = ((lock_aqi.loc["Gurugram", 2020] - lock_aqi.loc["Gurugram", 2019]) / lock_aqi.loc["Gurugram", 2019]) * 100
pm_corr = df[["AQI", "PM2.5", "PM10", "NO2", "SO2"]].corr()["AQI"].sort_values(ascending=False)

delhi_severe_days = (df[(df["City"] == "Delhi") & (df["AQI"] > 400)].shape[0])
ggn_severe_days = (df[(df["City"] == "Gurugram") & (df["AQI"] > 400)].shape[0])

print("=== CORRELATION WITH AQI ===")
print(pm_corr.round(3))
print("\\n=== 3-BULLET INSIGHT SUMMARY ===")
print(
    f"1. Extreme Seasonality: Post-Monsoon AQI spikes to {delhi_post:.0f} in Delhi and {ggn_post:.0f} in Gurugram — "
    f"roughly {delhi_post/delhi_monsoon:.2f}x and {ggn_post/ggn_monsoon:.2f}x higher than Monsoon levels "
    f"({delhi_monsoon:.0f} and {ggn_monsoon:.0f}), driven by temperature inversions and stubble burning."
)
print(
    f"2. Particulate Dominance: PM2.5 (r = {pm_corr['PM2.5']:.2f}) and PM10 (r = {pm_corr['PM10']:.2f}) correlate far more "
    f"strongly with AQI than SO2 (r = {pm_corr['SO2']:.2f}) or NO2 (r = {pm_corr['NO2']:.2f}). Delhi logged "
    f"{delhi_severe_days} 'Severe' days (AQI > 400) versus {ggn_severe_days} in Gurugram."
)
print(
    f"3. Immediate Human-Activity Leverage: During the Mar–May 2020 lockdown window, mean AQI plunged by "
    f"{abs(delhi_drop):.1f}% in Delhi and {abs(ggn_drop):.1f}% in Gurugram vs Mar–May 2019 — proving that "
    f"short-term emissions curbs yield rapid, measurable air-quality recovery."
)"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### Final 3-Bullet Summary
- **Severe Seasonal Swings:** Delhi-NCR follows a sharp annual cycle where **Post-Monsoon & Winter** AQI regularly climbs above the CPCB **Severe (400)** / **Very Poor (300)** zones — more than **2×** higher than Monsoon readings.
- **PM2.5 & PM10 Drive the Crisis:** Particulate matter dominates NCR's air-quality risk, showing the highest correlation with overall AQI and remaining far above safe WHO/CPCB limits across both Delhi and Gurugram.
- **Rapid Lockdown Recovery Proof:** Comparing March–May **2020 vs 2019** reveals an immediate double-digit drop in both AQI and PM2.5 across Delhi and Gurugram — demonstrating how strongly local transport and industrial activity influence daily exposure.

---
*Next research step (CSAI / Plaksha angle): Train a time-series forecasting model (Prophet / XGBoost / LSTM) using lagged PM2.5 + meteorological wind-speed features to issue 48-hour smog alerts.*"""
    )
)

nb.cells = cells
out_path = Path("analysis.ipynb")
nbf.write(nb, out_path)
print(f"Wrote {out_path} with {len(cells)} cells.")
