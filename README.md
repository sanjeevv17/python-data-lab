# Python Data Lab — Delhi-NCR Air Quality (AQI) Analysis

> Exploratory data analysis of **real CPCB air quality measurements (2015–2020)** across **Delhi** and **Gurugram**, built with Python, Pandas, NumPy, and Matplotlib.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Cleaning-150458?logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualizations-11557c)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

---

## Project Highlights

1. **Data Cleaning (`analysis.ipynb`)**
   - Audits missing sensor percentages per column on the raw CPCB dataset (`data/delhi_ncr_aqi.csv`, extracted from Kaggle's `city_day.csv`).
   - Removes duplicate `(City, Date)` rows and drops records missing the target `AQI` (avoiding fabricated ground truth).
   - Imputes remaining pollutant sensor dropouts using `(City, Month)` **median imputation** to preserve seasonal smog patterns.

2. **4 Clean Matplotlib Visualizations (`outputs/`)**
   - `01_monthly_aqi_trend.png` — Monthly mean AQI trend line (Delhi vs Gurugram, 2015–2020) with Poor/Severe thresholds & 2020 lockdown highlight.
   - `02_seasonal_aqi_bars.png` — Winter, Summer, Monsoon, and Post-Monsoon grouped bar chart.
   - `03_pollutant_comparison.png` — Mean concentrations of `PM2.5`, `PM10`, `NO2`, `O3`, and `SO2`.
   - `04_lockdown_impact.png` — Natural experiment comparing March–May **2019 vs 2020** AQI & PM2.5 drops.

3. **3-Bullet Insight Summary**
   - **Extreme Seasonality:** Post-Monsoon AQI spikes to **356** (Delhi) and **292** (Gurugram) — **2.24×** and **1.89×** higher than Monsoon (**159** and **154**).
   - **Particulate Dominance:** `PM2.5` (`r = 0.86`) and `PM10` (`r = 0.79`) correlate far more strongly with AQI than `NO2` (`r = 0.46`) or `SO2` (`r = 0.31`). Delhi logged **239 Severe days** (`AQI > 400`) vs **95** in Gurugram.
   - **Lockdown Recovery Proof:** During Mar–May 2020 vs Mar–May 2019, mean AQI plunged **39.0%** in Delhi (`217.5 → 132.7`) and **34.7%** in Gurugram (`194.3 → 126.8`), with `PM2.5` dropping **38.3%** and **41.4%**.

---

## Charts Preview

| Monthly Trend (2015–2020) | Seasonal Breakdown |
| :---: | :---: |
| ![Monthly Trend](outputs/01_monthly_aqi_trend.png) | ![Seasonal Breakdown](outputs/02_seasonal_aqi_bars.png) |

| Key Pollutant Means | Lockdown Impact (2019 vs 2020) |
| :---: | :---: |
| ![Pollutants](outputs/03_pollutant_comparison.png) | ![Lockdown Impact](outputs/04_lockdown_impact.png) |

---

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (or source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
jupyter notebook analysis.ipynb
```

---

## Dataset Source

- **Original Dataset:** *Air Quality Data in India (2015–2020)* — Central Pollution Control Board (CPCB), hosted publicly on Kaggle (`city_day.csv`).
- **Included Subset:** `data/delhi_ncr_aqi.csv` (`Delhi` + `Gurugram`, 3,688 daily records, `2015-01-01` to `2020-07-01`).

---

**Author:** Sanjeev Yadav · B.Tech CSE, K.R. Mangalam University, Gurugram
