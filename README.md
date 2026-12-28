# NCR Ride Data Analysis

End-to-end data cleaning, exploratory data analysis, statistical testing, machine learning modeling, and executive BI dashboarding for the **NCR Ride Bookings** dataset (150,000 rides, 2024), solving all 20 problems in `dataset/Problems`.

## Project Structure

- `dataset/`
  - `raw_dataset.csv` — Raw NCR ride bookings dataset (150,000 rows × 21 columns)
  - `cleaned_dataset.csv` — Cleaned & feature-engineered dataset (150,000 rows × 34 columns)
  - `Problems` — Problem statement list (20 analytical & ML tasks)
- `notebooks/`
  - `01_data_exploration_and_cleaning.ipynb` — Data quality audit, cleaning pipeline, and export (Problem 1)
  - `02_eda_and_statistical_analysis.ipynb` — EDA, visualizations, t-tests, TF-IDF, seasonality, anomaly detection, and revenue loss (Problems 2, 3, 5–14, 16)
  - `03_predictive_modeling_and_ml.ipynb` — Logistic Regression, Random Forest, K-Means clustering, turnaround time regression, and 60-day churn prediction (Problems 4, 15, 17–19)
  - `04_dashboard_and_exports.ipynb` — Executive dashboard PNG, interactive HTML dashboard, and Power BI/Tableau CSV exports (Problem 20)
- `outputs/`
  - `figures/` — Saved high-resolution charts from all notebooks
  - `bi_exports/` — Aggregated CSVs ready for Power BI / Tableau
  - `executive_dashboard.png` — 4-panel executive operations dashboard
  - `ncr_ride_dashboard.html` — Standalone interactive Chart.js dashboard
- `REPORT.md` — Comprehensive executive summary of all 20 solutions

## Setup

```powershell
.\my\_env\Scripts\python.exe -m pip install -r requirements.txt
```
