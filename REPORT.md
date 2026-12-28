# NCR Ride Bookings — Executive Analysis Report

**Dataset:** `dataset/raw_dataset.csv` (150,000 bookings, 21 columns, Jan 1 – Dec 30, 2024)  
**Cleaned Dataset:** `dataset/cleaned_dataset.csv` (150,000 bookings, 34 columns)  
**Notebooks:**
- [01_data_exploration_and_cleaning.ipynb](notebooks/01_data_exploration_and_cleaning.ipynb) (Problem 1)
- [02_eda_and_statistical_analysis.ipynb](notebooks/02_eda_and_statistical_analysis.ipynb) (Problems 2, 3, 5–14, 16)
- [03_predictive_modeling_and_ml.ipynb](notebooks/03_predictive_modeling_and_ml.ipynb) (Problems 4, 15, 17–19)
- [04_dashboard_and_exports.ipynb](notebooks/04_dashboard_and_exports.ipynb) (Problem 20)

---

## Executive Summary of Key Findings

- **Overall Operations:** Out of **150,000** bookings, **93,000 (62.0%)** were Completed, **27,000 (18.0%)** were Cancelled by Driver, **10,500 (7.0%)** were Cancelled by Customer, **10,500 (7.0%)** had No Driver Found, and **9,000 (6.0%)** were Incomplete.
- **Revenue & Loss:** Total recorded revenue is **₹51,846,183.00** (mean booking value ₹508.30). Estimated potential revenue lost to driver cancellations is **₹13,725,009.29** (**26.47%** of recorded revenue), led by Auto (₹3.37M) and Go Mini (₹2.71M).
- **Peak Demand & Cancellations:** Demand peaks at **18:00 (12,397 rides)**, while the highest hourly cancellation rate occurs at **05:00 (26.42%)** and the highest time-of-day window is **Afternoon (12–16)** at **25.22%**.

---

## Problem-by-Problem Solutions

### 1. Data Quality Issues & Cleaning Strategy
1. **Structural Missing Values & Sparse Indicators:** `Cancelled Rides by Customer` (93% NaN), `Cancelled Rides by Driver` (82% NaN), and `Incomplete Rides` (94% NaN) were converted to binary `0/1` flags; reason columns filled with `"Not Applicable"`; `Payment Method` filled with `"None"` for non-revenue rides; numeric metrics (`Booking Value`, `Ride Distance`, ratings) preserved as `NaN` where structurally absent.
2. **Malformed IDs & Duplicate Booking IDs:** `Booking ID` and `Customer ID` contained literal surrounding double quotes (`"CNR..."`, `"CID..."`), and **1,233 duplicate `Booking ID`s** exist across distinct rows (0 exact row duplicates). All strings were stripped and a `Is_Duplicate_Booking_ID` flag was added.
3. **Fare Outliers & Distance Discrepancies:** `Booking Value` is right-skewed (mean ₹508.30, max ₹4,277.00), with **3,435 IQR outliers** (> ₹1,371.50). Derived `Value_per_km` and `Is_Booking_Value_Outlier` flags.
4. **Unparsed Temporal Strings:** Combined `Date` and `Time` into `Datetime`, extracting `Month`, `Month_Name`, `DayOfWeek`, `Hour`, and `Time_of_Day`.

### 2. Top 5 Customers by Customer-Initiated Cancellations
Across 148,788 unique Customer IDs, maximum customer-initiated cancellations per ID is **2** (100% of their 2 bookings):
- `CID2358909`, `CID5251785`, `CID5488244`, `CID5505307`, `CID7939117` — each with **2 / 2 (100.0%)** cancelled.

### 3. Driver Cancellation Rate by Vehicle Type
- **Highest:** **Go Sedan** at **18.54%** (5,031 / 27,141 rides).
- Followed by Bike (18.11%), eBike (18.06%), Premier Sedan (17.94%), Go Mini (17.88%), Auto (17.75%), and Uber XL (17.13%).

### 4. Logistic Regression — Ride Completion Prediction
- Using non-leaking pre-ride/dispatch features (`Vehicle Type`, `DayOfWeek`, `Time_of_Day`, `Hour`, `Month`, `Avg VTAT`, `Avg_VTAT_Missing`, `Pickup_Freq`, `Drop_Freq`):
- **Test AUC-ROC:** **0.6085** (Accuracy: 69%).

### 5. Top 10 Pickup Locations
1. Khandsa (949) | 2. Barakhamba Road (946) | 3. Saket (931) | 4. Badarpur (921) | 5. Pragati Maidan (920) | 6. Madipur (919) | 7. AIIMS (918) | 8. Mehrauli (915) | 9. Dwarka Sector 21 (914) | 10. Pataudi Chowk (907).

### 6. Hourly Demand & Peak Cancellation Window
- **Peak Demand Hour:** **18:00** (12,397 rides).
- **Highest Cancellation Hour:** **05:00** (26.42%).
- **Highest Cancellation Time Window:** **Afternoon (12–16)** at **25.22%** (9,416 / 37,342 rides), followed by Night (25.15%), Evening (24.94%), and Morning (24.84%).

### 7. Booking Value vs. Ride Distance Regression
- **OLS Fit:** `Booking Value = 0.1463 * Ride Distance + 504.69` ($R^2 = 0.000027$, $p = 0.0984$).
- **Interpretation:** Fare in this dataset is nearly flat with respect to distance (base ~₹505), and **3,435 rides (3.37%)** are IQR outliers above ₹1,371.50.

### 8. Statistical Comparison (t-test) — Completed vs. Cancelled/Incomplete
- **Data Limitation:** `Customer Rating` is **100% missing (0 rows)** for Cancelled, Incomplete, and No Driver Found rides (only recorded for Completed rides).
- **Proxy Operational Welch's t-tests:**
  - `Avg VTAT` (Completed mean `8.512` vs. Cancelled/Incomplete mean `8.345`): $t = 7.7239$, $p = 1.14 \times 10^{-14}$ (**statistically significant**).
  - `Booking Value` (Completed mean `₹508.18` vs. Incomplete mean `₹509.51`): $t = -0.3071$, $p = 0.7588$ (not significant).

### 9. Driver Rating Buckets & Revenue Contribution
- All rated rides fall between 3.0 and 5.0 (0 rides in `1.0–2.0` and `2.0–3.0`).
- **Top Revenue Bucket:** **4.0–4.5** with **43,901 rides**, avg distance **25.99 km**, avg fare **₹508.19**, and total revenue **₹22,309,982.00**.

### 10. Text Analysis (TF-IDF / Frequency) on Cancellation Reasons
Top 5 overall cancellation reasons (all driver-initiated top 4 + top customer reason):
1. `Customer related issue` (6,837)
2. `The customer was coughing/sick` (6,751)
3. `Personal & Car related issues` (6,726)
4. `More than permitted people in there` (6,686)
5. `Wrong Address` (2,362)

### 11. Monthly Seasonality Trends
- **Highest Revenue Month:** **March** (**₹4,568,188.00**).
- **Highest Cancellation Rate Month:** **February** (**25.39%**).

### 12. Fare Anomaly Detection by Distance Bin
- Using $|Z| > 3$ within 6 distance bins (`0–5` to `40–50 km`), **1,440 rides (1.41%)** are fare anomalies, with the highest anomaly rate in `30–40 km` (1.50%).

### 13. Payment Method Distribution & Ratings
- **Distribution:** UPI (45.01%), Cash (24.87%), Uber Wallet (12.04%), Credit Card (10.01%), Debit Card (8.08%).
- **Highest Avg Customer Rating:** **Uber Wallet** (**4.4084**), closely followed by Credit Card (4.4081).

### 14. Vehicle Profitability Considering Distance
- **Most Profitable per Ride & per km:** **Go Sedan** — **₹511.50** avg revenue/ride and **₹38.22/km** (followed by Bike at ₹38.17/km and Auto at ₹38.09/km).

### 15. Customer Segmentation (K-Means Clustering, K=4)
- **Cluster 0 (24.79% | 36,880):** One-time Cancelled/No-Driver customers (freq 1.00, cancel rate 100%, value ₹0).
- **Cluster 1 (36.85% | 54,822):** Long-distance High-Value riders (freq 1.00, avg ₹608.75, avg 34.74 km, cancel rate 0%).
- **Cluster 2 (37.56% | 55,880):** Short-distance Standard riders (freq 1.00, avg ₹315.79, avg 10.18 km, cancel rate 0%).
- **Cluster 3 (0.81% | 1,206):** Repeat/Multi-ride customers (freq 2.01, avg ₹452.91, avg 21.81 km, cancel rate 25.7%).

### 16. Potential Revenue Loss from Driver Cancellations
- **Total Estimated Loss:** **₹13,725,009.29** (**26.47%** of recorded revenue), highest in **Auto** (₹3,366,175.78) and **Go Mini** (₹2,705,960.70).

### 17. Ride Completion Time Model (`Avg VTAT` + `Avg CTAT`)
- Defining `Total_Turnaround_Time = Avg VTAT + Avg CTAT` (since no separate completion time column exists):
  - **Linear Regression:** RMSE = **0.0000 min**, $R^2 = 1.000000$
  - **Random Forest Regressor:** RMSE = **0.1211 min**, MAE = **0.0937 min**, $R^2 = 0.999849$

### 18. Random Forest Completion Classifier & Top 5 Features
- **Random Forest Test AUC-ROC:** **0.7132** (outperforming Logistic Regression's 0.6085).
- **Top 5 Most Important Features:**
  1. `Avg_VTAT_Missing` (0.5167)
  2. `Avg VTAT` (0.3719)
  3. `Pickup_Freq` (0.0271)
  4. `Drop_Freq` (0.0263)
  5. `Month` (0.0162)

### 19. 60-Day Churn Prediction Model
- Out of **124,509** customers active on or before `2024-10-31`, **124,175 (99.73%)** had no booking in the last 60 days (`2024-11-01` to `2024-12-30`), because 99.2% of Customer IDs in the dataset are single-booking IDs.
- **Churn Logistic Regression AUC-ROC:** **0.5225** | **Random Forest AUC-ROC:** **0.5009** (top feature: `Recency_Days` at 0.4055).

### 20. Executive Dashboard & BI Exports
- **Interactive HTML Dashboard:** [outputs/ncr_ride_dashboard.html](outputs/ncr_ride_dashboard.html)
- **Executive Dashboard Image:** [outputs/executive_dashboard.png](outputs/executive_dashboard.png)
- **Power BI / Tableau CSV Exports:** `outputs/bi_exports/` (`hourly_demand.csv`, `top_locations.csv`, `cancellation_reasons.csv`, `vehicle_revenue_trends.csv`).
