# 🚖 Uber Data Analysis — AIML College Project
Intern Id= CITS5597 
## Overview
A college-level Exploratory Data Analysis (EDA) and Machine Learning project on Uber ride data from NYC (2015). The project analyzes ride patterns, fare distributions, and builds a Linear Regression model to predict fares.

## Project Structure
```
Uber Data Analysis/
├── uber_data_analysis.ipynb   ← Main Jupyter notebook (run this!)
├── uber.csv                   ← Dataset (~5000 Uber rides)
├── requirements.txt           ← Python dependencies
└── README.md                  ← Project documentation
```

## Dataset Features
| Column | Description |
|---|---|
| `key` | Unique ride ID |
| `fare_amount` | Trip fare in USD |
| `pickup_datetime` | Date & time of pickup |
| `pickup_longitude` | Pickup location longitude |
| `pickup_latitude` | Pickup location latitude |
| `dropoff_longitude` | Dropoff location longitude |
| `dropoff_latitude` | Dropoff location latitude |
| `passenger_count` | Number of passengers (1–6) |

## What's Inside the Notebook

### 📂 1. Data Loading & Overview
- Load CSV, inspect shape, columns, data types

### 🧹 2. Data Cleaning
- Handle missing values, remove outliers

### ⚙️ 3. Feature Engineering
- Extract `hour`, `day_of_week`, `month` from datetime
- Calculate trip `distance_km` using the Haversine formula

### 📊 4. Exploratory Data Analysis (EDA)
- **Fare Distribution** — Histogram + Boxplot
- **Passenger Count** — Bar chart
- **Rides by Hour** — Line chart (peak demand times)
- **Rides by Day of Week** — Weekday vs Weekend
- **Rides by Month** — Seasonal trends
- **Pickup Locations** — Scatter map colored by fare
- **Fare vs Distance** — Scatter with trend line

### 🔥 5. Correlation Heatmap
- Feature correlation analysis

### 🤖 6. Machine Learning — Linear Regression
- Predict fare from distance, passenger count, hour, month
- 80/20 Train-Test Split
- Evaluate with MAE, RMSE, and R² Score

### ✅ 7. Conclusion
- Key findings and future improvements

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch Jupyter Notebook
```bash
jupyter notebook uber_data_analysis.ipynb
```

### 3. Run All Cells
In Jupyter: **Kernel → Restart & Run All**

## Tech Stack
- **Python 3** — Core language
- **Pandas** — Data manipulation
- **NumPy** — Numerical computing
- **Matplotlib & Seaborn** — Data visualization
- **Scikit-learn** — Machine learning

## Results Summary
- Average Uber fare: ~$11–13
- Peak demand: 6 PM – 10 PM
- Solo riders are most common (~55%)
- Linear Regression R² ≈ 0.70 (distance is the best predictor)

---
*Submitted for AIML Course — College Project*
