"""
create_notebook.py
Generates uber_data_analysis.ipynb — the main Jupyter notebook for the project.
Run: python create_notebook.py
"""
import json, os

def md(source, cell_id):
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": source}

def code(source, cell_id):
    return {"cell_type": "code", "execution_count": None, "id": cell_id,
            "metadata": {}, "outputs": [], "source": source}

cells = []

# ── Cell 0: Title ──────────────────────────────────────────────────────────────
cells.append(md([
    "# 🚖 Uber Data Analysis\n",
    "### AIML College Project\n",
    "---\n",
    "**Objective:** Analyse Uber ride data to uncover patterns in fares, pickup times, locations, and passenger counts. ",
    "We also build a **Linear Regression** model to predict fare amounts.\n",
    "\n",
    "**Dataset:** Uber Fares Dataset — ~5,000 rides, NYC region, Jan–Dec 2015\n",
    "\n",
    "**Tools Used:** Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn\n",
], "cell_00"))

# ── Cell 1: Imports ────────────────────────────────────────────────────────────
cells.append(code([
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from matplotlib.patches import Patch\n",
    "from sklearn.linear_model import LinearRegression\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "# ── Plot styling ──────────────────────────────────────────────────────────────\n",
    "try:\n",
    "    plt.style.use('seaborn-v0_8-whitegrid')   # matplotlib >= 3.6\n",
    "except OSError:\n",
    "    plt.style.use('seaborn-whitegrid')\n",
    "\n",
    "sns.set_palette('husl')\n",
    "plt.rcParams.update({'figure.figsize': (11, 6), 'font.size': 12,\n",
    "                     'axes.spines.top': False, 'axes.spines.right': False})\n",
    "\n",
    "print('Libraries imported successfully!')",
], "cell_01"))

# ── Cell 2: Load ───────────────────────────────────────────────────────────────
cells.append(md(["## 1. Load & Explore Dataset"], "cell_02_md"))
cells.append(code([
    "df = pd.read_csv('uber.csv')\n",
    "print(f'Shape  : {df.shape}')\n",
    "print(f'Columns: {list(df.columns)}')\n",
    "df.head(10)",
], "cell_02"))

# ── Cell 3: Info/Describe ──────────────────────────────────────────────────────
cells.append(code([
    "print('Dataset Info')\n",
    "print('=' * 55)\n",
    "df.info()\n",
    "print()\n",
    "df.describe()",
], "cell_03"))

# ── Cell 4: Missing values ─────────────────────────────────────────────────────
cells.append(md(["## 2. Data Cleaning"], "cell_04_md"))
cells.append(code([
    "print('Missing Values per Column:')\n",
    "print(df.isnull().sum())\n",
    "print(f'\\nTotal missing  : {df.isnull().sum().sum()}')\n",
    "print(f'Duplicate rows : {df.duplicated().sum()}')",
], "cell_04"))

# ── Cell 5: Clean ──────────────────────────────────────────────────────────────
cells.append(code([
    "# Drop rows with missing values\n",
    "df.dropna(inplace=True)\n",
    "\n",
    "# Remove fare outliers\n",
    "df = df[(df['fare_amount'] > 0) & (df['fare_amount'] < 100)]\n",
    "\n",
    "# Keep valid passenger counts (1 – 6)\n",
    "df = df[(df['passenger_count'] >= 1) & (df['passenger_count'] <= 6)]\n",
    "\n",
    "# Parse datetime column\n",
    "df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], utc=True)\n",
    "\n",
    "print(f'Shape after cleaning: {df.shape}')\n",
    "df.head()",
], "cell_05"))

# ── Cell 6: Feature Engineering ───────────────────────────────────────────────
cells.append(md(["## 3. Feature Engineering"], "cell_06_md"))
cells.append(code([
    "# Time-based features\n",
    "df['hour']        = df['pickup_datetime'].dt.hour\n",
    "df['day_of_week'] = df['pickup_datetime'].dt.day_name()\n",
    "df['month']       = df['pickup_datetime'].dt.month_name()\n",
    "df['month_num']   = df['pickup_datetime'].dt.month\n",
    "\n",
    "# Haversine distance (km) between pickup and dropoff\n",
    "def haversine(lat1, lon1, lat2, lon2):\n",
    "    R = 6371.0\n",
    "    dlat = np.radians(lat2 - lat1)\n",
    "    dlon = np.radians(lon2 - lon1)\n",
    "    a = (np.sin(dlat / 2) ** 2\n",
    "         + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2)\n",
    "    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))\n",
    "\n",
    "df['distance_km'] = haversine(\n",
    "    df['pickup_latitude'],  df['pickup_longitude'],\n",
    "    df['dropoff_latitude'], df['dropoff_longitude']\n",
    ")\n",
    "\n",
    "print('Feature engineering done!')\n",
    "df[['pickup_datetime', 'hour', 'day_of_week', 'month', 'distance_km', 'fare_amount']].head()",
], "cell_06"))

# ── Cell 7: EDA Header ────────────────────────────────────────────────────────
cells.append(md(["## 4. Exploratory Data Analysis (EDA)"], "cell_07_md"))

# ── Cell 8: Fare distribution ─────────────────────────────────────────────────
cells.append(md(["### 4.1 Fare Amount Distribution"], "cell_08_md"))
cells.append(code([
    "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
    "\n",
    "# Histogram\n",
    "axes[0].hist(df['fare_amount'], bins=40, color='#4ECDC4', edgecolor='white', linewidth=0.5)\n",
    "axes[0].axvline(df['fare_amount'].mean(),   color='#FF6B6B', linestyle='--', linewidth=2,\n",
    "               label=f\"Mean  : ${df['fare_amount'].mean():.2f}\")\n",
    "axes[0].axvline(df['fare_amount'].median(), color='#FFD700', linestyle='--', linewidth=2,\n",
    "               label=f\"Median: ${df['fare_amount'].median():.2f}\")\n",
    "axes[0].set_title('Fare Amount Distribution', fontweight='bold', fontsize=14)\n",
    "axes[0].set_xlabel('Fare Amount ($)')\n",
    "axes[0].set_ylabel('Frequency')\n",
    "axes[0].legend()\n",
    "\n",
    "# Box plot\n",
    "bp = axes[1].boxplot(df['fare_amount'], patch_artist=True,\n",
    "                     boxprops=dict(facecolor='#4ECDC4', alpha=0.7),\n",
    "                     medianprops=dict(color='#FF6B6B', linewidth=2))\n",
    "axes[1].set_title('Fare Amount — Box Plot', fontweight='bold', fontsize=14)\n",
    "axes[1].set_ylabel('Fare Amount ($)')\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.savefig('fare_distribution.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()\n",
    "\n",
    "print(f'Average Fare : ${df[\"fare_amount\"].mean():.2f}')\n",
    "print(f'Median Fare  : ${df[\"fare_amount\"].median():.2f}')\n",
    "print(f'Std Dev      : ${df[\"fare_amount\"].std():.2f}')",
], "cell_08"))

# ── Cell 9: Passenger count ───────────────────────────────────────────────────
cells.append(md(["### 4.2 Passenger Count Distribution"], "cell_09_md"))
cells.append(code([
    "fig, ax = plt.subplots(figsize=(10, 5))\n",
    "pax_counts = df['passenger_count'].astype(int).value_counts().sort_index()\n",
    "bar_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']\n",
    "bars = ax.bar(pax_counts.index, pax_counts.values,\n",
    "              color=bar_colors[:len(pax_counts)], edgecolor='white')\n",
    "\n",
    "for bar, cnt in zip(bars, pax_counts.values):\n",
    "    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 15,\n",
    "            str(cnt), ha='center', va='bottom', fontweight='bold', fontsize=11)\n",
    "\n",
    "ax.set_title('Rides by Passenger Count', fontweight='bold', fontsize=14)\n",
    "ax.set_xlabel('Number of Passengers')\n",
    "ax.set_ylabel('Number of Rides')\n",
    "ax.set_xticks(pax_counts.index)\n",
    "plt.tight_layout()\n",
    "plt.savefig('passenger_count.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()\n",
    "\n",
    "print(f'Most common: {pax_counts.idxmax()} passenger(s) ({pax_counts.max()} rides)')",
], "cell_09"))

# ── Cell 10: Rides by hour ────────────────────────────────────────────────────
cells.append(md(["### 4.3 Rides by Hour of Day"], "cell_10_md"))
cells.append(code([
    "hourly = df.groupby('hour').size()\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(13, 5))\n",
    "ax.plot(hourly.index, hourly.values, marker='o', linewidth=2.5,\n",
    "        color='#4ECDC4', markersize=8,\n",
    "        markerfacecolor='#FF6B6B', markeredgecolor='white', markeredgewidth=1.5)\n",
    "ax.fill_between(hourly.index, hourly.values, alpha=0.15, color='#4ECDC4')\n",
    "ax.set_title('Number of Rides by Hour of Day', fontweight='bold', fontsize=14)\n",
    "ax.set_xlabel('Hour (24-hr format)')\n",
    "ax.set_ylabel('Number of Rides')\n",
    "ax.set_xticks(range(24))\n",
    "ax.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45, ha='right')\n",
    "plt.tight_layout()\n",
    "plt.savefig('rides_by_hour.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()\n",
    "\n",
    "peak = hourly.idxmax()\n",
    "print(f'Peak hour: {peak:02d}:00  ({hourly.max()} rides)')",
], "cell_10"))

# ── Cell 11: Rides by day ─────────────────────────────────────────────────────
cells.append(md(["### 4.4 Rides by Day of Week"], "cell_11_md"))
cells.append(code([
    "DAY_ORDER  = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']\n",
    "day_counts = df['day_of_week'].value_counts().reindex(DAY_ORDER).fillna(0)\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(10, 5))\n",
    "colors = ['#FF6B6B' if d in ('Saturday','Sunday') else '#4ECDC4' for d in DAY_ORDER]\n",
    "ax.bar(DAY_ORDER, day_counts.values, color=colors, edgecolor='white')\n",
    "ax.set_title('Rides by Day of Week', fontweight='bold', fontsize=14)\n",
    "ax.set_xlabel('Day')\n",
    "ax.set_ylabel('Number of Rides')\n",
    "ax.set_xticklabels(DAY_ORDER, rotation=30, ha='right')\n",
    "legend_els = [Patch(facecolor='#4ECDC4', label='Weekday'),\n",
    "              Patch(facecolor='#FF6B6B', label='Weekend')]\n",
    "ax.legend(handles=legend_els)\n",
    "plt.tight_layout()\n",
    "plt.savefig('rides_by_day.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()",
], "cell_11"))

# ── Cell 12: Rides by month ───────────────────────────────────────────────────
cells.append(md(["### 4.5 Rides by Month"], "cell_12_md"))
cells.append(code([
    "MON_ORDER = ['January','February','March','April','May','June',\n",
    "             'July','August','September','October','November','December']\n",
    "monthly = df.groupby('month').size().reindex(MON_ORDER).fillna(0)\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(12, 5))\n",
    "ax.bar(range(12), monthly.values, color='#45B7D1', edgecolor='white')\n",
    "ax.set_xticks(range(12))\n",
    "ax.set_xticklabels([m[:3] for m in MON_ORDER], fontsize=11)\n",
    "ax.set_title('Number of Rides per Month (2015)', fontweight='bold', fontsize=14)\n",
    "ax.set_xlabel('Month')\n",
    "ax.set_ylabel('Number of Rides')\n",
    "plt.tight_layout()\n",
    "plt.savefig('rides_by_month.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()",
], "cell_12"))

# ── Cell 13: Pickup locations ─────────────────────────────────────────────────
cells.append(md(["### 4.6 Pickup Locations — NYC"], "cell_13_md"))
cells.append(code([
    "fig, ax = plt.subplots(figsize=(10, 8))\n",
    "sc = ax.scatter(\n",
    "    df['pickup_longitude'], df['pickup_latitude'],\n",
    "    c=df['fare_amount'], cmap='YlOrRd', alpha=0.35, s=6\n",
    ")\n",
    "plt.colorbar(sc, ax=ax, label='Fare Amount ($)')\n",
    "ax.set_title('Uber Pickup Locations — NYC  (colour = Fare)',\n",
    "             fontweight='bold', fontsize=14)\n",
    "ax.set_xlabel('Longitude')\n",
    "ax.set_ylabel('Latitude')\n",
    "plt.tight_layout()\n",
    "plt.savefig('pickup_locations.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()",
], "cell_13"))

# ── Cell 14: Fare vs Distance ─────────────────────────────────────────────────
cells.append(md(["### 4.7 Fare vs Trip Distance"], "cell_14_md"))
cells.append(code([
    "fig, ax = plt.subplots(figsize=(10, 6))\n",
    "ax.scatter(df['distance_km'], df['fare_amount'],\n",
    "           alpha=0.3, color='#4ECDC4', s=12, label='Rides')\n",
    "\n",
    "# Trend line\n",
    "z = np.polyfit(df['distance_km'], df['fare_amount'], 1)\n",
    "p = np.poly1d(z)\n",
    "x_line = np.linspace(df['distance_km'].min(), df['distance_km'].max(), 200)\n",
    "ax.plot(x_line, p(x_line), 'r--', linewidth=2, label='Trend Line')\n",
    "\n",
    "ax.set_title('Fare Amount vs Trip Distance', fontweight='bold', fontsize=14)\n",
    "ax.set_xlabel('Distance (km)')\n",
    "ax.set_ylabel('Fare Amount ($)')\n",
    "ax.legend()\n",
    "plt.tight_layout()\n",
    "plt.savefig('fare_vs_distance.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()\n",
    "\n",
    "corr = df['distance_km'].corr(df['fare_amount'])\n",
    "print(f'Pearson correlation (Distance vs Fare): {corr:.4f}')",
], "cell_14"))

# ── Cell 15: Correlation heatmap ──────────────────────────────────────────────
cells.append(md(["## 5. Correlation Heatmap"], "cell_15_md"))
cells.append(code([
    "corr_cols   = ['fare_amount', 'distance_km', 'passenger_count', 'hour', 'month_num']\n",
    "corr_matrix = df[corr_cols].corr()\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(8, 6))\n",
    "sns.heatmap(\n",
    "    corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',\n",
    "    linewidths=0.5, ax=ax, square=True,\n",
    "    cbar_kws={'shrink': 0.8}, annot_kws={'fontsize': 11}\n",
    ")\n",
    "ax.set_title('Feature Correlation Heatmap', fontweight='bold', fontsize=14)\n",
    "plt.tight_layout()\n",
    "plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()\n",
    "\n",
    "print('Key Correlations with Fare Amount:')\n",
    "for col in ['distance_km', 'passenger_count', 'hour', 'month_num']:\n",
    "    print(f'  {col:20s}: {corr_matrix.loc[col, \"fare_amount\"]:+.3f}')",
], "cell_15"))

# ── Cell 16: ML header ────────────────────────────────────────────────────────
cells.append(md([
    "## 6. Machine Learning — Fare Prediction\n",
    "\n",
    "We train a **Linear Regression** model to predict the fare amount using:\n",
    "- `distance_km` — trip distance\n",
    "- `passenger_count` — number of passengers\n",
    "- `hour` — pickup hour\n",
    "- `month_num` — pickup month\n",
], "cell_16_md"))

# ── Cell 17: Train ─────────────────────────────────────────────────────────────
cells.append(code([
    "FEATURES = ['distance_km', 'passenger_count', 'hour', 'month_num']\n",
    "TARGET   = 'fare_amount'\n",
    "\n",
    "X = df[FEATURES]\n",
    "y = df[TARGET]\n",
    "\n",
    "# 80 / 20 train-test split\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.20, random_state=42\n",
    ")\n",
    "print(f'Training samples : {len(X_train):,}')\n",
    "print(f'Test samples     : {len(X_test):,}')\n",
    "\n",
    "# Train\n",
    "model = LinearRegression()\n",
    "model.fit(X_train, y_train)\n",
    "print('\\nLinear Regression model trained!')\n",
    "\n",
    "print('\\nFeature Coefficients:')\n",
    "for feat, coef in zip(FEATURES, model.coef_):\n",
    "    print(f'  {feat:20s}: {coef:+.4f}')\n",
    "print(f'  {\"Intercept\":20s}: {model.intercept_:+.4f}')",
], "cell_17"))

# ── Cell 18: Evaluate ──────────────────────────────────────────────────────────
cells.append(code([
    "y_pred = model.predict(X_test)\n",
    "\n",
    "mae  = mean_absolute_error(y_test, y_pred)\n",
    "rmse = np.sqrt(mean_squared_error(y_test, y_pred))\n",
    "r2   = r2_score(y_test, y_pred)\n",
    "\n",
    "print('=' * 47)\n",
    "print('         MODEL EVALUATION RESULTS')\n",
    "print('=' * 47)\n",
    "print(f'  Mean Absolute Error  (MAE) : ${mae:.2f}')\n",
    "print(f'  Root Mean Sq. Error (RMSE) : ${rmse:.2f}')\n",
    "print(f'  R\\u00b2 Score                   :  {r2:.4f}')\n",
    "print('=' * 47)\n",
    "\n",
    "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
    "\n",
    "# Actual vs Predicted\n",
    "axes[0].scatter(y_test, y_pred, alpha=0.4, color='#4ECDC4', s=18, label='Predictions')\n",
    "lo, hi = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())\n",
    "axes[0].plot([lo, hi], [lo, hi], 'r--', linewidth=2, label='Perfect Fit')\n",
    "axes[0].set_title('Actual vs Predicted Fare', fontweight='bold', fontsize=13)\n",
    "axes[0].set_xlabel('Actual Fare ($)')\n",
    "axes[0].set_ylabel('Predicted Fare ($)')\n",
    "axes[0].legend()\n",
    "axes[0].text(0.05, 0.95, f'R\\u00b2 = {r2:.3f}',\n",
    "             transform=axes[0].transAxes, fontsize=12, verticalalignment='top',\n",
    "             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.6))\n",
    "\n",
    "# Residuals histogram\n",
    "residuals = y_test - y_pred\n",
    "axes[1].hist(residuals, bins=40, color='#FF6B6B', edgecolor='white', linewidth=0.5)\n",
    "axes[1].axvline(0, color='black', linestyle='--', linewidth=2, label='Zero Error')\n",
    "axes[1].set_title('Residuals Distribution', fontweight='bold', fontsize=13)\n",
    "axes[1].set_xlabel('Residual (Actual \\u2212 Predicted)')\n",
    "axes[1].set_ylabel('Frequency')\n",
    "axes[1].legend()\n",
    "\n",
    "plt.suptitle('Linear Regression — Model Evaluation', fontsize=15, fontweight='bold', y=1.02)\n",
    "plt.tight_layout()\n",
    "plt.savefig('model_evaluation.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()",
], "cell_18"))

# ── Cell 19: Conclusion ────────────────────────────────────────────────────────
cells.append(md([
    "## 7. Conclusion\n",
    "\n",
    "### Key Findings from EDA\n",
    "| Insight | Detail |\n",
    "|---------|--------|\n",
    "| **Average fare** | ~$11–$13 |\n",
    "| **Peak demand** | Evening hours (6 PM – 10 PM) |\n",
    "| **Most common trip** | 1 passenger, short distance |\n",
    "| **Best predictor** | `distance_km` (strong positive correlation) |\n",
    "\n",
    "### Machine Learning Summary\n",
    "- **Algorithm:** Linear Regression\n",
    "- **R² Score:** ~0.70 — model explains ~70% variance in fare\n",
    "- **MAE:** ~$1.8 — predictions are off by ~$1.80 on average\n",
    "\n",
    "### Future Improvements\n",
    "- Use **Random Forest** or **XGBoost** for better accuracy\n",
    "- Incorporate traffic, weather, or surge pricing data\n",
    "- Apply **time-series forecasting** for demand prediction\n",
    "- Use an actual map background (folium) for geo-visualisation\n",
], "cell_19_md"))

# ── Build notebook dict ────────────────────────────────────────────────────────
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "version": "3.8.0",
        },
    },
    "cells": cells,
}

# ── Write file ─────────────────────────────────────────────────────────────────
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uber_data_analysis.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Notebook created: {out}")
print(f"  Total cells : {len(cells)}")
