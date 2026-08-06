"""
generate_uber_data.py
Generates a realistic synthetic Uber fares dataset (uber.csv) for the AIML project.
Run: python generate_uber_data.py
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

# Reproducibility
np.random.seed(42)
random.seed(42)

N = 5000

# ── NYC bounding box ──────────────────────────────────────────────────────────
LAT_MIN, LAT_MAX = 40.63, 40.85
LON_MIN, LON_MAX = -74.05, -73.75

# Pickup locations
pickup_lat = np.random.uniform(LAT_MIN, LAT_MAX, N)
pickup_lon = np.random.uniform(LON_MIN, LON_MAX, N)

# Dropoff locations (near pickup, with some variance)
dropoff_lat = pickup_lat + np.random.uniform(-0.07, 0.07, N)
dropoff_lon = pickup_lon + np.random.uniform(-0.07, 0.07, N)
dropoff_lat = np.clip(dropoff_lat, LAT_MIN, LAT_MAX)
dropoff_lon = np.clip(dropoff_lon, LON_MIN, LON_MAX)

# ── Haversine distance ─────────────────────────────────────────────────────────
def haversine_vec(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + \
        np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

distance = haversine_vec(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)

# ── Fare: base + per-km + random noise ────────────────────────────────────────
BASE_FARE  = 2.50
PER_KM     = 1.50
noise      = np.random.normal(0, 1.8, N)
fare       = BASE_FARE + PER_KM * distance + noise
fare       = np.clip(fare, 2.50, 65.00)
fare       = np.round(fare, 2)

# ── Passenger count ───────────────────────────────────────────────────────────
pax = np.random.choice([1, 2, 3, 4, 5, 6], N,
                       p=[0.55, 0.20, 0.12, 0.07, 0.04, 0.02])

# ── Timestamps (full year 2015) ───────────────────────────────────────────────
start   = datetime(2015, 1, 1)
seconds = int((datetime(2015, 12, 31) - start).total_seconds())
timestamps = [
    (start + timedelta(seconds=random.randint(0, seconds))).strftime('%Y-%m-%d %H:%M:%S UTC')
    for _ in range(N)
]

# ── Assemble DataFrame ────────────────────────────────────────────────────────
df = pd.DataFrame({
    'key'               : [f'uber_{i+1:05d}' for i in range(N)],
    'fare_amount'       : fare,
    'pickup_datetime'   : timestamps,
    'pickup_longitude'  : np.round(pickup_lon,  6),
    'pickup_latitude'   : np.round(pickup_lat,  6),
    'dropoff_longitude' : np.round(dropoff_lon, 6),
    'dropoff_latitude'  : np.round(dropoff_lat, 6),
    'passenger_count'   : pax,
})

# Introduce ~1% missing values (realistic noise)
null_idx = np.random.choice(N, size=60, replace=False)
df.loc[null_idx[:30], 'passenger_count'] = np.nan
df.loc[null_idx[30:], 'fare_amount']     = np.nan

# ── Save ───────────────────────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uber.csv')
df.to_csv(out_path, index=False)

print(f"[OK] Dataset saved to: {out_path}")
print(f"   Rows: {len(df):,}  |  Columns: {len(df.columns)}")
print(f"   Fare range: ${df['fare_amount'].min():.2f} – ${df['fare_amount'].max():.2f}")
print(f"   Missing values introduced: {df.isnull().sum().sum()}")
print()
print(df.head(5).to_string(index=False))
