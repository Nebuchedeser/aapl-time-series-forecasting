"""

GOAL
-------
Prepare a clean, analysis-ready Apple (AAPL) daily price dataset.

What the preprocessing.py script does
---------------------
1) Loads the raw CSV (two-year daily data).
2) Parses the Date column into a proper datetime index and sorts chronologically.
3) Runs basic data-quality checks and writes report:
   - Inconsistent rows (High < Low)
   - Missing values (per column)
   - Large daily moves (|daily return| > 10%) as potential outliers
4) Cleans the data:
   - Drops inconsistent High/Low rows (if any)
   - Fills missing values (forward fill, then backfill for leading NaNs)
   - Keeps only the Close price (renamed to 'Close Price')
5) Exports several datasets used by the rest of the project:
   - Full cleaned dataset (2023–2024)
   - 2023 subset (Part B)
   - 2024 subset (Part C/D)
   - Monthly sample from 2024 (Part E): first trading day of each month
"""



import csv

import pandas as pd
import os

# ==========================================
# CONFIGURATION
# ==========================================
# RAW_PATH: where the raw, uncleaned input CSV is expected to live.
RAW_PATH = 'data/raw/AAPL_daily_2023_2024_raw.csv'

# PROCESSED_DIR: folder where we will save cleaned datasets and the quality report.
PROCESSED_DIR = 'data/processed'

# SUMMARY_FILE: text file summarizing quality checks and final dataset stats.
SUMMARY_FILE = os.path.join(PROCESSED_DIR, 'data_summary_report.txt')

# Create output directory if it doesn't exist
os.makedirs(PROCESSED_DIR, exist_ok=True)

print("--- PART A: SMART DATA PREPROCESSING ---")

# =============================================================================
# 1) LOAD DATA
# =============================================================================
#error handling
if not os.path.exists(RAW_PATH):
    raise SystemExit(f"Raw file not found at {RAW_PATH}. See README.md for data setup.")

# The original export includes a ticker row below the header.
# A flat CSV uses that row for the first observation.
with open(RAW_PATH, newline="", encoding="utf-8-sig") as source:
    rows = csv.reader(source)
    next(rows, None)
    second_row = next(rows, [])
skip_rows = [1] if second_row[:2] == ["", "AAPL"] else None
df = pd.read_csv(RAW_PATH, skiprows=skip_rows)

# =============================================================================
# 2) DATE PARSING + INDEXING
# =============================================================================
# Convert the 'Date' column to pandas datetime objects
df['Date'] = pd.to_datetime(df['Date'])
# Set the Date column as the DataFrame index
df.set_index('Date', inplace=True)
# Ensure rows are in chronological order
df.sort_index(inplace=True)

# ==========================================
# QUALITY CHECKS (Before dropping columns)
# ==========================================
# We'll build a list of text lines, then write them to `SUMMARY_FILE` at the end.
report_lines = []
report_lines.append("DATA QUALITY REPORT")
report_lines.append("===================")
report_lines.append(f"Total Raw Rows: {len(df)}")

# Check 1: Inconsistent Data (High < Low).
# In correct OHLC data, 'High' should always be >= 'Low'. If it's not, those rows are suspicious and will be removed during cleaning.
# We must do this before dropping High/Low columns
inconsistent_rows = df[df['High'] < df['Low']]
num_inconsistent = len(inconsistent_rows)
report_lines.append(f"Inconsistent Rows (High < Low): {num_inconsistent}")

# Check 2: Missing Data
# Count missing values per column
missing_counts = df.isnull().sum()
report_lines.append(f"\nMissing Values per Column:\n{missing_counts.to_string()}")

# Check 3: Outlier Detection (Daily Returns > 10%)
# Calculate daily % change on Close price
df['pct_change'] = df['Close'].pct_change()
outliers = df[abs(df['pct_change']) > 0.10]
num_outliers = len(outliers)
report_lines.append(f"\nPotential Outliers (>10% daily move): {num_outliers}")
if num_outliers > 0:
    report_lines.append(f"Outlier Dates: {outliers.index.tolist()}")

# ==========================================
# CLEANING & FILTERING
# ==========================================

# 1. Remove Inconsistent Rows
if num_inconsistent > 0:
    df = df[df['High'] >= df['Low']]

# 2. Handle Missing Data (Forward Fill)
# Forward fill propagates the last known value forward. Backfill is used to handle the first row(s) if they are NaN.
df = df.ffill().bfill()

# 3. Rename and Select Only Relevant Columns
df.rename(columns={'Close': 'Close Price'}, inplace=True)
final_df = df[['Close Price']].copy()

# =============================================================================
# EXPORTING CLEANED DATASETS
# =============================================================================

# 1. Full Cleaned Dataset (2023-2024)
path_full = os.path.join(PROCESSED_DIR, 'AAPL_full_cleaned.csv')
final_df.to_csv(path_full)

# 2. Year 1 (2023) - For Part B
df_2023 = final_df.loc['2023-01-01':'2023-12-31'].copy()
path_2023 = os.path.join(PROCESSED_DIR, 'AAPL_2023_cleaned.csv')
df_2023.to_csv(path_2023)

# 3. Year 2 (2024) - For Part C & D
df_2024 = final_df.loc['2024-01-01':'2024-12-31'].copy()
path_2024 = os.path.join(PROCESSED_DIR, 'AAPL_2024_cleaned.csv')
df_2024.to_csv(path_2024)

# 4. Monthly Sample (2024) - For Part E
# Resampling with 'MS' (Month Start) groups data by calendar month.
# We use .first() to grab the first trading day's price of each month.
df_monthly_2024 = df_2024.resample('MS').first()
path_monthly = os.path.join(PROCESSED_DIR, 'AAPL_2024_monthly_sample.csv')
df_monthly_2024.to_csv(path_monthly)

# =============================================================================
# FINAL SUMMARY STATS
# =============================================================================
report_lines.append("\nFINAL DATASETS STATS")
report_lines.append("====================")
report_lines.append(f"2023 Data Points: {len(df_2023)}")
report_lines.append(f"2023 Mean Price:  ${df_2023['Close Price'].mean():.2f}")
report_lines.append(f"2024 Data Points: {len(df_2024)}")
report_lines.append(f"2024 Mean Price:  ${df_2024['Close Price'].mean():.2f}")
report_lines.append(f"Monthly Sample (Part E): {len(df_monthly_2024)} points")

# Save Report
with open(SUMMARY_FILE, 'w') as f:
    f.write('\n'.join(report_lines))

print("\nProcessing Complete.")
print(f"1. Cleaned Data saved to: {PROCESSED_DIR}/")
print(f"2. Summary Report saved to: {SUMMARY_FILE}")
print(f"3. Part E Dataset created: {path_monthly}")
