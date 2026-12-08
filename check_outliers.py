from pathlib import Path

import pandas as pd
import numpy as np

# Load your cleaned data
df = pd.read_csv(Path("data") / "processed" / "AAPL_full_cleaned.csv")

# --- METHOD 1:
# Finds days where the price jumped or dropped excessively
df['Return'] = df['Close Price'].pct_change()
mean_ret = df['Return'].mean()
std_ret = df['Return'].std()

# Calculate Z-Score: How many standard deviations is today's move?
df['Z_Score_Ret'] = (df['Return'] - mean_ret) / std_ret

# Define Threshold (3 is standard for "Extreme")
outliers_ret = df[np.abs(df['Z_Score_Ret']) > 3]

print(f"\n--- Method 1: Volatility Outliers (Returns > 3 Sigma) ---")
print(f"Found {len(outliers_ret)} outliers.")
print(outliers_ret[['Date', 'Close Price', 'Return', 'Z_Score_Ret']])


# --- METHOD 2:
# Finds days where the price is "too far" from the 20-day average
window = 20
df['Rolling_Mean'] = df['Close Price'].rolling(window).mean()
df['Rolling_Std'] = df['Close Price'].rolling(window).std()

df['Z_Score_Price'] = (df['Close Price'] - df['Rolling_Mean']) / df['Rolling_Std']

outliers_price = df[np.abs(df['Z_Score_Price']) > 3]

print(f"\n--- Method 2: Trend Outliers (Price vs 20-Day Avg > 3 Sigma) ---")
print(f"Found {len(outliers_price)} outliers.")
print(outliers_price[['Date', 'Close Price', 'Rolling_Mean', 'Z_Score_Price']])
