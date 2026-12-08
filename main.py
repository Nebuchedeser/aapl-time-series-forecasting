# ============================================================================
# ITC6002 FINAL PROJECT
# ============================================================================
# Context:
# - Part A: Use a public daily dataset across two years; clean it (done in preprocessing.py).
# - Part B: Using Year 1, forecast months 2–12 using only Month 1 as training; evaluate.
# - Part C: Repeat Part B for Year 2 (re-optimize parameters).
# - Part D: Compare the two years quantitatively using the chosen forecast errors.
# - Part E: Build a 12-point monthly dataset, run the best method, then adjust it using
#          a "reference class" of ~10 similar datasets (peer stocks here).
#
# This file implements Parts B–E on *pre-cleaned* CSVs created earlier.
# The script produces:
# - CSV + PNG summary tables (metrics and comparisons)
# - Forecast plots for each year
# - Part E adjustment plot + table
#
# Key modeling choices used throughout:
# - Training window = January only (Month 1); Testing window = Feb–Dec
# - Level-only forecasts: Naive, Moving Average (MA), Simple Exponential Smoothing (SES)
# - Trend component: simple linear regression over the full year
# - Seasonality: fixed "monthly trading cycle" length p=21 (≈ 21 trading days per month)
# ============================================================================
import matplotlib
matplotlib.use('Agg') # Fixes Windows crash

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats

# Try importing yfinance for Part E, if yfinance is available we download monthly close prices for peer stocks, otherwise we use simulation. A/F ratios so part E will run no matter what.
try:
    import yfinance as yf
    HAS_YF = True
except ImportError:
    HAS_YF = False
    print("Notice: 'yfinance' not installed. Part E will use simulation.")

# Setup Output Directories, data/processed is expected to contain cleaned per-year CSVs (from preprocessing.py). Results/ is where tables and plots are saved
DIRS = {'processed': 'data/processed', 'results': 'results'}
for d in ['Part_B_2023', 'Part_C_2024', 'Part_D_Comparison', 'Part_E_Adjustment']:
    os.makedirs(f"{DIRS['results']}/{d}", exist_ok=True)

print("--- STARTING ANALYSIS (MONTHLY SEASONALITY p=21) ---")

# ============================================================================
# 1. LOAD PRE-PROCESSED DATA
# in this part we read the 3 files. - AAPL_2023_cleaned.csv: daily 2023 close prices, - AAPL_2024_cleaned.csv: daily 2024 close prices, - AAPL_2024_monthly_sample.csv: 12-point monthly sample for Part E
# if the files are missing the script stops.
#  ============================================================================
try:
    # Load 2023 daily
    df_23 = pd.read_csv(f"{DIRS['processed']}/AAPL_2023_cleaned.csv", parse_dates=['Date'], index_col='Date')
    # Load 2024 daile
    df_24 = pd.read_csv(f"{DIRS['processed']}/AAPL_2024_cleaned.csv", parse_dates=['Date'], index_col='Date')
    # Load Monthly 2024 (for Part E)
    df_24_monthly = pd.read_csv(f"{DIRS['processed']}/AAPL_2024_monthly_sample.csv", parse_dates=['Date'], index_col='Date')

    print("SUCCESS: Loaded split data files.")

except FileNotFoundError:
    print("CRITICAL ERROR: Processed files not found. Run 'preprocessing.py' first.")
    exit()

# We extract numpy arrays for efficiency in the forecasting code.
# We also rely in the processed files using the column name 'Close Price' for the close prices.
prices_2023 = df_23['Close Price'].values
dates_2023 = df_23.index # this is Pandas DateTimeIndex (daily trading days)

prices_2024 = df_24['Close Price'].values
dates_2024 = df_24.index

# Monthly Arrays (Used in Part E)
prices_monthly = df_24_monthly['Close Price'].values
dates_monthly = df_24_monthly.index

# ============================================================================
# 2. METRICS & TABLE GENERATION
# In this part we evaluate forecasts with two standard error measures:
# -MAD (Mean Absolute Deviation): mean(abs(actual - forecast))
# -MAPE (Mean Absolute Percentage Error): mean(abs((actual - forecast) / actual)) * 100.
# ============================================================================
def calculate_mad(actual, forecast):
    return np.mean(np.abs(actual - forecast))

def calculate_mape(actual, forecast):
    with np.errstate(divide='ignore', invalid='ignore'):
        pct_errors = np.abs((actual - forecast) / actual)
    return np.mean(pct_errors) * 100

def get_metrics(actual, forecast):
    n = min(len(actual), len(forecast))
    return calculate_mad(actual[:n], forecast[:n]), calculate_mape(actual[:n], forecast[:n])

def save_table(df, folder, filename):
    """
    Save a DataFrame as:
    - CSV (for numeric inspection / reproducibility)
    - PNG (for inclusion in the written report without manual formatting)

    The PNG rendering uses matplotlib's table artist.
    """
    # 1) CSV
    df.to_csv(f"{folder}/{filename}.csv", index=False)

    # 2) PNG
    width = len(df.columns) * 2.0  # Adjust width for readability
    height = len(df) * 0.5 + 1.2

    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis('off')

    table = ax.table(cellText=df.round(2).values, colLabels=df.columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1, 1.8)

    # Bold the header for visual clarity
    for (row, col), cell in table.get_celld().items():
        if row == 0: cell.set_text_props(weight='bold')

    plt.title(f"{filename.replace('_', ' ').title()}", fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(f"{folder}/{filename}.png", dpi=300, bbox_inches='tight')
    plt.close()

# ============================================================================
# 3. FORECASTING MODELS
# We use January for training only, and predict february to december in one pass.
# ============================================================================
# Level only methods (no trend or seasonality)
def static_level_forecast(train_data, horizon, method, param=None):
    if method == 'Naive': level = train_data[-1]
    # Naive metod uses the last observed training value as the level estimate.
    elif method == 'MA': level = np.mean(train_data[-param:])
    # Moving Average uses a mean of the last 'n' training points.
    elif method == 'SES':
        # Simple Exponential Smoothing uses a weighted average of the training points.
        level = train_data[0]
        for x in train_data[1:]: level = param * x + (1 - param) * level
    return np.full(horizon, level)

# Trend and Seasonality forecasts use the full year data.
def static_trend_season_diagnosis(year_data, split_idx, p=21):
    """
    Fits Trend & Seasonality on the WHOLE YEAR.
    p = 21 (Monthly Cycle - Approx 21 Trading Days).
    """
    n = len(year_data)
    x = np.arange(n)

    # 1. Global Trend (linear regression) year_data[t] ≈ intercept + slope * t
    slope, intercept, _, _, _ = stats.linregress(x, year_data)
    trend_line = intercept + slope * x

    # 2. Global Seasonality. We remove the trend and For each position within a p-day cycle, average the detrended values.
    detrended = year_data - trend_line
    seasonal_indices = []

    # Calculate average index for each day in the 21-day cycle
    for i in range(p):
        cycle_points = detrended[i::p]
        seasonal_indices.append(np.mean(cycle_points))
    seasonal_indices = np.array(seasonal_indices)

    # 3. Construct Forecast
    # If split_idx=0, we generate the pattern for the whole dataset
    preds_trend = trend_line[split_idx:]
    horizon = len(preds_trend)
    # Ensure seasonality phase aligns correctly with the start of the forecast window.
    start_cycle_idx = split_idx % p

    # Repeat the p-length seasonal pattern enough times to cover the horizon.
    repeated_indices = np.tile(seasonal_indices, (horizon // p) + 2)
    preds_season_component = repeated_indices[start_cycle_idx : start_cycle_idx + horizon]

    # Final additive model:
    preds_final = preds_trend + preds_season_component
    return preds_trend, preds_final

# ============================================================================
# 4. ANALYSIS ENGINE (For parts B and C on a given year)
# ============================================================================
def analyze_year(year_str, prices, dates, output_subfolder):
    """
    Run the full analysis pipeline for a given year:
    - Split into January (train) vs Feb–Dec (test)
    - Optimize MA window and SES alpha on January only (simple internal validation)
    - Generate level-only forecasts (Naive, MA, SES)
    - Generate trend-only and trend+season forecasts (p=21)
    - Save tables + plots
    - Return a metrics DataFrame for later cross-year comparison (Part D)
    """
    print(f"\nProcessing {year_str}...")
    folder_path = f"{DIRS['results']}/{output_subfolder}"

    # Train/test split: - Train = January, Test = Feb–Dec

    jan_mask = dates.month == 1
    train = prices[jan_mask]
    test = prices[~jan_mask]
    dates_test = dates[~jan_mask]
    dates_train = dates[jan_mask]

    split_idx = len(train) # point where forecast begins in the full-year arrays
    results = {} # method : (MAD, MAPE, forecast_vector)

    # A. LEVEL OPTIMIZATION for parts B.a and C.a
    # We tune the MA window and the SES alpha and keep the parameter with the minimum absolute error over the optimization evaluation.

    # MA paramaeter search
    best_n, min_err = 2, float('inf')
    for n in range(2, 10):
        if n < len(train):
            # "Validation" values: for each t >= n, predict train[t] using mean of train[t-n : t], then compare to the actual train[t].
            val = [np.mean(train[i-n:i]) for i in range(n, len(train))]
            if val and np.mean(np.abs(train[n:] - val)) < min_err: best_n, min_err = n, np.mean(np.abs(train[n:] - val))
    # SES parameter search
    best_a, min_err = 0.5, float('inf')
    for a in np.linspace(0.1, 0.9, 9):
        # Compute smoothed level across January and measure errors.
        lvl = train[0]; errs = []
        for x in train[1:]: lvl = a*x + (1-a)*lvl; errs.append(abs(x-lvl))
        if np.mean(errs) < min_err: best_a, min_err = a, np.mean(errs)

    # Forecast horizon = number of test points (Feb–Dec)
    h = len(test)

    # Generate constant forecasts
    f_naive = static_level_forecast(train, h, 'Naive')
    f_ma = static_level_forecast(train, h, 'MA', best_n)
    f_ses = static_level_forecast(train, h, 'SES', best_a)

    # Store metrics + vectors
    results['Naive'] = (*get_metrics(test, f_naive), f_naive)
    results[f'MA(n={best_n})'] = (*get_metrics(test, f_ma), f_ma)
    results[f'SES(a={best_a:.1f})'] = (*get_metrics(test, f_ses), f_ses)

    # B. TREND & SEASON (P=21) for parts B.c-B.d and C.c-C.d
    # for trend linear regression on the full year
    # for seasonality Using p=21 for Monthly Cycle
    f_trend, f_season = static_trend_season_diagnosis(prices, split_idx, p=21)

    results['Trend_Linear'] = (*get_metrics(test, f_trend), f_trend)
    results['Season_Adjusted'] = (*get_metrics(test, f_season), f_season)

    # Save metrics tables
    metrics_data = [{'Method': k, 'MAD': v[0], 'MAPE': v[1]} for k,v in results.items()]
    df_metrics = pd.DataFrame(metrics_data)
    save_table(df_metrics, folder_path, f'metrics_{year_str}')

    # Save a smaller table focusing only on the three level-only methods.
    df_level = df_metrics[df_metrics['Method'].isin(['Naive', f'MA(n={best_n})', f'SES(a={best_a:.1f})'])].copy()
    save_table(df_level, folder_path, f'level_metrics_{year_str}')

    # Plot 1: Level-only forecasts (3 stacked subplots)
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    fig.suptitle(f'{year_str} Level Forecasting Methods', fontsize=14, fontweight='bold')

    # Each method uses the same train/test split, only the forecast line differs.

    methods = [('Naive', f_naive, 'r--'), (f'MA(n={best_n})', f_ma, 'b--'), (f'SES(a={best_a:.1f})', f_ses, 'g--')]
    for i, (name, forecast, style) in enumerate(methods):
        # Training segment (January)
        axes[i].plot(dates_train, train, 'k-', label='Training')
        # Actual segment (February–December)
        axes[i].plot(dates_test, test, 'k:', alpha=0.5, label='Actual')
        # Forecast segment (February–December)
        axes[i].plot(dates_test, forecast, style, label=name)
        axes[i].set_ylabel('Price'); axes[i].legend(loc='upper left'); axes[i].grid(True, alpha=0.3)
        axes[i].set_title(name)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"{folder_path}/plot_level_subplots.png"); plt.close()

    # Plot 2: Trend-only vs Trend+Season forecasts (2 stacked subplots)
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f'{year_str} Trend & Seasonality (Monthly Cycle p=21)', fontsize=14, fontweight='bold')

    # Trend component subplot
    axes[0].plot(dates_train, train, 'k-', label='Training')
    axes[0].plot(dates, prices, 'gray', alpha=0.3, label='Actual')
    axes[0].plot(dates_test, f_trend, 'orange', linestyle='--', linewidth=2, label='Linear Trend Only')
    axes[0].set_ylabel('Price'); axes[0].legend(loc='upper left'); axes[0].grid(True, alpha=0.3)
    axes[0].set_title("Trend Component")

    # Trend + seasonal adjustment subplot
    axes[1].plot(dates_train, train, 'k-', label='Training')
    axes[1].plot(dates, prices, 'gray', alpha=0.3, label='Actual')
    axes[1].plot(dates_test, f_season, 'purple', linestyle='-', linewidth=2, label='Trend + Seasonal (p=21)')
    axes[1].set_ylabel('Price'); axes[1].set_xlabel('Date'); axes[1].legend(loc='upper left'); axes[1].grid(True, alpha=0.3)
    axes[1].set_title("Seasonal Adjustment (Monthly Cycle)")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"{folder_path}/plot_trend_subplots.png"); plt.close()

    # Return the metrics DataFrame so Part D can merge year-to-year results.
    return df_metrics

# ============================================================================
# 5. EXECUTE PARTS B & C, THEN PART D COMPARISON
# ============================================================================

# Run analysis for each year. The outputs go into:
# - results/Part_B_2023, - results/Part_C_2024
m23 = analyze_year("2023", prices_2023, dates_2023, "Part_B_2023")
m24 = analyze_year("2024", prices_2024, dates_2024, "Part_C_2024")

print("\nGenerating Comparison...")

# For Part D we want to align equivalent methods across the two years.
# We create a Base label by stripping parameter parentheses.
m23['Base'] = m23['Method'].apply(lambda x: x.split('(')[0])
m24['Base'] = m24['Method'].apply(lambda x: x.split('(')[0])

# Merge 2023 and 2024 metrics on the Base method name.
comp = pd.merge(m23[['Method', 'MAD', 'MAPE', 'Base']],
                m24[['Method', 'MAD', 'MAPE', 'Base']],
                on='Base', suffixes=('_23', '_24'))

# Differences (2024 - 2023):
comp['MAD_Diff'] = comp['MAD_24'] - comp['MAD_23']
comp['MAPE_Diff'] = comp['MAPE_24'] - comp['MAPE_23']

# Final Selection
final_comp = comp[['Method_23', 'MAD_23', 'MAPE_23', 'Method_24', 'MAD_24', 'MAPE_24', 'MAD_Diff', 'MAPE_Diff']]
save_table(final_comp, f"{DIRS['results']}/Part_D_Comparison", 'comparison_table')

# ============================================================================
# 6. PART E: REFERENCE CLASS ADJUSTMENT (ROBUST DATE MATCHING)
# ============================================================================
# Goal is to take a 12-point monthly series and run the best method on it then adjust the forecast using information from 10 similar datasets
print("\nGenerating Part E Adjustment (Using Seasonal Model)...")

# 1. Generate Daily Seasonal Forecast for ALL of 2024
# split_idx=0 means: "forecast" the whole year using the fitted trend+season pattern.
_, f_daily_season = static_trend_season_diagnosis(prices_2024, split_idx=0, p=21)

# 2. ROBUST DATE ALIGNMENT
# Create a Series with the daily forecast, ensuring the index is sorted and normalized (no time component)
daily_series = pd.Series(f_daily_season, index=dates_2024.normalize())
daily_series = daily_series.sort_index()

# Prepare the target monthly dates (normalized)
target_dates = dates_monthly.normalize()

# Reindex with method='nearest' to handle slight mismatches (e.g., weekend vs Friday)
# This guarantees we get a value for every monthly date, preventing NaNs.
forecast = daily_series.reindex(target_dates, method='nearest').values

# 3) Build A/F ratios from peer datasets (reference class)
af_ratios = []
if HAS_YF:
    try:
        peers = ['MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'AMD', 'INTC', 'IBM', 'ORCL']
        # Download 2024 monthly data for peers
        # interval='1mo' returns one row per month (not daily).
        data = yf.download(peers, start='2024-01-01', end='2024-12-31', interval='1mo', threads=False)['Close']
        for t in peers:
            if t in data:
                clean_act = data[t].dropna().values
                if len(clean_act) > 0:
                    # A/F Ratio = Actual / Start_Price
                    af_ratios.extend(clean_act / clean_act[0])
    except Exception as e:
        print(f"YF Error: {e}")

if not af_ratios:
    print("Warning: Using simulated A/F ratios.")
    af_ratios = np.random.normal(1.12, 0.1, 120)

# 4. Apply Adjustment: #    - mu is the mean growth factor across the reference class and adjusted_forecast is scaled accordingly
mu = np.mean(af_ratios)
adj_forecast = forecast * mu

# 5. Evaluate and plot original vs adjusted forecasts (against the true monthly sample)
mad_o, mape_o = get_metrics(prices_monthly, forecast)
mad_a, mape_a = get_metrics(prices_monthly, adj_forecast)

# Print to console to verify it's working
print(f"  > Original MAD: {mad_o:.2f}, MAPE: {mape_o:.2f}%")
print(f"  > Adjusted MAD: {mad_a:.2f}, MAPE: {mape_a:.2f}%")

e_metrics = pd.DataFrame({
    'Metric': ['MAD', 'MAPE'],
    'Original (Seasonal)': [mad_o, mape_o],
    'Adjusted (Ref Class)': [mad_a, mape_a]
})
save_table(e_metrics, f"{DIRS['results']}/Part_E_Adjustment", 'part_e_metrics')

plt.figure(figsize=(10, 6))
plt.plot(dates_monthly, prices_monthly, 'ko-', label='Actual Monthly')
plt.plot(dates_monthly, forecast, 'b--', label='Original (Seasonal p=21)')
plt.plot(dates_monthly, adj_forecast, 'r-', label=f'Adjusted (x{mu:.2f})')
plt.title('Part E: Reference Class Adjustment (on Seasonal Model)')
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(f"{DIRS['results']}/Part_E_Adjustment/adjustment_plot.png")
plt.close()

print("\n✅ DONE. Analysis complete.")
print("\n All outputs files are in the results folder.")
