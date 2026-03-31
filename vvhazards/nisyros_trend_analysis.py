import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from shapely.geometry import Point
import rasterio
from rasterio.transform import from_origin
import os
import sys

# --- CONFIGURATION ---
DATA_DIR = "./nisyros_data"
NDVI_PATH = os.path.join(DATA_DIR, "nisyros_ndvi_wide.parquet")
OUTPUT_SLOPE_TIF = os.path.join(DATA_DIR, "nisyros_ndvi_trend_slope.tif")
OUTPUT_R2_TIF = os.path.join(DATA_DIR, "nisyros_ndvi_trend_r2.tif")
OUTPUT_GPKG = os.path.join(DATA_DIR, "nisyros_greening_hotspots.gpkg")

# Thresholds
MIN_VALID_DATA_PCT = 0.30  # Minimum valid data required
INVALID_DATA_THRESHOLD = 0.98 # Filter out values > 0.98 (Saturation/Artifacts)
STRONG_TREND_THRESHOLD = 0.02 # Min yearly increase in NDVI to be considered "Greening" (e.g. +0.02/year)

def load_data():
    print("Loading NDVI Data...")
    if not os.path.exists(NDVI_PATH):
        print(f"Error: {NDVI_PATH} not found.")
        sys.exit(1)
    return pd.read_parquet(NDVI_PATH)

def clean_data(df):
    print("Cleaning Data...")
    
    # 1. Remove Saturation Artifacts (NDVI > 0.98)
    # The user noted NDVI=1 artifacts. We mask them out.
    df[df > INVALID_DATA_THRESHOLD] = np.nan
    df[df < -1.0] = np.nan # Theoretical min for NDVI
    
    # 2. Despiking (Simple rolling median filter)
    print("  Despiking...")
    # Transpose for rolling on time axis
    df_T = df.T
    rolling = df_T.rolling(window=5, center=True, min_periods=1).median()
    diff = np.abs(df_T - rolling)
    
    # Mask spikes > 0.15 diff from local median
    mask_spike = (diff > 0.15).T
    df[mask_spike] = np.nan
    
    # 3. Density Filter
    valid_pct = df.notna().mean(axis=1)
    df_clean = df[valid_pct >= MIN_VALID_DATA_PCT].copy()
    print(f"  Retained {len(df_clean)} pixels with sufficient data.")
    
    # 4. Interpolate for Regression
    # Linear interpolation is safe for trend analysis if gaps aren't huge
    df_clean = df_clean.interpolate(method='linear', axis=1, limit_direction='both')
    
    return df_clean

def run_harmonic_regression(df):
    """
    Fits: NDVI = a + b*t + c*cos(2wt) + d*sin(2wt)
    Returns: Slope (b), R2
    """
    print("Running Harmonic Regression (Vectorized)...")
    
    # Time vector (Year fractions)
    dates = pd.to_datetime(df.columns)
    # t in years
    t = (dates - dates[0]).days / 365.25
    w = 2 * np.pi * t
    
    # Design Matrix X: [Intercept, Trend, Cos, Sin]
    # Shape: (n_dates, 4)
    X = np.column_stack([
        np.ones(len(t)), 
        t, 
        np.cos(w), 
        np.sin(w)
    ])
    
    # Y Matrix: (n_dates, n_pixels)
    Y = df.values.T
    
    # Solve Beta = (X'X)^-1 X'Y
    # Using lstsq for stability
    # coeffs shape: (4, n_pixels)
    coeffs, residuals, rank, s = np.linalg.lstsq(X, Y, rcond=None)
    
    # Extract Trend Slope (2nd coefficient, index 1)
    slope = coeffs[1]
    
    # Calculate R-squared
    # Total Sum of Squares (TSS)
    Y_mean = np.mean(Y, axis=0)
    TSS = np.sum((Y - Y_mean)**2, axis=0)
    
    # Residual Sum of Squares (RSS)
    # Predicted Y
    Y_pred = X @ coeffs
    RSS = np.sum((Y - Y_pred)**2, axis=0)
    
    # R2 = 1 - RSS/TSS
    # Avoid div/0 if variance is 0
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = 1 - (RSS / TSS)
    
    # Pack into DataFrame
    results = pd.DataFrame({
        'slope_per_year': slope,
        'r2': r2,
        'intercept': coeffs[0]
    }, index=df.index)
    
    return results, df, X, coeffs

def export_raster(df, column, output_path):
    print(f"Exporting {column} to {output_path}...")
    
    # Parse coordinates
    try:
        coords = [tuple(map(float, pid.split('_'))) for pid in df.index]
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
    except ValueError:
        print("Error parsing indices for raster export.")
        return

    res = 10.0
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    
    width = int(round((max_x - min_x) / res)) + 1
    height = int(round((max_y - min_y) / res)) + 1
    transform = from_origin(min_x - res/2, max_y + res/2, res, res)
    
    arr = np.full((height, width), np.nan, dtype=np.float32)
    
    col_indices = np.clip(np.round((np.array(xs) - min_x) / res).astype(int), 0, width - 1)
    row_indices = np.clip(np.round((max_y - np.array(ys)) / res).astype(int), 0, height - 1)
    
    arr[row_indices, col_indices] = df[column].values
    
    with rasterio.open(
        output_path, 'w', driver='GTiff', 
        height=height, width=width, count=1, 
        dtype='float32', crs='EPSG:32635', 
        transform=transform, nodata=np.nan
    ) as dst:
        dst.write(arr, 1)

def plot_top_trends(results, df_clean, output_dir):
    print("Plotting top greening pixels...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Filter for high R2 (confident fits) and high Slope
    confident_trends = results[results['r2'] > 0.4].copy()
    top_greening = confident_trends.sort_values('slope_per_year', ascending=False).head(5)
    
    dates = pd.to_datetime(df_clean.columns)
    t = (dates - dates[0]).days / 365.25
    
    for pid in top_greening.index:
        slope = top_greening.loc[pid, 'slope_per_year']
        r2 = top_greening.loc[pid, 'r2']
        
        y_raw = df_clean.loc[pid]
        
        # Reconstruct Model for plotting
        # y = a + bt + c*cos + d*sin
        # We assume X matrix construction is consistent or we re-calc fitted line simply
        # Fitted Line (Trend Only) = Intercept + Slope * t
        intercept = top_greening.loc[pid, 'intercept']
        trend_line = intercept + slope * t
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(dates, y_raw, 'g.', alpha=0.3, label="Observed NDVI")
        ax.plot(dates, y_raw.rolling(window=5, center=True).mean(), 'g-', alpha=0.6, linewidth=1, label="Smoothed")
        ax.plot(dates, trend_line, 'r--', linewidth=2, label=f"Trend (+{slope:.3f}/yr)")
        
        ax.set_title(f"Greening Pixel {pid}\nSlope: +{slope:.3f} NDVI/yr (R2={r2:.2f})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        
        plt.savefig(os.path.join(output_dir, f"trend_{pid}.png"), dpi=150)
        plt.close()

def main():
    # 1. Load & Clean
    df_raw = load_data()
    df_clean = clean_data(df_raw)
    
    # 2. Analyze
    results, df_final, _, _ = run_harmonic_regression(df_clean)
    
    # 3. Export Rasters
    export_raster(results, 'slope_per_year', OUTPUT_SLOPE_TIF)
    export_raster(results, 'r2', OUTPUT_R2_TIF)
    
    # 4. Filter & Save Vectors (Greening Hotspots)
    # Criteria: Positive Trend AND Good Fit
    greening_mask = (results['slope_per_year'] > STRONG_TREND_THRESHOLD) & (results['r2'] > 0.3)
    greening_pixels = results[greening_mask].copy()
    
    print(f"Found {len(greening_pixels)} significant greening pixels.")
    
    if not greening_pixels.empty:
        geoms = [Point(float(pid.split('_')[0]), float(pid.split('_')[1])) for pid in greening_pixels.index]
        gdf = gpd.GeoDataFrame(greening_pixels, geometry=geoms, crs="EPSG:32635")
        gdf.to_file(OUTPUT_GPKG, driver="GPKG")
        print(f"Saved hotspots to {OUTPUT_GPKG}")
        
        # 5. Plot
        plot_top_trends(results, df_final, os.path.join(DATA_DIR, "trend_plots"))

if __name__ == "__main__":
    main()
