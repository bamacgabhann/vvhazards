import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from shapely.geometry import Point
import rasterio
from rasterio.plot import show
from rasterio.transform import from_origin
import os
import sys
import warnings

warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
DATA_DIR = "./nisyros_data"
NDVI_PATH = os.path.join(DATA_DIR, "nisyros_landsat_ndvi_wide.parquet")
NDMI_PATH = os.path.join(DATA_DIR, "nisyros_landsat_ndmi_wide.parquet") # Assuming this exists from processing
DEM_PATH = os.path.join(DATA_DIR, "nisyros_terrain.tif")

# Outputs
OUTPUT_MAX_SLOPE_TIF = os.path.join(DATA_DIR, "nisyros_ls_max_greening_slope.tif")
OUTPUT_MAX_YEAR_TIF = os.path.join(DATA_DIR, "nisyros_ls_greening_onset_year.tif")
OUTPUT_R2_TIF = os.path.join(DATA_DIR, "nisyros_ls_max_trend_r2.tif")
OUTPUT_GPKG = os.path.join(DATA_DIR, "nisyros_ls_episodic_greening_hotspots.gpkg")
PLOT_DIR = os.path.join(DATA_DIR, "landsat_episodic_plots")

# Analysis Parameters
WINDOW_YEARS = 4
MIN_OBS_PER_WINDOW = 15
INVALID_DATA_THRESHOLD = 0.98
STRONG_TREND_THRESHOLD = 0.025

def load_and_clean_data(filepath, limit_low=-0.2):
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found.")
        return None

    df = pd.read_parquet(filepath)
    df[df > INVALID_DATA_THRESHOLD] = np.nan
    df[df < limit_low] = np.nan

    # Despike
    df_T = df.T
    rolling = df_T.rolling(window=5, center=True, min_periods=1).median()
    diff = np.abs(df_T - rolling)
    df[(diff > 0.15).T] = np.nan

    return df

def fit_harmonic_window(df_window, t):
    """Helper to fit harmonic model to a specific window."""
    w = 2 * np.pi * t
    X = np.column_stack([np.ones(len(t)), t, np.cos(w), np.sin(w)])
    Y = df_window.values.T

    coeffs, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    slope = coeffs[1]

    Y_pred = X @ coeffs
    TSS = np.sum((Y - np.mean(Y, axis=0))**2, axis=0)
    RSS = np.sum((Y - Y_pred)**2, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = 1 - (RSS / TSS)

    return slope, r2, coeffs[0]

def run_rolling_harmonic_regression(df_ndvi, df_ndmi=None):
    print(f"Running Rolling Harmonic Regression ({WINDOW_YEARS}-year windows)...")

    dates = pd.to_datetime(df_ndvi.columns)
    years = dates.year
    unique_years = sorted(list(set(years)))
    n_pixels = len(df_ndvi)

    max_slopes = np.full(n_pixels, -np.inf, dtype=np.float32)
    best_r2s = np.zeros(n_pixels, dtype=np.float32)
    best_years = np.zeros(n_pixels, dtype=np.int16)
    best_intercepts = np.zeros(n_pixels, dtype=np.float32)

    # Track NDMI slope for the same optimal NDVI window
    ndmi_slopes_at_peak = np.full(n_pixels, np.nan, dtype=np.float32)

    for start_year in range(unique_years[0], unique_years[-1] - WINDOW_YEARS + 2):
        end_year = start_year + WINDOW_YEARS
        window_mask = (years >= start_year) & (years < end_year)

        if window_mask.sum() < MIN_OBS_PER_WINDOW: continue

        df_window = df_ndvi.loc[:, window_mask]
        valid_counts = df_window.notna().sum(axis=1).values
        pixel_mask = valid_counts >= MIN_OBS_PER_WINDOW

        if not np.any(pixel_mask): continue

        # Fit NDVI
        df_fit = df_window[pixel_mask].copy()
        df_fit = df_fit.interpolate(method='linear', axis=1, limit_direction='both').bfill(axis=1).ffill(axis=1)

        window_dates = dates[window_mask]
        t = (window_dates - window_dates[0]).days / 365.25

        slope, r2, intercept = fit_harmonic_window(df_fit, t)

        current_max = max_slopes[pixel_mask]
        improvement_mask = (slope > current_max) & (r2 > 0.2)
        global_indices = np.where(pixel_mask)[0][improvement_mask]

        max_slopes[global_indices] = slope[improvement_mask]
        best_r2s[global_indices] = r2[improvement_mask]
        best_years[global_indices] = start_year
        best_intercepts[global_indices] = intercept[improvement_mask]

        # If NDMI is available, calculate its slope for the improved pixels
        if df_ndmi is not None and np.any(improvement_mask):
            df_ndmi_window = df_ndmi.loc[:, window_mask]
            # Get only the pixels that improved in this window
            improving_pixel_ids = df_ndvi.index[global_indices]
            df_ndmi_fit = df_ndmi_window.loc[improving_pixel_ids].copy()

            # Interpolate NDMI gaps
            df_ndmi_fit = df_ndmi_fit.interpolate(method='linear', axis=1, limit_direction='both').bfill(axis=1).ffill(axis=1)

            # Fit NDMI
            ndmi_slope, _, _ = fit_harmonic_window(df_ndmi_fit, t)
            ndmi_slopes_at_peak[global_indices] = ndmi_slope

    max_slopes[max_slopes == -np.inf] = np.nan
    best_years[max_slopes == np.nan] = -1

    results = pd.DataFrame({
        'max_slope_per_year': max_slopes,
        'r2': best_r2s,
        'onset_year': best_years,
        'intercept': best_intercepts,
        'co_ndmi_slope': ndmi_slopes_at_peak
    }, index=df_ndvi.index)

    return results

def export_raster(df, column, output_path, dtype='float32', nodata=np.nan):
    print(f"Exporting {column} to {output_path}...")
    try:
        coords = [tuple(map(float, pid.split('_'))) for pid in df.index]
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
    except ValueError: return

    res = 10.0
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    width = int(round((max_x - min_x) / res)) + 1
    height = int(round((max_y - min_y) / res)) + 1
    transform = from_origin(min_x - res/2, max_y + res/2, res, res)

    arr = np.full((height, width), nodata, dtype=dtype)
    col_indices = np.clip(np.round((np.array(xs) - min_x) / res).astype(int), 0, width - 1)
    row_indices = np.clip(np.round((max_y - np.array(ys)) / res).astype(int), 0, height - 1)
    arr[row_indices, col_indices] = df[column].values

    with rasterio.open(
        output_path, 'w', driver='GTiff', 
        height=height, width=width, count=1, 
        dtype=dtype, crs='EPSG:32635', 
        transform=transform, nodata=nodata
    ) as dst:
        dst.write(arr, 1)

def plot_top_episodic_trends(results, df_ndvi, df_ndmi, output_dir):
    print("Plotting top episodic greening pixels with spatial context...")
    os.makedirs(output_dir, exist_ok=True)

    # Load DEM for mapping
    try:
        with rasterio.open(DEM_PATH) as src:
            dem_data = src.read(1)
            dem_transform = src.transform
            dem_extent = [src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top]
            # Mask nodata for cleaner plotting
            dem_data = np.where(dem_data == src.nodata, np.nan, dem_data)
    except Exception as e:
        print(f"Warning: Could not load DEM for inset maps. {e}")
        dem_data = None

    confident = results[(results['r2'] > 0.4) & (results['max_slope_per_year'] > STRONG_TREND_THRESHOLD)].copy()
    top_pixels = confident.sort_values('max_slope_per_year', ascending=False).head(8)

    dates = pd.to_datetime(df_ndvi.columns)
    years = dates.year

    for pid in top_pixels.index:
        slope = top_pixels.loc[pid, 'max_slope_per_year']
        r2 = top_pixels.loc[pid, 'r2']
        onset = top_pixels.loc[pid, 'onset_year']
        ndmi_slope = top_pixels.loc[pid, 'co_ndmi_slope']

        y_raw = df_ndvi.loc[pid]

        # Adjust layout to leave room for maps on the right
        fig, ax = plt.subplots(figsize=(16, 7))
        plt.subplots_adjust(right=0.75) 

        # Plot full raw data context
        ax.plot(dates, y_raw, 'k.', alpha=0.15, label="NDVI (Raw)")
        ax.plot(dates, y_raw.rolling(window=7, min_periods=1).mean(), 'k-', alpha=0.4, linewidth=1, label="NDVI (Smoothed)")

        if df_ndmi is not None:
            ndmi_raw = df_ndmi.loc[pid]
            ax.plot(dates, ndmi_raw.rolling(window=7, min_periods=1).mean(), 'b-', alpha=0.3, linewidth=1, label="NDMI (Smoothed)")

        # Highlight anomaly window
        window_mask = (years >= onset) & (years < onset + WINDOW_YEARS)
        window_dates = dates[window_mask]
        window_data = y_raw[window_mask]

        if len(window_dates) > 0:
            ax.plot(window_dates, window_data, 'g.', alpha=0.8, label=f"Anomaly Window ({onset}-{onset+WINDOW_YEARS})")

            t = (window_dates - window_dates[0]).days / 365.25
            intercept = top_pixels.loc[pid, 'intercept']
            trend_line = intercept + slope * t
            ax.plot(window_dates, trend_line, 'r-', linewidth=3, label=f"NDVI Trend (+{slope:.3f}/yr)")
            ax.axvspan(window_dates.min(), window_dates.max(), color='green', alpha=0.1)

        ndmi_str = f", NDMI Slope: {ndmi_slope:.3f}" if not np.isnan(ndmi_slope) else ""
        ax.set_title(f"Episodic Greening - Pixel {pid}\nPeak NDVI Rate: +{slope:.3f}/yr (Onset: {onset}, R2: {r2:.2f}{ndmi_str})")
        ax.set_ylim(-0.1, 0.9)
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

        # --- MAP INSETS ---
        if dem_data is not None:
            px, py = map(float, pid.split('_'))

            # Map 1: Full Island Context
            ax_map1 = fig.add_axes([0.77, 0.55, 0.2, 0.35]) 
            ax_map1.imshow(dem_data, extent=dem_extent, cmap='terrain', alpha=0.7)
            ax_map1.plot(px, py, 'r*', markersize=10, markeredgecolor='black')
            ax_map1.set_title("Island Context")
            ax_map1.set_xticks([]); ax_map1.set_yticks([])

            # Map 2: 1km Zoom
            ax_map2 = fig.add_axes([0.77, 0.10, 0.2, 0.35])
            ax_map2.imshow(dem_data, extent=dem_extent, cmap='terrain', alpha=0.8)
            ax_map2.plot(px, py, 'r*', markersize=12, markeredgecolor='black')
            # 1km bounds = +/- 500m
            ax_map2.set_xlim(px - 500, px + 500)
            ax_map2.set_ylim(py - 500, py + 500)
            ax_map2.set_title("1km Zoom")
            ax_map2.set_xticks([]); ax_map2.set_yticks([])

        plt.savefig(os.path.join(output_dir, f"episodic_trend_{pid}.png"), dpi=150)
        plt.close()

def main():
    df_ndvi = load_and_clean_data(NDVI_PATH)
    df_ndmi = load_and_clean_data(NDMI_PATH, limit_low=-1.0) # NDMI has different lower bounds

    if df_ndvi is None: return

    results = run_rolling_harmonic_regression(df_ndvi, df_ndmi)

    export_raster(results, 'max_slope_per_year', OUTPUT_MAX_SLOPE_TIF)
    export_raster(results, 'onset_year', OUTPUT_MAX_YEAR_TIF, dtype='int16', nodata=-1)
    export_raster(results, 'r2', OUTPUT_R2_TIF)

    # Filter Vector Hotspots (including NDMI in output)
    greening_mask = (results['max_slope_per_year'] > STRONG_TREND_THRESHOLD) & (results['r2'] > 0.3)
    hotspots = results[greening_mask].copy()

    print(f"Initial hotspots: {len(hotspots)}")

    # 3x3 DEDUPLICATION: Remove the upsampling redundancy
    # 10m pixels derived from a 30m source will share identical regression stats
    hotspots_dedup = hotspots.drop_duplicates(subset=['max_slope_per_year', 'onset_year', 'r2'])

    print(f"Found {len(hotspots_dedup)} unique 30m pixels with distinct episodic greening events.")

    if not hotspots_dedup.empty:
        geoms = [Point(float(pid.split('_')[0]), float(pid.split('_')[1])) for pid in hotspots_dedup.index]
        gdf = gpd.GeoDataFrame(hotspots_dedup, geometry=geoms, crs="EPSG:32635")
        gdf.to_file(OUTPUT_GPKG, driver="GPKG")
        print(f"Saved hotspots to {OUTPUT_GPKG}")

        plot_top_episodic_trends(hotspots_dedup, df_ndvi, df_ndmi, PLOT_DIR)

if __name__ == "__main__":
    main()
