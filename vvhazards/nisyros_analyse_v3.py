import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, RobustScaler
from shapely.geometry import Point
import rasterio
from rasterio.transform import from_origin
import os
import ee
import geemap

# --- CONFIGURATION ---
DATA_DIR = "./nisyros_data"
NDVI_PATH = os.path.join(DATA_DIR, "nisyros_ndvi_wide.parquet")
NDMI_PATH = os.path.join(DATA_DIR, "nisyros_ndmi_wide.parquet")
CONTEXT_PATH = os.path.join(DATA_DIR, "nisyros_spectral_context.parquet")
DEM_PATH = os.path.join(DATA_DIR, "nisyros_terrain.tif")
OUTPUT_GPKG = os.path.join(DATA_DIR, "nisyros_anomalies_residuals.gpkg")
OUTPUT_CLUSTERS_TIF = os.path.join(DATA_DIR, "nisyros_environmental_zones.tif")

# Analysis Parameters
MIN_VALID_DATA_PCT = 0.30  # Drop pixels with < 30% valid data
DESPIKE_WINDOW = 5         # Rolling window size for spike detection
DESPIKE_THRESHOLD = 0.15   # Max allowed jump in NDVI (absolute value) within window

def load_data():
    """Loads datasets and aligns them."""
    print("Loading Parquet Datasets...")
    if not os.path.exists(NDVI_PATH) or not os.path.exists(CONTEXT_PATH):
        raise FileNotFoundError("Missing input parquet files.")

    df_ndvi = pd.read_parquet(NDVI_PATH)
    df_context = pd.read_parquet(CONTEXT_PATH)
    
    # Align
    common_ids = df_ndvi.index.intersection(df_context.index)
    
    if len(common_ids) == 0:
        return None, None, None

    df_ndvi = df_ndvi.loc[common_ids]
    df_context = df_context.loc[common_ids]
    
    # Load NDMI if exists
    df_ndmi = None
    if os.path.exists(NDMI_PATH):
        df_ndmi = pd.read_parquet(NDMI_PATH).loc[common_ids]
        
    return df_ndvi, df_ndmi, df_context

def clean_time_series(df, metric_name="NDVI"):
    """
    1. Filters pixels with low data density.
    2. Despikes time series (removes rapid transient noise).
    3. Interpolates remaining gaps.
    """
    print(f"Cleaning {metric_name} Time Series...")
    initial_count = len(df)
    
    # 1. Density Filter
    valid_pct = df.notna().mean(axis=1)
    df_dense = df[valid_pct >= MIN_VALID_DATA_PCT].copy()
    
    dropped = initial_count - len(df_dense)
    print(f"  Dropped {dropped} pixels ({dropped/initial_count:.1%}) due to insufficient data (<{MIN_VALID_DATA_PCT:.0%}).")
    
    if df_dense.empty:
        return df_dense

    # 2. Despiking (Temporal Outlier Removal)
    print("  Despiking (removing rapid transient artifacts)...")
    
    # Modern Pandas: Transpose to roll along time (axis 0 of Transpose)
    df_T = df_dense.T
    rolling_median_T = df_T.rolling(window=DESPIKE_WINDOW, center=True).median()
    rolling_median = rolling_median_T.T
    
    diff = np.abs(df_dense - rolling_median)
    is_spike = diff > DESPIKE_THRESHOLD
    df_dense[is_spike] = np.nan
    
    spike_count = is_spike.sum().sum()
    print(f"  Masked {spike_count} spike artifacts.")

    # 3. Interpolation
    print("  Interpolating gaps...")
    df_interp = df_dense.interpolate(method='linear', axis=1, limit_direction='both')
    
    # Modern Pandas: Use bfill/ffill methods directly
    df_interp = df_interp.bfill(axis=1).ffill(axis=1)
    
    return df_interp

def calculate_harmonic_residuals(df_clean):
    """
    Fits a harmonic model (Seasonality + Trend) to every pixel and returns the Residuals.
    Model: y = a + bt + c*cos(2*pi*t) + d*sin(2*pi*t)
    """
    print("Calculating Harmonic Residuals (Seasonality Removal)...")
    
    dates = pd.to_datetime(df_clean.columns)
    t = (dates - dates[0]).days / 365.25
    
    n_dates = len(t)
    X = np.column_stack([
        np.ones(n_dates),
        t,
        np.cos(2 * np.pi * t),
        np.sin(2 * np.pi * t)
    ])
    
    Y = df_clean.values.T
    
    # coeffs shape: (4, n_pixels)
    coeffs, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    
    Y_pred = X @ coeffs
    residuals = Y.T - Y_pred.T
    
    df_resid = pd.DataFrame(residuals, index=df_clean.index, columns=df_clean.columns)
    
    return df_resid, df_clean, coeffs

def get_terrain_features(pixel_ids, output_dir=DATA_DIR):
    """Downloads/Samples DEM. Calculates Slope/Aspect locally if needed."""
    print("Preparing Terrain Features...")
    
    try:
        coords = [tuple(map(float, pid.split('_'))) for pid in pixel_ids]
    except ValueError:
        return pd.DataFrame()
    
    if not coords:
        return pd.DataFrame()

    # Calculate Bounds
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)

    # Download if missing
    need_download = not os.path.exists(DEM_PATH)
    if need_download:
        print("  Downloading Copernicus DEM from GEE...")
        try:
            ee.Initialize()
        except:
            ee.Authenticate()
            ee.Initialize()
            
        region = ee.Geometry.Rectangle([minx, miny, maxx, maxy], 'EPSG:32635', False)
        dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30")
        dem = dem_col.filterBounds(region).mosaic().select('DEM')
        geemap.download_ee_image(dem, filename=DEM_PATH, region=region, scale=30, crs='EPSG:32635', overwrite=True)

    # Open and process
    # We open in 'r+' to allow updating if we need to calculate slope/aspect
    with rasterio.open(DEM_PATH, 'r+') as src:
        # Check if we already have 3 bands (Elev, Slope, Aspect)
        if src.count == 3:
            print("  Sampling from existing 3-band Terrain file...")
            sampled = list(src.sample(coords))
            nodata_val = src.nodata
            # Create DataFrame with 3 columns
            df_terrain = pd.DataFrame(sampled, columns=['elevation', 'slope', 'aspect'], index=pixel_ids)
            
        else:
            print("  Calculating Slope/Aspect locally (updating TIFF)...")
            dem_data = src.read(1)
            dx, dy = src.transform[0], -src.transform[4]
            
            # Numpy Gradients
            gy, gx = np.gradient(dem_data, dy, dx)
            slope = np.degrees(np.arctan(np.sqrt(gx**2 + gy**2)))
            aspect = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360
            
            # Write back to file (requires creating a new file context usually, but we can do in-memory DF)
            # To ensure consistency for future runs, we should ideally write it.
            # However, for now, let's just sample from the arrays we just calculated to avoid complex IO.
            
            # Convert map coordinates to array indices for sampling
            # col = (x - x0) / dx
            # row = (y0 - y) / dy
            
            row_indices, col_indices = rasterio.transform.rowcol(src.transform, xs, ys)
            
            # Clip indices
            row_indices = np.clip(row_indices, 0, src.height - 1)
            col_indices = np.clip(col_indices, 0, src.width - 1)
            
            elev_samp = dem_data[row_indices, col_indices]
            slope_samp = slope[row_indices, col_indices]
            aspect_samp = aspect[row_indices, col_indices]
            
            df_terrain = pd.DataFrame({
                'elevation': elev_samp,
                'slope': slope_samp,
                'aspect': aspect_samp
            }, index=pixel_ids)
            
            nodata_val = src.nodata

    # Clean Nodata
    if nodata_val is not None:
        df_terrain.replace(nodata_val, np.nan, inplace=True)
        
    return df_terrain

def export_clusters_as_raster(results_df, output_path):
    print(f"Rasterizing clusters to {output_path}...")
    coords = [tuple(map(float, pid.split('_'))) for pid in results_df.index]
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    
    res = 10.0
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    
    width = int(round((max_x - min_x) / res)) + 1
    height = int(round((max_y - min_y) / res)) + 1
    transform = from_origin(min_x - res/2, max_y + res/2, res, res)
    
    cluster_arr = np.full((height, width), -1, dtype=np.int16)
    col_indices = np.clip(np.round((np.array(xs) - min_x) / res).astype(int), 0, width - 1)
    row_indices = np.clip(np.round((max_y - np.array(ys)) / res).astype(int), 0, height - 1)
    
    cluster_arr[row_indices, col_indices] = results_df['cluster'].values
    
    with rasterio.open(output_path, 'w', driver='GTiff', height=height, width=width, count=1, dtype='int16', crs='EPSG:32635', transform=transform, nodata=-1) as dst:
        dst.write(cluster_arr, 1)

def run_analysis(n_clusters=20, contamination=0.005): 
    # 1. Load
    df_ndvi_raw, df_ndmi_raw, df_spectral = load_data()
    if df_ndvi_raw is None: return

    # 2. Clean NDVI (Density Filter + Despike + Interpolate)
    df_ndvi_clean = clean_time_series(df_ndvi_raw, "NDVI")
    
    # 3. Clean Context (Align with cleaned NDVI)
    valid_ids = df_ndvi_clean.index
    df_spectral = df_spectral.loc[valid_ids]
    
    # 4. Harmonic Regression (Get Residuals)
    df_residuals, df_fitted_trend, _ = calculate_harmonic_residuals(df_ndvi_clean)
    
    # 5. Get Terrain
    df_terrain = get_terrain_features(valid_ids)
    
    # 6. Clustering Context (Spectral + Terrain)
    print(f"Running K-Means (n={n_clusters}) on Context...")
    df_context = pd.concat([df_spectral, df_terrain], axis=1)
    df_context.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_context.dropna(inplace=True)
    
    # Sync again
    final_ids = df_context.index
    df_residuals = df_residuals.loc[final_ids]
    df_ndvi_clean = df_ndvi_clean.loc[final_ids] # Need for plotting later
    
    scaler = RobustScaler()
    context_scaled = scaler.fit_transform(df_context)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(context_scaled)
    
    results = pd.DataFrame(index=final_ids)
    results['cluster'] = labels
    results['anomaly'] = 1
    results['score'] = 0.0
    
    export_clusters_as_raster(results, OUTPUT_CLUSTERS_TIF)
    
    # 7. Anomaly Detection on RESIDUALS
    print("Running Isolation Forest on NDVI Residuals...")
    
    for c in range(n_clusters):
        cluster_mask = (results['cluster'] == c)
        cluster_ids = results[cluster_mask].index
        
        if len(cluster_ids) < 50: continue
            
        # Analyze Residuals
        X_cluster = df_residuals.loc[cluster_ids]
        
        iso = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
        preds = iso.fit_predict(X_cluster)
        scores = iso.decision_function(X_cluster)
        
        results.loc[cluster_ids, 'anomaly'] = preds
        results.loc[cluster_ids, 'score'] = scores
        
        anom_count = list(preds).count(-1)
        if anom_count > 0:
            print(f"  Cluster {c}: {anom_count} anomalies.")

    # 8. Export
    anomalies = results[results['anomaly'] == -1]
    print(f"Total Anomalies: {len(anomalies)}")
    
    if not anomalies.empty:
        geoms = [Point(float(pid.split('_')[0]), float(pid.split('_')[1])) for pid in anomalies.index]
        gdf_anom = gpd.GeoDataFrame(anomalies, geometry=geoms, crs="EPSG:32635")
        gdf_anom.to_file(OUTPUT_GPKG, driver="GPKG")
        print(f"Saved to {OUTPUT_GPKG}")
        
        # Pass the CLEAN data for plotting
        plot_top_anomalies(anomalies, df_ndvi_clean, df_residuals, results)

def plot_top_anomalies(anomalies, df_clean, df_residuals, results):
    if anomalies.empty: return

    # Plot top 5 most anomalous
    top_ids = anomalies.sort_values('score').head(5).index
    dates = pd.to_datetime(df_clean.columns)
    
    for idx in top_ids:
        cluster = results.loc[idx, 'cluster']
        
        # Data
        raw_series = df_clean.loc[idx]
        resid_series = df_residuals.loc[idx]
        
        # Cluster Avg
        cluster_ids = results[results['cluster'] == cluster].index
        cluster_avg = df_clean.loc[cluster_ids].mean(axis=0)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
        
        # Behavior
        ax1.plot(dates, cluster_avg, 'g--', alpha=0.6, label=f"Cluster {cluster} Mean")
        ax1.plot(dates, raw_series, 'k-', linewidth=1.5, label="Pixel NDVI")
        ax1.set_ylabel("NDVI")
        ax1.legend(loc='upper left')
        ax1.set_title(f"Anomaly {idx} (Score: {results.loc[idx, 'score']:.3f})")
        ax1.grid(True, alpha=0.3)
        
        # Residuals
        ax2.plot(dates, resid_series, 'r-', linewidth=1, label="Residuals")
        ax2.axhline(0, color='black', linestyle=':', alpha=0.5)
        ax2.set_ylabel("Residual Amplitude")
        ax2.legend(loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        
        plt.tight_layout()
        plt.savefig(f"anomaly_report_{idx}.png", dpi=300)
        plt.close()

if __name__ == "__main__":
    run_analysis()
