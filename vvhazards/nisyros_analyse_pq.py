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
from rasterio.transform import Affine, from_origin
import os
import ee
import geemap

# --- CONFIGURATION ---
DATA_DIR = "./nisyros_data"
NDVI_PATH = os.path.join(DATA_DIR, "nisyros_ndvi_wide.parquet")
NDMI_PATH = os.path.join(DATA_DIR, "nisyros_ndmi_wide.parquet")
CONTEXT_PATH = os.path.join(DATA_DIR, "nisyros_spectral_context.parquet")
DEM_PATH = os.path.join(DATA_DIR, "nisyros_terrain.tif")
OUTPUT_GPKG = os.path.join(DATA_DIR, "nisyros_anomalies.gpkg")
OUTPUT_CLUSTERS_TIF = os.path.join(DATA_DIR, "nisyros_environmental_zones.tif")

def load_and_align_data():
    """
    Loads NDVI, NDMI, and Context. Aligns them by index (pixel_id).
    """
    print("Loading Parquet Datasets...")
    
    if not os.path.exists(NDVI_PATH):
        raise FileNotFoundError("Run raster processing first to generate NDVI wide file.")
    if not os.path.exists(CONTEXT_PATH):
        raise FileNotFoundError("Run context generation script first.")

    # Load DataFrames
    df_ndvi = pd.read_parquet(NDVI_PATH)
    df_context = pd.read_parquet(CONTEXT_PATH)
    
    # Optional: Load NDMI if available
    df_ndmi = None
    if os.path.exists(NDMI_PATH):
        print("  Found NDMI data, loading...")
        df_ndmi = pd.read_parquet(NDMI_PATH)

    # ALIGNMENT: Intersect indices
    # We only analyze pixels that have both NDVI history AND Spectral Context
    common_ids = df_ndvi.index.intersection(df_context.index)
    
    print(f"  NDVI Pixels: {len(df_ndvi)}")
    print(f"  Context Pixels: {len(df_context)}")
    print(f"  Intersecting Valid Pixels: {len(common_ids)}")
    
    if len(common_ids) == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df_ndvi = df_ndvi.loc[common_ids]
    df_context = df_context.loc[common_ids]
    if df_ndmi is not None:
        df_ndmi = df_ndmi.loc[common_ids]
        
    return df_ndvi, df_ndmi, df_context

def calculate_terrain_locally(dem_array, transform, nodata=-9999):
    """
    Calculates Slope and Aspect from a numpy DEM array.
    """
    print("  Calculating Slope/Aspect locally using Numpy...")
    
    dx = transform[0]
    dy = -transform[4] 
    
    is_valid = (dem_array != nodata) & (~np.isnan(dem_array))
    
    gy, gx = np.gradient(dem_array, dy, dx)
    
    slope_rad = np.arctan(np.sqrt(gx**2 + gy**2))
    slope_deg = np.degrees(slope_rad)
    
    aspect_rad = np.arctan2(-gx, gy) 
    aspect_deg = np.degrees(aspect_rad)
    aspect_deg = (aspect_deg + 360) % 360
    
    slope_deg[~is_valid] = np.nan
    aspect_deg[~is_valid] = np.nan
    
    return slope_deg.astype('float32'), aspect_deg.astype('float32')

def get_terrain_features(pixel_ids, output_dir=DATA_DIR):
    """
    Downloads DEM from GEE (if needed) and samples it for the given pixel_ids.
    Fix: Calculates Slope/Aspect locally if DEM exists to avoid GEE errors.
    """
    print("Preparing Terrain Features...")
    
    # 1. Parse Pixel IDs to Geometry
    print("  Parsing geometries...")
    coords = []
    try:
        coords = [tuple(map(float, pid.split('_'))) for pid in pixel_ids]
    except ValueError:
        print("  Error parsing coordinates. Check pixel_id format.")
        return pd.DataFrame()
            
    if not coords:
        print("  No valid coordinates found to sample.")
        return pd.DataFrame()

    # Calculate bounds
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)

    # 2. Check/Prepare DEM File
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
        
        geemap.download_ee_image(
            dem, 
            filename=DEM_PATH, 
            region=region, 
            scale=30, 
            crs='EPSG:32635',
            overwrite=True
        )

    # 3. Open, Recalculate Slope/Aspect, and Update File
    with rasterio.open(DEM_PATH, 'r+') as src:
        print(f"  Opening DEM: {src.width}x{src.height}")
        dem_data = src.read(1)
        
        slope, aspect = calculate_terrain_locally(dem_data, src.transform, src.nodata)
        
        profile = src.profile.copy()
        profile.update(count=3, dtype='float32', nodata=np.nan)
        
    print("  Writing corrected Terrain TIFF (DEM, Slope, Aspect)...")
    with rasterio.open(DEM_PATH, 'w', **profile) as dst:
        dst.write(dem_data.astype('float32'), 1)
        dst.write(slope, 2)
        dst.write(aspect, 3)
        dst.set_band_description(1, 'Elevation')
        dst.set_band_description(2, 'Slope')
        dst.set_band_description(3, 'Aspect')

    # 4. Sample Raster
    print("  Sampling terrain variables...")
    with rasterio.open(DEM_PATH) as src:
        sampled = list(src.sample(coords))
        nodata_val = src.nodata
        
    df_terrain = pd.DataFrame(sampled, columns=['elevation', 'slope', 'aspect'], index=pixel_ids)
    
    if nodata_val is not None:
        df_terrain.replace(nodata_val, np.nan, inplace=True)
    
    valid_counts = df_terrain.count()
    print(f"  Valid Terrain Samples per column:\n{valid_counts}")
    
    if df_terrain.isnull().all().all():
        print("CRITICAL WARNING: Terrain dataframe is entirely empty/NaN!")
        
    return df_terrain

def export_clusters_as_raster(results_df, output_path):
    """
    Reconstructs a raster from the pixel_id index and cluster labels.
    """
    print(f"Rasterizing clusters to {output_path}...")
    
    # 1. Parse Coordinates from Index
    coords = [tuple(map(float, pid.split('_'))) for pid in results_df.index]
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    
    # 2. Determine Raster Bounds and Resolution
    # Assuming 10m resolution (Sentinel-2)
    res = 10.0
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    
    # Snap to grid
    width = int(round((max_x - min_x) / res)) + 1
    height = int(round((max_y - min_y) / res)) + 1
    
    transform = from_origin(min_x - res/2, max_y + res/2, res, res)
    
    # 3. Create Array
    # Initialize with -1 (NoData)
    cluster_arr = np.full((height, width), -1, dtype=np.int16)
    
    # Map coordinates to array indices
    # col = (x - origin_x) / res
    # row = (origin_y - y) / res
    col_indices = np.round((np.array(xs) - (min_x)) / res).astype(int)
    row_indices = np.round(((max_y) - np.array(ys)) / res).astype(int)
    
    # Clip indices to ensure they fit (floating point jitter safety)
    col_indices = np.clip(col_indices, 0, width - 1)
    row_indices = np.clip(row_indices, 0, height - 1)
    
    # Assign values
    cluster_arr[row_indices, col_indices] = results_df['cluster'].values
    
    # 4. Write
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=1,
        dtype='int16',
        crs='EPSG:32635',
        transform=transform,
        nodata=-1
    ) as dst:
        dst.write(cluster_arr, 1)

def run_analysis(n_clusters=40, contamination=0.01):
    # 1. Load Data
    df_ndvi, df_ndmi, df_spectral = load_and_align_data()
    
    if df_ndvi.empty:
        print("\nCRITICAL ERROR: No intersecting data found.")
        return

    # 2. Get Terrain
    df_terrain = get_terrain_features(df_ndvi.index)
    
    # 3. Combine Context
    df_context = pd.concat([df_spectral, df_terrain], axis=1)
    
    # Sanitization
    df_context.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    initial_len = len(df_context)
    df_context.dropna(inplace=True) 
    final_len = len(df_context)
    
    if initial_len != final_len:
        print(f"  Dropped {initial_len - final_len} pixels due to invalid/missing context data.")
    
    if df_context.empty:
        print("CRITICAL ERROR: All pixels dropped.")
        return

    # Align again
    valid_ids = df_context.index.intersection(df_ndvi.index)
    df_context = df_context.loc[valid_ids]
    df_ndvi = df_ndvi.loc[valid_ids]
    
    print(f"Data ready for Clustering. Dimensions: {len(valid_ids)} pixels.")

    # 4. K-Means Clustering
    print(f"Running K-Means with {n_clusters} clusters...")
    
    scaler = RobustScaler()
    context_scaled = scaler.fit_transform(df_context)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(context_scaled)
    
    results = pd.DataFrame(index=valid_ids)
    results['cluster'] = labels
    results['anomaly'] = 1 
    results['score'] = 0.0
    
    # EXPORT CLUSTERS RASTER
    export_clusters_as_raster(results, OUTPUT_CLUSTERS_TIF)
    
    # 5. Isolation Forest (Per Cluster)
    print("Running Per-Cluster Isolation Forest...")
    
    df_ndvi_interp = df_ndvi.interpolate(axis=1, limit_direction='both').fillna(0)

    for c in range(n_clusters):
        cluster_mask = (results['cluster'] == c)
        cluster_ids = results[cluster_mask].index
        
        if len(cluster_ids) < 50:
            continue
            
        X_cluster = df_ndvi_interp.loc[cluster_ids]
        
        iso = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
        preds = iso.fit_predict(X_cluster)
        scores = iso.decision_function(X_cluster)
        
        results.loc[cluster_ids, 'anomaly'] = preds
        results.loc[cluster_ids, 'score'] = scores
        
        print(f"  Cluster {c}: {len(cluster_ids)} pixels, {list(preds).count(-1)} anomalies.")

    # 6. Visualization & Export
    anomalies = results[results['anomaly'] == -1]
    print(f"Total Anomalies Detected: {len(anomalies)}")
    
    if anomalies.empty:
        print("No anomalies found.")
        return

    print("Exporting results...")
    geoms = []
    for pid in anomalies.index:
        x, y = map(float, pid.split('_'))
        geoms.append(Point(x, y))
        
    gdf_anom = gpd.GeoDataFrame(anomalies, geometry=geoms, crs="EPSG:32635")
    # Include cluster ID in the export
    gdf_anom.to_file(OUTPUT_GPKG, driver="GPKG")
    print(f"Saved anomalies to {OUTPUT_GPKG}")
    
    plot_top_anomalies(anomalies, df_ndvi, df_ndmi, results)

def plot_top_anomalies(anomalies, df_ndvi, df_ndmi, results):
    if anomalies.empty:
        print("No anomalies to plot.")
        return

    top_ids = anomalies.sort_values('score').head(5).index
    
    for idx in top_ids:
        cluster = results.loc[idx, 'cluster']
        
        cluster_ids = results[results['cluster'] == cluster].index
        cluster_mean = df_ndvi.loc[cluster_ids].mean(axis=0)
        
        pixel_ndvi = df_ndvi.loc[idx]
        pixel_ndmi = df_ndmi.loc[idx] if df_ndmi is not None else None
        
        dates = pd.to_datetime(df_ndvi.columns)
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.plot(dates, cluster_mean, 'g--', alpha=0.5, label=f"Cluster {cluster} Mean NDVI")
        ax.plot(dates, pixel_ndvi, 'r-', linewidth=2, label="Pixel NDVI (Anomaly)")
        
        if pixel_ndmi is not None:
            ax.plot(dates, pixel_ndmi, 'b-', alpha=0.6, linewidth=1.5, label="Pixel NDMI")
            
        ax.set_title(f"Anomaly {idx} (Score: {results.loc[idx, 'score']:.3f})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        
        plt.savefig(f"anomaly_report_{idx}.png", dpi=300)
        plt.close()

if __name__ == "__main__":
    run_analysis()
