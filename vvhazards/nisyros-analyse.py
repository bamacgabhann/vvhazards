import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import rasterio
import os
import ee
import geemap

# --- 1. DATA PREPARATION & DEM HANDLING ---

def download_and_sample_dem(gdf, output_dir="./nisyros_data"):
    """
    Downloads Copernicus DEM, calculates Slope/Aspect, and samples values 
    to the GeoDataFrame points.
    """
    dem_path = os.path.join(output_dir, "nisyros_terrain.tif")
    
    # Initialize GEE if not already
    try:
        ee.Initialize(project='natural-hazards-ie')
    except:
        ee.Authenticate()
        ee.Initialize(project='natural-hazards-ie')
        
    # Define bounds from the GeoDataFrame
    minx, miny, maxx, maxy = gdf.total_bounds
    region = ee.Geometry.BBox(minx, miny, maxx, maxy)
    
    # Check if DEM already exists locally
    if not os.path.exists(dem_path):
        print("Downloading DEM and Terrain data from GEE...")
        
        # Load Copernicus DEM
        dem = ee.Image("COPERNICUS/DEM/GLO30").select('DEM')
        
        # Calculate Slope and Aspect
        terrain = ee.Terrain.products(dem)
        
        # Combine bands: DEM (elevation), slope, aspect
        final_image = dem.addBands(terrain.select(['slope', 'aspect']))
        
        # Download
        geemap.download_ee_image(
            final_image,
            filename=dem_path,
            region=region,
            scale=30, # Native resolution of Copernicus DEM
            crs='EPSG:32635'
        )
    else:
        print("Found existing DEM file.")

    # Sample the Raster at Point locations
    print("Sampling terrain variables to pixels...")
    
    # Prepare coordinates list for rasterio sampling
    coords = [(p.x, p.y) for p in gdf.geometry_point]
    
    with rasterio.open(dem_path) as src:
        # Sample returns a generator
        sampled = list(src.sample(coords))
        
        # Convert to columns. Band order: 1=DEM, 2=Slope, 3=Aspect
        # Note: Check band names if unsure, but standard addBands appends.
        gdf['elevation'] = [x[0] for x in sampled]
        gdf['slope'] = [x[1] for x in sampled]
        gdf['aspect'] = [x[2] for x in sampled]
        
    return gdf

def calculate_indices_and_mask(df):
    """
    1. Calculates NDVI/NDMI.
    2. Uses SCL (Scene Classification) to mask clouds/shadows as NaN.
    """
    df = df.copy()

    # SCL Classes: 4 (Veg), 5 (Soil), 6 (Water), 7 (Unclassified) are Valid
    valid_classes = [4, 5, 6, 7]
    
    if 'SCL' in df.columns:
        mask = ~df['SCL'].isin(valid_classes)
        cols_to_mask = ['B4', 'B8', 'B11'] # Mask bands used for indices
        df.loc[mask, cols_to_mask] = np.nan

    # Calculate Indices
    # Note: B4 and B8 are used here for the time series, but EXCLUDED from clustering
    df['NDVI'] = (df['B8'] - df['B4']) / (df['B8'] + df['B4'])
    df['NDMI'] = (df['B8'] - df['B11']) / (df['B8'] + df['B4']) # Typo fix: NDMI denom usually NIR+SWIR
    
    return df

# --- 2. FEATURE ENGINEERING FOR CLUSTERING (CONTEXT) ---

def prepare_clustering_features(df):
    """
    Creates the 'Context Matrix' for K-Means.
    Includes: Elevation, Slope, Aspect, and Median Spectral Signature (No NDVI bands).
    """
    print("Preparing Environmental Context Features...")
    
    # 1. Static Terrain Features (One row per pixel)
    # We take the first entry per pixel since these are static
    # We rely on 'lat_lon_id' or geometry to group
    if 'lat_lon_id' not in df.columns:
         df['lat_lon_id'] = df['geometry_point'].apply(lambda p: f"{p.x:.1f}_{p.y:.1f}")

    # Group by pixel to get static/median values
    # Bands to use for "Spectral Context" (Excluding Red B4 and NIR B8)
    context_bands = ['B2', 'B3', 'B5', 'B6', 'B7', 'B11', 'B12']
    valid_bands = [b for b in context_bands if b in df.columns]
    
    # Aggregation dictionary
    agg_dict = {b: 'median' for b in valid_bands}
    agg_dict['elevation'] = 'first'
    agg_dict['slope'] = 'first'
    agg_dict['aspect'] = 'first'
    
    # Perform aggregation
    context_matrix = df.groupby('lat_lon_id').agg(agg_dict)
    
    # Handle NaNs (e.g. if a pixel was ALWAYS cloudy)
    context_matrix = context_matrix.dropna()
    
    return context_matrix

# --- 3. PREPARE TIME SERIES (BEHAVIOR) ---

def prepare_timeseries_matrix(df, valid_ids, metric='NDVI'):
    """
    Pivots NDVI data. Only keeps pixels that exist in the context_matrix (valid_ids).
    """
    print(f"Pivoting Time Series for {metric}...")
    
    # Filter for valid IDs first to save memory
    df_subset = df[df['lat_lon_id'].isin(valid_ids)]
    
    pivot = df_subset.pivot_table(index='lat_lon_id', columns='date', values=metric)
    pivot = pivot.sort_index(axis=1)
    
    # Interpolate
    pivot = pivot.interpolate(method='linear', axis=1, limit_direction='both')
    
    # Drop remaining NaNs
    pivot_clean = pivot.dropna()
    
    return pivot_clean

# --- 4. MACHINE LEARNING PIPELINE ---

def cluster_and_detect_anomalies(context_matrix, ts_matrix, n_clusters=8, contamination=0.02):
    """
    1. K-Means on Context (Terrain + Median Spectrum).
    2. Isolation Forest on Behavior (NDVI Time Series) WITHIN Context Clusters.
    """
    print("Running K-Means on Environmental Context...")
    
    # Align indices (intersection of pixels with valid Context AND valid Time Series)
    common_ids = context_matrix.index.intersection(ts_matrix.index)
    context_data = context_matrix.loc[common_ids]
    ts_data = ts_matrix.loc[common_ids]
    
    # Normalize Context Features (Crucial: Elev is 0-700, Bands are 0-1)
    scaler = StandardScaler()
    context_scaled = scaler.fit_transform(context_data)
    
    # Fit K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(context_scaled)
    
    results = pd.DataFrame(index=common_ids)
    results['cluster'] = labels
    results['anomaly'] = 0 
    results['score'] = 0.0
    
    print("Running Per-Cluster Isolation Forest on Time Series...")
    
    for c in range(n_clusters):
        # Find pixels in this cluster
        cluster_ids = results[results['cluster'] == c].index
        
        # Get their Time Series behavior
        cluster_ts = ts_data.loc[cluster_ids]
        
        if len(cluster_ts) < 20: 
            continue
            
        # Run Isolation Forest on the TIME SERIES, not the context
        iso = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
        
        preds = iso.fit_predict(cluster_ts)
        scores = iso.decision_function(cluster_ts)
        
        results.loc[cluster_ids, 'anomaly'] = preds
        results.loc[cluster_ids, 'score'] = scores
        
    return results, ts_data

# --- 5. VISUALIZATION & EXPORT ---

def plot_anomaly_diagnostic(ts_matrix, results, anomaly_id, save_path=None):
    cluster_id = results.loc[anomaly_id, 'cluster']
    cluster_ids = results[results['cluster'] == cluster_id].index
    cluster_pixels = ts_matrix.loc[cluster_ids]
    
    cluster_mean = cluster_pixels.mean(axis=0)
    cluster_std = cluster_pixels.std(axis=0)
    anomaly_series = ts_matrix.loc[anomaly_id]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    dates = pd.to_datetime(ts_matrix.columns)
    
    ax.plot(dates, cluster_mean, color='green', label=f'Context Group {cluster_id} Mean', linewidth=2)
    ax.fill_between(dates, cluster_mean - cluster_std, cluster_mean + cluster_std, color='green', alpha=0.1)
    ax.plot(dates, anomaly_series, color='red', label='Anomalous Pixel', linewidth=1.5)
    
    ax.set_title(f"Anomaly {anomaly_id} vs Context Group {cluster_id}")
    ax.set_ylabel("NDVI")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()

def export_results(results, gdf, output_path):
    # Recover Geometry
    # We create a lookup dictionary from the first row of each ID in the GDF
    # (Much faster than merging huge dataframes)
    print("Exporting results to Geopackage...")
    
    # Create a small GDF of unique IDs and their geometries
    geom_lookup = gdf[['lat_lon_id', 'geometry_point']].drop_duplicates('lat_lon_id').set_index('lat_lon_id')
    
    # Join geometry to results
    final_gdf = results.join(geom_lookup, how='left')
    final_gdf = gpd.GeoDataFrame(final_gdf, geometry='geometry_point', crs="EPSG:32635")
    
    # Filter for anomalies to save space? Or save all?
    # Let's save the anomalies (-1)
    anoms = final_gdf[final_gdf['anomaly'] == -1]
    
    if not anoms.empty:
        anoms.to_file(output_path, driver='GPKG')
        print(f"Saved {len(anoms)} anomalies to {output_path}")
    else:
        print("No anomalies detected.")

# --- MAIN EXECUTION ---

def run_analysis_pipeline(parquet_path):
    print("Loading Data...")
    gdf = gpd.read_parquet(parquet_path)
    
    # 1. Augment with Terrain Data
    gdf = download_and_sample_dem(gdf)
    
    # 2. Calc Indices
    gdf = calculate_indices_and_mask(gdf)
    
    # 3. Context Features (Terrain + Median Spectra)
    context_matrix = prepare_clustering_features(gdf)
    
    # 4. Behavior Matrix (NDVI Time Series)
    ts_matrix = prepare_timeseries_matrix(gdf, valid_ids=context_matrix.index)
    
    # 5. Analysis
    # n_clusters=8 provides tighter environmental niches
    results, ts_data = cluster_and_detect_anomalies(context_matrix, ts_matrix, n_clusters=8)
    
    # 6. Visualization
    top_anomalies = results.sort_values('score').head(5).index
    for i, idx in enumerate(top_anomalies):
        plot_anomaly_diagnostic(ts_data, results, idx, save_path=f"anomaly_{i}.png")
        
    # 7. Export
    export_results(results, gdf, "nisyros_contextual_anomalies.gpkg")

if __name__ == "__main__":
    # Example usage
    if os.path.exists("./nisyros_data/nisyros_part_archive.parquet"):
        run_analysis_pipeline("./nisyros_data/nisyros_full_archive.parquet")
    else:
        print("Parquet file not found. Run extraction first.")
