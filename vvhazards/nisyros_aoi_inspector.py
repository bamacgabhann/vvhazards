import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from shapely.geometry import Point
import numpy as np
import os
import sys

# --- CONFIGURATION ---
DATA_DIR = "./nisyros_data"
AOI_PATH = os.path.join(DATA_DIR, "aoi.gpkg")
NDVI_PATH = os.path.join(DATA_DIR, "nisyros_ndvi_wide.parquet")
NDMI_PATH = os.path.join(DATA_DIR, "nisyros_ndmi_wide.parquet")
OUTPUT_DIR = os.path.join(DATA_DIR, "aoi_plots")

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    print("--- Nisyros AOI Pixel Inspector ---")

    # 1. Load AOI
    if not os.path.exists(AOI_PATH):
        print(f"Error: AOI file not found at {AOI_PATH}")
        sys.exit(1)
        
    print("Loading Area of Interest...")
    gdf_aoi = gpd.read_file(AOI_PATH)
    
    # Ensure CRS matches the data (EPSG:32635 for Nisyros UTM)
    if gdf_aoi.crs.to_epsg() != 32635:
        print(f"Reprojecting AOI from {gdf_aoi.crs} to EPSG:32635...")
        gdf_aoi = gdf_aoi.to_crs(epsg=32635)

    # 2. Load Data Headers
    print("Loading Dataset Indices...")
    try:
        df_ndvi = pd.read_parquet(NDVI_PATH)
        
        if os.path.exists(NDMI_PATH):
            df_ndmi = pd.read_parquet(NDMI_PATH)
        else:
            df_ndmi = None
            print("Warning: NDMI file not found. Plotting NDVI only.")
            
    except Exception as e:
        print(f"Error loading parquet files: {e}")
        sys.exit(1)

    # 3. Filter Pixels within AOI
    print("Identifying pixels within AOI...")
    
    # Parse coordinates into a temporary dataframe
    # Robust parsing method to handle potential index formatting issues
    print("Parsing coordinates from index...")
    try:
        # Force conversion to string to ensure split works
        indices = df_ndvi.index.astype(str)
        
        # Use list comprehension for speed and safety
        # Splitting "X_Y" into [X, Y]
        coords_list = [idx.split('_') for idx in indices]
        
        # Convert to numpy array of floats
        coords = np.array(coords_list, dtype=float)
        
        df_coords = pd.DataFrame(coords, columns=['x', 'y'], index=df_ndvi.index)
        
    except Exception as e:
        print(f"Error parsing coordinates: {e}")
        # Print debug info to help diagnose if it fails again
        print("Debug - First 5 indices:", df_ndvi.index[:5].tolist())
        sys.exit(1)
    
    # Get AOI bounds
    minx, miny, maxx, maxy = gdf_aoi.total_bounds
    
    # Bounding Box Filter (Fast)
    mask_bbox = (
        (df_coords['x'] >= minx) & (df_coords['x'] <= maxx) &
        (df_coords['y'] >= miny) & (df_coords['y'] <= maxy)
    )
    candidates = df_coords[mask_bbox]
    
    if candidates.empty:
        print("No pixels found within the AOI bounding box.")
        sys.exit(0)
        
    print(f"Found {len(candidates)} candidate pixels in bounding box. Checking precise geometry...")
    
    # Precise Point-in-Polygon Check (Slower)
    points = [Point(xy) for xy in zip(candidates.x, candidates.y)]
    gs_points = gpd.GeoSeries(points, index=candidates.index, crs="EPSG:32635")
    
    # Spatial Join / Intersects
    aoi_geom = gdf_aoi.geometry.unary_union
    mask_precise = gs_points.within(aoi_geom)
    
    target_ids = candidates[mask_precise].index
    
    print(f"Confirmed {len(target_ids)} pixels exactly inside the AOI.")
    
    if len(target_ids) == 0:
        print("No pixels found inside the specific AOI polygon.")
        sys.exit(0)

    # 4. Generate Plots
    print(f"Generating plots in {OUTPUT_DIR}...")
    
    dates = pd.to_datetime(df_ndvi.columns)
    
    for i, pid in enumerate(target_ids):
        series_ndvi = df_ndvi.loc[pid]
        series_ndmi = df_ndmi.loc[pid] if df_ndmi is not None else None
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot NDVI (Green)
        ax.plot(dates, series_ndvi, color='green', marker='.', linestyle='-', linewidth=0.5, markersize=3, alpha=0.8, label='NDVI (Vegetation)')
        
        # Plot NDMI (Blue)
        if series_ndmi is not None:
            ax.plot(dates, series_ndmi, color='blue', marker='.', linestyle='-', linewidth=0.5, markersize=3, alpha=0.6, label='NDMI (Moisture)')
            
        ax.set_title(f"Pixel: {pid} (In AOI)")
        ax.set_ylabel("Index Value")
        ax.set_ylim(-0.2, 1.0)
        ax.axhline(0, color='black', linewidth=0.5)
        
        ax.grid(True, which='major', alpha=0.3)
        ax.legend(loc='upper right')
        
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        plt.xticks(rotation=45)
        
        filename = f"pixel_{pid}.png"
        filepath = os.path.join(OUTPUT_DIR, filename)
        plt.tight_layout()
        plt.savefig(filepath, dpi=150)
        plt.close()
        
        if (i + 1) % 10 == 0:
            print(f"Saved {i + 1}/{len(target_ids)} plots...")

    print("Done.")

if __name__ == "__main__":
    main()
