import sys
import re
import os

# --- AGGRESSIVE DEPENDENCY DEBUGGING ---
try:
    import ee
    if hasattr(ee, '__file__'):
        print(f"DEBUG: 'ee' module loaded from: {ee.__file__}")

    missing_attrs = []
    if not hasattr(ee, 'Initialize'): missing_attrs.append('Initialize')
    if not hasattr(ee, 'FeatureCollection'): missing_attrs.append('FeatureCollection')
    if not hasattr(ee, 'ImageCollection'): missing_attrs.append('ImageCollection')

    if missing_attrs:
        print(f"\nCRITICAL ERROR: The 'ee' module is missing required attributes: {missing_attrs}")
        sys.exit(1)

except ImportError:
    print("CRITICAL ERROR: Could not import 'ee'. Please run: uv add earthengine-api")
    sys.exit(1)

try:
    import geemap
except AttributeError as e:
    print(f"\nCRITICAL GEEMAP ERROR: {e}")
    sys.exit(1)

try:
    import geedim
except ImportError:
    print("\nCRITICAL ERROR: 'geedim' is missing.")
    print("Please run: uv add geedim")
    sys.exit(1)

import pandas as pd
import geopandas as gpd
import xarray as xr
import rioxarray
import numpy as np
from shapely.geometry import Point, box

# Initialize Earth Engine
try:
    ee.Initialize(project='natural-hazards-ie')
except Exception:
    ee.Authenticate()
    ee.Initialize(project='natural-hazards-ie')

# --- CONFIGURATION ---
ROI_CENTER = [27.16, 36.58]
DATE_START = '2015-08-02'
DATE_END = '2026-02-16'
OUTPUT_DIR = "./nisyros_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Define Nisyros Geometry
point = ee.Geometry.Point(ROI_CENTER)
nisyros_roi = point.buffer(5000).bounds() 

# --- GEE FUNCTIONS ---

def get_s2_sr_cld_col(aoi, start_date, end_date):
    # Import S2 SR HARMONIZED
    # REMOVED: Cloud filtering. We now download everything.
    s2_sr_col = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(aoi)
        .filterDate(start_date, end_date))

    # Import and filter s2cloudless.
    s2_cloudless_col = (ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY')
        .filterBounds(aoi)
        .filterDate(start_date, end_date))

    # Join the two collections.
    return ee.ImageCollection(ee.Join.saveFirst('s2cloudless').apply(**{
        'primary': s2_sr_col,
        'secondary': s2_cloudless_col,
        'condition': ee.Filter.equals(**{
            'leftField': 'system:index',
            'rightField': 'system:index'
        })
    }))

def add_cloud_bands(img):
    # Handle cases where s2cloudless might be missing for a scene
    # We use a fallback to avoid errors if the join failed
    cloudless_img = ee.Image(img.get('s2cloudless'))
    cld_prb = ee.Algorithms.If(
        cloudless_img,
        cloudless_img.select('probability'),
        ee.Image(0).rename('probability') # Fallback if missing
    )
    return img.addBands(ee.Image(cld_prb).rename('cloud_prob'))

# --- EXECUTION ---

if __name__ == "__main__":
    print("Querying GEE for Sentinel-2 HARMONIZED Collection (Full Archive)...")
    s2_sr_cld_col = get_s2_sr_cld_col(nisyros_roi, DATE_START, DATE_END)
    s2_sr_cld_col = s2_sr_cld_col.map(add_cloud_bands)

    # UPDATED: Bands to download
    # SCL = Scene Classification (The official ESA mask)
    # QA60 = Bitmask for cirrus/opaque clouds
    bands_to_download = [
        'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12', 
        'cloud_prob', 'SCL', 'QA60'
    ]
    
    # Select bands (and ignore images that might lack them, though S2 should be consistent)
    s2_processed = s2_sr_cld_col.select(bands_to_download)

    # Check how many images we found
    count = s2_processed.size().getInfo()
    print(f"Found {count} images in the collection.")

    existing_tifs = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.tif')]
    
    if len(existing_tifs) == 0:
        print(f"Starting download to {OUTPUT_DIR}...")
        
        geemap.download_ee_image_collection(
            s2_processed, 
            out_dir=OUTPUT_DIR, 
            region=nisyros_roi, 
            scale=10, 
            crs='EPSG:32635'
        )
        print("Download complete. Processing to DataFrame...")
    else:
        print(f"Found {len(existing_tifs)} existing TIFs. Processing...")

    # --- LOCAL PROCESSING TO DATAFRAME ---

    def extract_date_from_filename(filename):
        match = re.search(r'(20\d{2})(\d{2})(\d{2})', filename)
        if match:
            return pd.to_datetime(f"{match.group(1)}-{match.group(2)}-{match.group(3)}")
        try:
            return pd.to_datetime(filename, exact=False)
        except:
            return None

    def process_to_dataframe(directory):
        files = [f for f in os.listdir(directory) if f.endswith('.tif')]
        files.sort()
        
        dfs = []
        print(f"Processing {len(files)} files into Vector format...")
        
        # Only these bands should be multiplied by 0.0001
        reflectance_bands = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12']

        for i, f in enumerate(files):
            filepath = os.path.join(directory, f)
            file_date = extract_date_from_filename(f)
            
            if file_date is None:
                continue
            
            if i % 10 == 0:
                print(f"Processing {i}/{len(files)}: {file_date.date()}...")

            try:
                with rioxarray.open_rasterio(filepath) as xds:
                    ds_stacked = xds.to_dataset(dim='band')
                    
                    if 'band_data' in ds_stacked: 
                        df = xds.to_dataframe('value').reset_index()
                    else:
                        df = ds_stacked.to_dataframe().reset_index()

                    # --- FILTERING ---
                    # Only remove rows where ALL spectral bands are 0 or NaN?
                    # Or keep everything since the user wants full control.
                    # We will drop rows where B8 (NIR) is NaN, as that implies outside swath.
                    # But we KEEP 0 values.
                    if 'B8' in df.columns:
                        df = df.dropna(subset=['B8'])

                    # --- SCALING ---
                    # Convert Integer DN to Reflectance
                    for band in reflectance_bands:
                        if band in df.columns:
                            # 0 is a valid value (black), but often treated as nodata.
                            # We keep it as 0.0
                            df[band] = df[band].astype('float32') * 0.0001

                    # --- SCL & QA (Keep as Integer) ---
                    # SCL Map: 0=NoData, 1=Saturated, 2=Dark, 3=Shadow, 4=Veg, 5=Soil, 
                    # 6=Water, 7=CloudLow, 8=CloudMed, 9=CloudHigh, 10=Cirrus, 11=Snow
                    if 'SCL' in df.columns:
                        df['SCL'] = df['SCL'].astype('uint8')
                    
                    if 'QA60' in df.columns:
                        df['QA60'] = df['QA60'].astype('uint16')

                    # Geometry
                    res_x, res_y = 10.0, 10.0
                    dx, dy = res_x / 2, res_y / 2
                    
                    df['geometry_point'] = [Point(x, y) for x, y in zip(df.x, df.y)]
                    df['geometry_poly'] = [
                        box(x - dx, y - dy, x + dx, y + dy) 
                        for x, y in zip(df.x, df.y)
                    ]
                    
                    df['date'] = file_date
                    dfs.append(df)
                    
            except Exception as e:
                print(f"Error processing {f}: {e}")

        if not dfs:
            return gpd.GeoDataFrame()

        print("Concatenating DataFrames...")
        final_df = pd.concat(dfs, ignore_index=True)
        return gpd.GeoDataFrame(final_df, geometry='geometry_poly')

    # Run processing
    gdf = process_to_dataframe(OUTPUT_DIR)
    
    if not gdf.empty:
        out_file = os.path.join(OUTPUT_DIR, "nisyros_full_archive.parquet")
        print(f"Saving to {out_file}...")
        gdf.to_parquet(out_file)
        print("Done.")
    else:
        print("No data processed.")
