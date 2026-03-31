import os
import re
import numpy as np
import pandas as pd
import rasterio
import rioxarray
from rasterio.enums import Resampling
import warnings

warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
INPUT_DIR = "./nisyros_landsat_data"
LAND_MASK_PATH = "./nisyros_data/nisyros-landmask.tif" 
OUTPUT_PARQUET = "./nisyros_data/nisyros_landsat_ndmi_wide.parquet"

# Landsat Collection 2 Scale Factors
SCALE_FACTOR = 0.0000275
OFFSET = -0.2

# Harmonization Coefficients (Roy et al. 2016, RSE - Table 2 RMA Regression)
# Transforms L5/7 (TM/ETM+) to match L8/9 (OLI)
COEFFS = {
    'NIR': {'slope': 0.9842, 'intercept': 0.0016},
    'SWIR1': {'slope': 1.0007, 'intercept': -0.0008}
}

def extract_metadata(filename):
    """
    Extracts Date and Satellite ID from standard GEE export names.
    """
    sat_match = re.search(r'L([CET])0([5789])', filename)
    date_match = re.search(r'(19|20)\d{2}(\d{2})(\d{2})', filename)

    if sat_match and date_match:
        sensor = int(sat_match.group(2)) # 5, 7, 8, or 9
        date_str = f"{date_match.group(0)[0:4]}-{date_match.group(2)}-{date_match.group(3)}"
        return date_str, sensor
    return None, None

def process_landsat_ndmi_stack():
    print("--- Processing Landsat Archive for NDMI ---")

    if not os.path.exists(LAND_MASK_PATH):
        raise FileNotFoundError("Land mask not found. Ensure path is correct.")

    print("Loading Land Mask...")
    mask_da = rioxarray.open_rasterio(LAND_MASK_PATH, masked=True).squeeze()

    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.tif')]
    print(f"Found {len(files)} files to process.")

    valid_dates = []
    ndmi_arrays = []

    # Band mapping based on extraction script order
    # ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2', 'QA_PIXEL']
    IDX_NIR = 3
    IDX_SWIR1 = 4
    IDX_QA = 6

    count = 0
    for fname in sorted(files):
        date_str, sensor = extract_metadata(fname)
        if not date_str: continue

        filepath = os.path.join(INPUT_DIR, fname)
        count += 1
        
        try:
            with rioxarray.open_rasterio(filepath) as src:
                # Upsample 30m Landsat to 10m grid to match Sentinel-2 alignment
                src_matched = src.rio.reproject_match(mask_da, resampling=Resampling.nearest)
                
                # Read Bands
                nir_raw = src_matched.isel(band=IDX_NIR).values.astype('float32')
                swir1_raw = src_matched.isel(band=IDX_SWIR1).values.astype('float32')
                qa = src_matched.isel(band=IDX_QA).values.astype('uint16')
                
                # 1. Cloud Masking (Collection 2 QA_PIXEL)
                # Bit 1: Dilated Cloud, Bit 3: Cloud, Bit 4: Cloud Shadow
                bad_pixels = (qa & (1 << 1)) | (qa & (1 << 3)) | (qa & (1 << 4))
                
                # 2. Apply Scale Factors
                nir = (nir_raw * SCALE_FACTOR) + OFFSET
                swir1 = (swir1_raw * SCALE_FACTOR) + OFFSET
                
                # 3. Harmonization (L5/7 -> L8/9)
                if sensor in [5, 7]:
                    nir = (nir * COEFFS['NIR']['slope']) + COEFFS['NIR']['intercept']
                    swir1 = (swir1 * COEFFS['SWIR1']['slope']) + COEFFS['SWIR1']['intercept']
                
                # 4. Calculate NDMI (Normalized Difference Moisture Index)
                # NDMI = (NIR - SWIR1) / (NIR + SWIR1)
                denom = nir + swir1
                with np.errstate(divide='ignore', invalid='ignore'):
                    ndmi = (nir - swir1) / denom
                    
                # Filter theoretical limits
                ndmi[(ndmi > 1) | (ndmi < -1)] = np.nan
                
                # Apply Spatial and QA Masks
                final_mask = (mask_da.values == 1) & (bad_pixels == 0) & (nir_raw != 0)
                ndmi_masked = np.where(final_mask, ndmi, np.nan)
                
                # Check for sufficient data (handles Landsat 7 SLC-off gaps cleanly)
                if np.count_nonzero(~np.isnan(ndmi_masked)) < 100:
                    continue
                    
                ndmi_arrays.append(ndmi_masked)
                valid_dates.append(date_str)
                
                if count % 100 == 0:
                    print(f"Processed {count}/{len(files)}: {date_str} (Sensor L{sensor})")
                    
        except Exception as e:
            print(f"Error reading {fname}: {e}")

    # Stack and Save Wide-Format Parquet
    print("Stacking NDMI array and creating wide format...")
    stack = np.stack(ndmi_arrays)
    n_times, n_y, n_x = stack.shape
    flattened = stack.reshape(n_times, -1)
    
    df_wide = pd.DataFrame(flattened.T, columns=valid_dates)
    
    # Recover Spatial Index
    with rasterio.open(LAND_MASK_PATH) as src:
        transform = src.transform
        width = src.width
        height = src.height
        
    rows, cols = np.indices((height, width))
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset='center')
    xs_flat = np.array(xs).flatten()
    ys_flat = np.array(ys).flatten()
    
    print("Filtering sea/empty pixels...")
    df_wide.dropna(how='all', axis=0, inplace=True)
    
    has_data = ~np.isnan(flattened).all(axis=0)
    valid_xs = xs_flat[has_data]
    valid_ys = ys_flat[has_data]
    
    pixel_ids = [f"{x:.1f}_{y:.1f}" for x, y in zip(valid_xs, valid_ys)]
    df_wide.index = pixel_ids
    
    # Consolidate overlapping scenes from the same day
    df_wide = df_wide.groupby(df_wide.columns, axis=1).mean()
    
    print(f"Saving NDMI dataset to {OUTPUT_PARQUET}...")
    df_wide.to_parquet(OUTPUT_PARQUET, compression='zstd')
    print("Landsat NDMI processing complete.")

if __name__ == "__main__":
    process_landsat_ndmi_stack()
