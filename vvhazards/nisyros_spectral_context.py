import os
import re
import numpy as np
import pandas as pd
import rasterio
import rioxarray
import warnings
from rasterio.enums import Resampling

# Suppress warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# --- CONFIGURATION ---
INPUT_DIR = "./nisyros_data"
LAND_MASK_PATH = os.path.join(INPUT_DIR, "nisyros-landmask.tif")
OUTPUT_PARQUET = os.path.join(INPUT_DIR, "nisyros_spectral_context.parquet")

# Sentinel-2 SCL (Scene Classification) Values
VALID_SCL_CLASSES = [4, 5, 7] # Veg, Soil, Unclassified

# BANDS TO USE (Avoiding B4, B8, B11)
CONTEXT_BANDS = ['B2', 'B3', 'B5', 'B6', 'B7', 'B12']

# BAND INDEX MAPPING (Fallback)
# Based on the download order: 
# ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12', 'cloud_prob', 'SCL', 'QA60']
# We use 0-based integer indexing for 'isel'
BAND_INDICES = {
    'B2': 1, 
    'B3': 2, 
    'B5': 4, 
    'B6': 5, 
    'B7': 6, 
    'B12': 11,
    'SCL': 13
}

def extract_date_from_filename(filename):
    match = re.search(r'(20\d{2})(\d{2})(\d{2})', filename)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return None

def generate_spectral_context():
    print("--- Generating Median Spectral Context (Safe Bands) ---")
    
    if not os.path.exists(LAND_MASK_PATH):
        raise FileNotFoundError(f"Land mask not found at {LAND_MASK_PATH}")
    
    print("Loading Land Mask...")
    mask_da = rioxarray.open_rasterio(LAND_MASK_PATH, masked=True).squeeze()
    land_bool = (mask_da == 1)

    # Filter out generated files to get raw TIFFs
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.tif') and "nisyros-landmask" not in f and "stack" not in f and "ndvi" not in f]
    
    # Initialize storage
    band_stacks = {b: [] for b in CONTEXT_BANDS}
    
    count = 0
    total = len(files)
    processed_count = 0
    
    print(f"Scanning {total} files for spectral median...")

    for fname in files:
        filepath = os.path.join(INPUT_DIR, fname)
        count += 1
        
        try:
            with rioxarray.open_rasterio(filepath) as src:
                # Align
                src_matched = src.rio.reproject_match(mask_da, resampling=Resampling.nearest)
                
                # --- EXTRACT SCL (MASK) ---
                try:
                    scl = src_matched.sel(name='SCL')
                except KeyError:
                    # Fallback to index 13
                    scl = src_matched.isel(band=BAND_INDICES['SCL'])
                
                final_mask = land_bool & scl.isin(VALID_SCL_CLASSES)
                
                # Check coverage (skip mostly empty images)
                if np.count_nonzero(final_mask) < 1000:
                    continue

                # --- EXTRACT BANDS ---
                for band_name in CONTEXT_BANDS:
                    try:
                        # Try string lookup first
                        band_data = src_matched.sel(name=band_name)
                    except KeyError:
                        # Fallback to integer index
                        idx = BAND_INDICES[band_name]
                        band_data = src_matched.isel(band=idx)
                        
                    # Apply mask and append
                    masked_data = band_data.where(final_mask).values.astype('float32')
                    band_stacks[band_name].append(masked_data)
                
                processed_count += 1
                    
        except Exception as e:
            # print(f"Skipping {fname}: {e}")
            pass
            
        if count % 100 == 0:
            print(f"Processed {count}/{total} (Files used so far: {processed_count})")

    # 2. Compute Median per Band and Flatten
    print(f"Computing Temporal Medians from {processed_count} valid files...")
    
    if processed_count == 0:
        print("CRITICAL ERROR: No files were processed. Check band names or indices.")
        return

    # Construct indices from mask
    with rasterio.open(LAND_MASK_PATH) as src:
        transform = src.transform
        width = src.width
        height = src.height
        
    rows, cols = np.indices((height, width))
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset='center')
    xs_flat = np.array(xs).flatten()
    ys_flat = np.array(ys).flatten()
    pixel_ids = [f"{x:.1f}_{y:.1f}" for x, y in zip(xs_flat, ys_flat)]
    
    # Prepare DataFrame Data
    context_data = {}
    
    for band_name, arrays in band_stacks.items():
        if not arrays:
            continue
        print(f"  Reducing {band_name}...")
        
        stack = np.stack(arrays)
        median_img = np.nanmedian(stack, axis=0)
        context_data[band_name] = median_img.flatten()
        
        del stack, arrays, median_img
        band_stacks[band_name] = [] 
        
    # 3. Create DataFrame
    print("Creating Context DataFrame...")
    df_context = pd.DataFrame(context_data, index=pixel_ids)
    df_context.index.name = 'pixel_id'
    
    # Drop rows where ALL bands are NaN
    df_context.dropna(how='all', inplace=True)
    
    print(f"Saving {len(df_context)} context pixels to {OUTPUT_PARQUET}...")
    df_context.to_parquet(OUTPUT_PARQUET, compression='zstd')
    print("Context Generation Complete.")

if __name__ == "__main__":
    generate_spectral_context()
