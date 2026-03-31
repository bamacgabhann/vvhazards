import os
import re
import numpy as np
import pandas as pd
import rasterio
import rioxarray
from rasterio.enums import Resampling
import fnmatch
import warnings
from time import sleep

warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
INPUT_DIR = "./nisyros_landsat_data"
LAND_MASK_PATH = "./nisyros_data/nisyros-landmask.tif" # Reuse existing mask
OUTPUT_PARQUET = "./nisyros_data/nisyros_landsat_ndvi_wide.parquet"

# Landsat Collection 2 Scale Factors
SCALE_FACTOR = 0.0000275
OFFSET = -0.2

# Harmonization Coefficients (Roy et al. 2016, RSE)
# Transforms L5/7 (ETM+) to match L8 (OLI)
# Target = Slope * Source + Intercept
# We only strictly need Red and NIR for NDVI, but here are the key ones:
COEFFS = {
    'Red': {'slope': 0.9785, 'intercept': 0.0095},
    'NIR': {'slope': 0.9842, 'intercept': 0.0016}
    # Note: Roy et al 2016 Table 2 (OMA regression)
}

def count_tifs(directory):
    return len(fnmatch.filter(os.listdir(directory), "*.tif"))

def extract_metadata(filename):
    """
    Extracts Date and Satellite ID from filename.
    Geemap naming: 'LC08_181034_20130605.tif' or similar (ID_Date)
    Standard ID: LXSS_LLLL_YYYYMMDD_...
    """
    # Regex for standard Landsat ID or typical GEE export names
    # Looking for: L[C/E/T]0[5/7/8/9] and a date YYYYMMDD
    sat_match = re.search(r'L([CET])0([5789])', filename)
    date_match = re.search(r'(19|20)\d{2}(\d{2})(\d{2})', filename)
    
    if sat_match and date_match:
        sensor = int(sat_match.group(2)) # 5, 7, 8, or 9
        date_str = f"{date_match.group(0)[0:4]}-{date_match.group(2)}-{date_match.group(3)}"
        return date_str, sensor
    return None, None

def process_landsat_stack():
    print("--- Processing Landsat Archive ---")
    
    if not os.path.exists(LAND_MASK_PATH):
        raise FileNotFoundError("Land mask not found. Run S2 pipeline first or ensure path is correct.")
        
    print("Loading Land Mask...")
    mask_da = rioxarray.open_rasterio(LAND_MASK_PATH, masked=True).squeeze()
    # Mask uses S2 10m grid. We will reproject Landsat (30m) to this 10m grid 
    # to maintain compatibility with your existing analysis/AOIs.
    # Nearest neighbor upsampling is acceptable here.
    
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.tif')]
    print(f"Found {len(files)} files.")
    
    # Process
    valid_dates = []
    ndvi_arrays = []
    
    # Band mapping based on extraction script order
    # ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2', 'QA_PIXEL']
    # 0-based indices
    IDX_RED = 2
    IDX_NIR = 3
    IDX_QA = 6
    
    count = 0
    for fname in sorted(files):
        date_str, sensor = extract_metadata(fname)
        if not date_str: continue
        
        filepath = os.path.join(INPUT_DIR, fname)
        count += 1
        
        try:
            with rioxarray.open_rasterio(filepath) as src:
                # Align to 10m Land Mask (Upsampling 30m -> 10m)
                src_matched = src.rio.reproject_match(mask_da, resampling=Resampling.nearest)
                
                # Read Bands
                red_raw = src_matched.isel(band=IDX_RED).values.astype('float32')
                nir_raw = src_matched.isel(band=IDX_NIR).values.astype('float32')
                qa = src_matched.isel(band=IDX_QA).values.astype('uint16')
                
                # 1. Cloud Masking (Bitwise)
                # Bit 6 = Clear (if 1). 
                # Actually, simpler: Dilated Cloud(1), Cirrus(2), Cloud(3), Cloud Shadow(4)
                # If any of bits 1, 2, 3, 4 are set, it's bad.
                # Construct mask: (1<<1) | (1<<2) | (1<<3) | (1<<4) = 2+4+8+16 = 30
                # Using a simpler logic: Pixel is CLEAR if Cloud(3) is 0 and Shadow(4) is 0.
                cloud_mask = (qa & (1 << 3)) != 0
                shadow_mask = (qa & (1 << 4)) != 0
                # Also check Fill (Bit 0)
                fill_mask = (qa & (1 << 0)) == 0 # bit 0 is Fill, usually 1=Image, 0=Fill? Check C2 docs.
                # Actually C2: Bit 0 is Fill (1=Fill? No, 0=Image). 
                # Let's rely on Valid QA: Clear(6)
                
                # Standard Approach: Mask if Cloud(3) or Shadow(4) or Dilated(1) is set
                bad_pixels = (qa & (1 << 1)) | (qa & (1 << 3)) | (qa & (1 << 4))
                
                # 2. Scale Factors
                red = (red_raw * SCALE_FACTOR) + OFFSET
                nir = (nir_raw * SCALE_FACTOR) + OFFSET
                
                # 3. Harmonization (L5/7 -> L8/9)
                if sensor in [5, 7]:
                    red = (red * COEFFS['Red']['slope']) + COEFFS['Red']['intercept']
                    nir = (nir * COEFFS['NIR']['slope']) + COEFFS['NIR']['intercept']
                
                # 4. Calculate NDVI
                denom = nir + red
                with np.errstate(divide='ignore', invalid='ignore'):
                    ndvi = (nir - red) / denom
                    
                # Filter limits
                ndvi[(ndvi > 1) | (ndvi < -1)] = np.nan
                
                # Apply Masks
                # Land mask (from file) & Cloud mask (from QA) & NoData mask (zeros/fill)
                final_mask = (mask_da.values == 1) & (bad_pixels == 0) & (red_raw != 0)
                
                ndvi_masked = np.where(final_mask, ndvi, np.nan)
                
                # Check if image has data (handling SLC-off or clouds)
                if np.count_nonzero(~np.isnan(ndvi_masked)) < 100:
                    continue
                    
                ndvi_arrays.append(ndvi_masked)
                valid_dates.append(date_str)
                
                if count % 100 == 0:
                    print(f"Processed {count}/{len(files)}: {date_str} (Sensor L{sensor})")
                    
        except Exception as e:
            print(f"Error {fname}: {e}")

    # Stack and Save Parquet
    print("Stacking and creating wide format...")
    stack = np.stack(ndvi_arrays)
    n_times, n_y, n_x = stack.shape
    flattened = stack.reshape(n_times, -1)
    
    df_wide = pd.DataFrame(flattened.T, columns=valid_dates)
    
    # Index recovery (same as S2 script)
#    profile = mask_da.rio.encoded_node.attrs.copy() if hasattr(mask_da, 'rio') else {} # fallback check
    with rasterio.open(LAND_MASK_PATH) as src:
        transform = src.transform
        width = src.width
        height = src.height
        
    rows, cols = np.indices((height, width))
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset='center')
    xs_flat = np.array(xs).flatten()
    ys_flat = np.array(ys).flatten()
    
    # Filter empty pixels
    print("Dropping empty pixels...")
    df_wide.dropna(how='all', axis=0, inplace=True)
    
    # Match index to valid rows
    has_data = ~np.isnan(flattened).all(axis=0)
    valid_xs = xs_flat[has_data]
    valid_ys = ys_flat[has_data]
    
    pixel_ids = [f"{x:.1f}_{y:.1f}" for x, y in zip(valid_xs, valid_ys)]
    df_wide.index = pixel_ids
    
    # Handle duplicate dates (e.g. L7 and L8 on same day, or path overlap)
    # Group by columns (Date) and take mean
    df_wide = df_wide.groupby(df_wide.columns, axis=1).mean()
    
    print(f"Saving to {OUTPUT_PARQUET}...")
    df_wide.to_parquet(OUTPUT_PARQUET, compression='zstd')
    print("Landsat processing complete.")

if __name__ == "__main__":
    process_landsat_stack()
