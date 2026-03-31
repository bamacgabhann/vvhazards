import os
import re
import numpy as np
import pandas as pd
import rasterio
import rioxarray
import xarray as xr
from rasterio.enums import Resampling
import warnings

# Suppress warnings for nanmean on empty slices (common in remote sensing masking)
warnings.filterwarnings("ignore", category=RuntimeWarning) 

# --- CONFIGURATION ---
INPUT_DIR = "./nisyros_data"
LAND_MASK_PATH = os.path.join(INPUT_DIR, "nisyros-landmask.tif")
OUTPUT_TIFF = os.path.join(INPUT_DIR, "nisyros_ndmi_stack.tif")
OUTPUT_PARQUET = os.path.join(INPUT_DIR, "nisyros_ndmi_wide.parquet")

# Sentinel-2 SCL (Scene Classification) Values
VALID_SCL_CLASSES = [4, 5, 7] # Veg, Soil, Unclassified

def extract_date_from_filename(filename):
    """Extracts date from standard Sentinel-2 filenames."""
    match = re.search(r'(20\d{2})(\d{2})(\d{2})', filename)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return None

def process_raster_stack():
    print(f"--- Starting Raster Stack Processing (With Smart Coverage Filtering) ---")
    
    # 1. Load the Land Mask
    if not os.path.exists(LAND_MASK_PATH):
        raise FileNotFoundError(f"Land mask not found at {LAND_MASK_PATH}")
    
    print("Loading Land Mask...")
    mask_da = rioxarray.open_rasterio(LAND_MASK_PATH, masked=True).squeeze()
    land_bool = (mask_da == 1)

    # 2. Group Files by Date
    # We scan all files, but dictionary key is the DATE.
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.tif') and "nisyros-landmask" not in f and "stack" not in f]
    
    date_map = {}
    for f in files:
        d = extract_date_from_filename(f)
        if d:
            if d not in date_map:
                date_map[d] = []
            date_map[d].append(f)
            
    sorted_dates = sorted(date_map.keys())
    print(f"Found {len(files)} files spanning {len(sorted_dates)} unique dates.")

    # 3. Processing Loop
    ndmi_arrays = []
    valid_dates = []
    
    count = 0
    total = len(sorted_dates)

    for d in sorted_dates:
        daily_files = date_map[d]
        count += 1
        
        # Temporary list to hold the fragments for this specific day
        daily_fragments = []
        
        for fname in daily_files:
            filepath = os.path.join(INPUT_DIR, fname)
            try:
                with rioxarray.open_rasterio(filepath) as src:
                    # A. Align to Land Mask Grid
                    src_matched = src.rio.reproject_match(
                        mask_da, 
                        resampling=Resampling.nearest
                    )
                    
                    # B. Extract Bands
                    try:
                        b11 = src_matched.sel(name='B11')
                        b8 = src_matched.sel(name='B8')
                        scl = src_matched.sel(name='SCL')
                    except KeyError:
                        # Fallback to known index positions if names missing
                        b11 = src_matched.isel(band=10)
                        b8 = src_matched.isel(band=7)
                        scl = src_matched.isel(band=13)

                    # C. Calculate Masks
                    scl_valid = scl.isin(VALID_SCL_CLASSES)
                    final_mask = land_bool & scl_valid

                    # D. Calculate NDMI
                    nir = b8.astype("float32")
                    swir = b11.astype("float32")
                    denom = nir + swir
                    denom = denom.where(denom != 0, np.nan)
                    ndmi = (nir - swir) / denom
                    
                    # E. Apply Mask
                    ndmi_masked = ndmi.where(final_mask)
                    daily_fragments.append(ndmi_masked.values)
                    
            except Exception as e:
                print(f"Error processing {fname}: {e}")

        # --- SMART MOSAIC & FILTERING LOGIC ---
        if not daily_fragments:
            continue
            
        # 1. Selection Strategy: Prioritize Coverage
        # Count valid (non-NaN) pixels in each fragment.
        fragment_scores = [np.count_nonzero(~np.isnan(arr)) for arr in daily_fragments]
        
        if len(daily_fragments) > 1:
            max_score = max(fragment_scores)
            
            # Filter Logic:
            # - Case A (Full vs Partial): If max_score is 10000 and current is 4000, 4000 < 9500 -> Drop.
            # - Case B (Identical Partial): If max_score is 4000 and current is 3990, 3990 > 3800 -> Keep both.
            if max_score > 0:
                indices_to_keep = [i for i, s in enumerate(fragment_scores) if s >= (max_score * 0.95)]
                
                # If we are dropping files, log it for clarity
                # if len(indices_to_keep) < len(daily_fragments):
                #     print(f"  Date {d}: Keeping {len(indices_to_keep)}/{len(daily_fragments)} images based on coverage.")
                    
                daily_fragments = [daily_fragments[i] for i in indices_to_keep]

        # 2. Mosaic remaining fragments
        if len(daily_fragments) == 1:
            final_daily_ndmi = daily_fragments[0]
        else:
            # Multi-tile day: Stack and Merge (Average)
            # This handles Case B (Identical Partials) by averaging them to reduce noise.
            stack = np.stack(daily_fragments)
            final_daily_ndmi = np.nanmean(stack, axis=0)

        ndmi_arrays.append(final_daily_ndmi)
        valid_dates.append(d)
        
        if count % 50 == 0:
            print(f"Processed {count}/{total}: {d}")

    # 4. Stack and Save to GeoTIFF
    print("Stacking arrays...")
    if not ndmi_arrays:
        print("No valid data processed.")
        return

    stack_np = np.stack(ndmi_arrays)
    
    print(f"Writing multi-band TIFF to {OUTPUT_TIFF}...")
    
    with rasterio.open(LAND_MASK_PATH) as src:
        profile = src.profile.copy()
    
    profile.update(
        count=len(ndmi_arrays),
        dtype='float32',
        compress='lzw',
        nodata=np.nan,
        bigtiff='YES'
    )
    
    with rasterio.open(OUTPUT_TIFF, 'w', **profile) as dst:
        for i, arr in enumerate(ndmi_arrays):
            dst.write(arr.astype('float32'), i + 1)
            dst.update_tags(i + 1, date=valid_dates[i])
            
    print("TIFF saved successfully.")

    # 5. Convert to Wide-Format Parquet
    print("Converting to Wide-Format Parquet...")
    
    n_times, n_y, n_x = stack_np.shape
    flattened = stack_np.reshape(n_times, -1)
    
    # Create DataFrame with Unique Dates
    df_wide = pd.DataFrame(flattened.T, columns=valid_dates)
    
    print("Dropping non-land pixels...")
    df_wide.dropna(how='all', axis=0, inplace=True)
    
    # Recover Geometry
    transform = profile['transform']
    rows, cols = np.indices((n_y, n_x))
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset='center')
    
    xs_flat = np.array(xs).flatten()
    ys_flat = np.array(ys).flatten()
    
    has_data_mask = ~np.isnan(flattened).all(axis=0)
    
    valid_xs = xs_flat[has_data_mask]
    valid_ys = ys_flat[has_data_mask]
    
    print("Indexing pixels...")
    pixel_ids = [f"{x:.1f}_{y:.1f}" for x, y in zip(valid_xs, valid_ys)]
    df_wide.index = pixel_ids
    df_wide.index.name = 'pixel_id'
    
    print(f"Saving Parquet to {OUTPUT_PARQUET}...")
    # Since columns (dates) are now unique, this will succeed
    df_wide.to_parquet(OUTPUT_PARQUET, compression='zstd')
    print("Processing Complete.")

if __name__ == "__main__":
    process_raster_stack()
