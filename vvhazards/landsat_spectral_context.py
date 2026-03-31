import os
import numpy as np
import pandas as pd
import rasterio
import rioxarray
import warnings
from rasterio.enums import Resampling

warnings.filterwarnings("ignore", category=RuntimeWarning)

# --- CONFIGURATION ---
INPUT_DIR = "./nisyros_landsat_data"
LAND_MASK_PATH = "./nisyros_data/nisyros-landmask.tif"
OUTPUT_PARQUET = "./nisyros_data/nisyros_landsat_spectral_context.parquet"

# 'Safe' Bands for Landsat Context (avoiding Red/NIR used in NDVI)
CONTEXT_BANDS = ['Blue', 'Green', 'SWIR1', 'SWIR2']

# Known order from the extraction script:
# ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2', 'QA_PIXEL']
BAND_INDICES = {
    'Blue': 0, 'Green': 1, 'SWIR1': 4, 'SWIR2': 5, 'QA_PIXEL': 6
}

def generate_spectral_context():
    print("--- Generating Landsat Median Spectral Context ---")
    
    if not os.path.exists(LAND_MASK_PATH):
        raise FileNotFoundError(f"Land mask not found at {LAND_MASK_PATH}")
    
    print("Loading Land Mask (10m grid)...")
    mask_da = rioxarray.open_rasterio(LAND_MASK_PATH, masked=True).squeeze()
    land_bool = (mask_da == 1)

    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.tif')]
    total = len(files)
    
    band_stacks = {b: [] for b in CONTEXT_BANDS}
    count = 0
    processed_count = 0
    
    print(f"Scanning {total} Landsat scenes...")

    for fname in files:
        filepath = os.path.join(INPUT_DIR, fname)
        count += 1
        
        try:
            with rioxarray.open_rasterio(filepath) as src:
                # Upsample 30m Landsat to 10m S2 grid for spatial consistency
                src_matched = src.rio.reproject_match(mask_da, resampling=Resampling.nearest)
                
                # Extract QA Pixel
                try:
                    qa = src_matched.sel(band='QA_PIXEL').values.astype('uint16')
                except KeyError:
                    qa = src_matched.isel(band=BAND_INDICES['QA_PIXEL']).values.astype('uint16')
                
                # Landsat Collection 2 QA Bitmask
                # Bit 1: Dilated Cloud, Bit 3: Cloud, Bit 4: Cloud Shadow
                bad_pixels = (qa & (1 << 1)) | (qa & (1 << 3)) | (qa & (1 << 4))
                final_mask = land_bool & (bad_pixels == 0)
                
                if np.count_nonzero(final_mask) < 1000:
                    continue

                for band_name in CONTEXT_BANDS:
                    try:
                        band_data = src_matched.sel(band=band_name)
                    except KeyError:
                        idx = BAND_INDICES[band_name]
                        band_data = src_matched.isel(band=idx)
                        
                    masked_data = band_data.where(final_mask).values.astype('float32')
                    band_stacks[band_name].append(masked_data)
                
                processed_count += 1
                    
        except Exception as e:
            pass
            
        if count % 100 == 0:
            print(f"Processed {count}/{total} (Valid scenes used: {processed_count})")

    if processed_count == 0:
        print("CRITICAL ERROR: No valid data extracted.")
        return

    print("Computing Temporal Medians...")
    with rasterio.open(LAND_MASK_PATH) as src:
        transform = src.transform
        width = src.width
        height = src.height
        
    rows, cols = np.indices((height, width))
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset='center')
    pixel_ids = [f"{x:.1f}_{y:.1f}" for x, y in zip(np.array(xs).flatten(), np.array(ys).flatten())]
    
    context_data = {}
    for band_name, arrays in band_stacks.items():
        print(f"  Reducing {band_name}...")
        stack = np.stack(arrays)
        context_data[band_name] = np.nanmedian(stack, axis=0).flatten()
        del stack, arrays
        band_stacks[band_name] = [] 
        
    print("Creating Context DataFrame...")
    df_context = pd.DataFrame(context_data, index=pixel_ids)
    df_context.index.name = 'pixel_id'
    
    df_context.dropna(how='all', inplace=True)
    print(f"Saving {len(df_context)} context pixels to {OUTPUT_PARQUET}...")
    df_context.to_parquet(OUTPUT_PARQUET, compression='zstd')
    print("Landsat Context Generation Complete.")

if __name__ == "__main__":
    generate_spectral_context()
