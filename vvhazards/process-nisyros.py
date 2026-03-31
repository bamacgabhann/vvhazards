import pandas as pd
import re
import geopandas as gpd
import xarray as xr
import rioxarray
import numpy as np
from shapely.geometry import Point, box
import os

# --- CONFIGURATION ---
ROI_CENTER = [27.16, 36.58]
OUTPUT_DIR = "./nisyros_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Define Nisyros Geometry
#nisyros_roi = point.buffer(5000).bounds()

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

    print(f"Found {len(files)} TIFF files to process into Vector format...")

    # Explicit Mapping for renaming integer bands to strings
    # GEE export usually preserves this order
    expected_bands_order = [
        'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12', 
        'cloud_prob', 'SCL', 'QA60'
    ]

    # Only these bands should be multiplied by 0.0001
    reflectance_bands = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12']

    parquet_chunks = []

    for i, f in enumerate(files):
        filepath = os.path.join(directory, f)
        parquet_filename = f.replace('.tif', '.parquet')
        parquet_path = os.path.join(directory, parquet_filename)

            # --- CHECKPOINT: Skip if already exists ---
        if os.path.exists(parquet_path):
                # print(f"Skipping {f} (Parquet exists)")
            parquet_chunks.append(parquet_path)
            continue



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


                    # --- CRITICAL FIX: RENAME COLUMNS ---
                    # rioxarray often outputs integer columns [1, 2, 3...]
                    # We map them to expected_bands_order

                    # Create a mapping dictionary {1: 'B1', 2: 'B2', ...}
                rename_map = {}
                for idx, name in enumerate(expected_bands_order, start=1):
                    rename_map[idx] = name

                    # Rename only if columns are integers
                df.rename(columns=rename_map, inplace=True)

                    # Safety: Ensure all columns are strings (Parquet Requirement)
                df.columns = df.columns.astype(str)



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

                    # --- CALCULATE INDICES & DROP RAW BANDS ---
                    # This saves massive amounts of space (15 cols -> 6 cols)
                if 'B8' in df.columns and 'B4' in df.columns:
                    df['NDVI'] = (df['B8'] - df['B4']) / (df['B8'] + df['B4'])

                if 'B8' in df.columns and 'B11' in df.columns:
                        # NDMI (Moisture)
                    df['NDMI'] = (df['B8'] - df['B11']) / (df['B8'] + df['B11'])

                    # Drop raw bands to save space?
                    # Keep only essential columns + indices
                cols_to_keep = ['x', 'y', 'NDVI', 'NDMI', 'SCL', 'cloud_prob', 'date']
                    # Add any bands you MIGHT use for clustering context (e.g. B11, B12, B5)
                    # For now, let's keep it lightweight as requested.
                    # If we need context later, we can extract a single 'median' image separately.

                existing_cols = [c for c in cols_to_keep if c in df.columns]
                df = df[existing_cols]


                    # --- GEOMETRY ---
                    # Only proceed if we have valid data rows
                if not df.empty and 'x' in df.columns:
                    res_x, res_y = 10.0, 10.0
                    dx, dy = res_x / 2, res_y / 2

                    df['lat_lon_id'] = [f"{x:.1f}_{y:.1f}" for x, y in zip(df.x, df.y)]

#                    df['geometry_point'] = [Point(x, y) for x, y in zip(df.x, df.y)]
                    df['geometry_poly'] = [
                        box(x - dx, y - dy, x + dx, y + dy)
                        for x, y in zip(df.x, df.y)
                    ]

                    df['date'] = file_date

                # --- SAVE CHECKPOINT IMMEDIATELY ---
                        # Convert to GDF and save
                    gdf_chunk = gpd.GeoDataFrame(df, geometry='geometry_poly')
                    gdf_chunk.to_parquet(parquet_path)
                    parquet_chunks.append(parquet_path)

                        # Explicit cleanup
                    del df, gdf_chunk


        except Exception as e:
            print(f"Error processing {f}: {e}")



        # --- FINAL CONCATENATION ---
    if not parquet_chunks:
        return gpd.GeoDataFrame()

    print(f"Combining {len(parquet_chunks)} parquet chunks into full archive...")

        # Load chunks in a list comprehension (efficient)
        # Note: If this step crashes RAM, we can use dask-geopandas later, 
        # but 192GB should easily handle the concatenation of 197 files.
    dfs = [gpd.read_parquet(p) for p in parquet_chunks]

    final_df = pd.concat(dfs, ignore_index=True)
    return final_df




if __name__ == "__main__":
    gdf = process_to_dataframe(OUTPUT_DIR)

    if not gdf.empty:
        out_file = os.path.join(OUTPUT_DIR, "nisyros_part_archive.parquet")
        print(f"Saving to {out_file}...")
        gdf.to_parquet(out_file)
        print("Done.")
    else:
        print("No data processed.")
