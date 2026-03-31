import ee
import geemap
import os
import sys

# --- CONFIGURATION ---
ROI_CENTER = [27.16, 36.58]
# Nisyros is small, so we use a buffer. 5km radius covers the island.
DATE_START = '1990-01-01'
DATE_END = '2026-02-18'
OUTPUT_DIR = "./nisyros_landsat_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize Earth Engine
try:
    ee.Initialize(project="natural-hazards-ie")
except Exception:
    ee.Authenticate()
    ee.Initialize(project="natural-hazards-ie")

# Define Geometry
point = ee.Geometry.Point(ROI_CENTER)
nisyros_roi = point.buffer(6000).bounds()

def get_landsat_collection():
    print("Building merged Landsat 5, 7, 8, 9 collection...")

    # Define standard band names for output
    std_names = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2', 'QA_PIXEL']

    # --- Landsat 8 & 9 (OLI) ---
    # Bands: B2=Blue, B3=Green, B4=Red, B5=NIR, B6=SWIR1, B7=SWIR2
    l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").select(
        ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7', 'QA_PIXEL'], std_names
    )
    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").select(
        ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7', 'QA_PIXEL'], std_names
    )

    # --- Landsat 5 & 7 (TM/ETM+) ---
    # Bands: B1=Blue, B2=Green, B3=Red, B4=NIR, B5=SWIR1, B7=SWIR2
    l7 = ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").select(
        ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7', 'QA_PIXEL'], std_names
    )
    l5 = ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").select(
        ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7', 'QA_PIXEL'], std_names
    )

    # Merge all
    merged_col = l9.merge(l8).merge(l7).merge(l5)

    # Filter bounds and date
    return merged_col.filterBounds(nisyros_roi).filterDate(DATE_START, DATE_END)

def main():
    col = get_landsat_collection()
    count = col.size().getInfo()
    print(f"Found {count} Landsat scenes from 1990 to present.")

    # Check for existing files to skip download
    existing_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.tif')]

    if len(existing_files) > 0:
        print(f"Found {len(existing_files)} existing files in {OUTPUT_DIR}.")
        print("Delete them if you wish to re-download.")
    else:
        print(f"Starting download to {OUTPUT_DIR}...")
        # Use geemap to download
        # We assume geedim is installed (it was required for S2)
        geemap.download_ee_image_collection(
            col,
            out_dir=OUTPUT_DIR,
            region=nisyros_roi,
            scale=30, # Landsat resolution
            crs='EPSG:32635' # UTM Zone 35N
        )
        print("Download complete.")

if __name__ == "__main__":
    main()
