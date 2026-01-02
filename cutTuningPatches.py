#!/usr/bin/env python3
"""
Extract 224x224 pixel patches from Sentinel-2 images around observation points.
Uses rasterio for geospatial operations.
"""

import pandas as pd
import rasterio
from rasterio.windows import Window
from rasterio.transform import rowcol
import numpy as np
from pathlib import Path
import os
import zipfile
import tempfile
import shutil
import glob

# =====================================================================
# === Configuration
# =====================================================================
PATCH_SIZE = 224  # Size of patch in pixels (224x224)
INPUT_DIR = "sentinel2_images"  # Directory with downloaded Sentinel-2 images
OUTPUT_DIR = "patches"  # Directory to save extracted patches
METADATA_FILE = "downloaded_images_metadata.csv"  # CSV with observation points
# Sentinel-2 bands to extract (10m and 20m resolution)
BANDS_10M = ['B02', 'B03', 'B04', 'B08']  # Blue, Green, Red, NIR
BANDS_20M = ['B05', 'B06', 'B07', 'B8A', 'B11', 'B12']  # Red Edge, SWIR
# =====================================================================

def extract_patch_from_image(
    image_path: str,
    lat: float,
    lon: float,
    patch_size: int = PATCH_SIZE
) -> tuple:
    """
    Extract a square patch around a given lat/lon coordinate.
    
    Parameters:
    -----------
    image_path : str
        Path to the georeferenced image file
    lat : float
        Latitude of center point
    lon : float
        Longitude of center point
    patch_size : int
        Size of patch in pixels (default: 224)
        
    Returns:
    --------
    tuple : (patch_array, transform, crs) or (None, None, None) if failed
    """
    try:
        with rasterio.open(image_path) as src:
            # Convert lat/lon to pixel coordinates
            row, col = rowcol(src.transform, lon, lat)
            
            # Calculate window boundaries (centered on point)
            half_size = patch_size // 2
            col_off = col - half_size
            row_off = row - half_size
            
            # Check if window is within image bounds
            if (col_off < 0 or row_off < 0 or 
                col_off + patch_size > src.width or 
                row_off + patch_size > src.height):
                print(f"    Warning: Patch extends beyond image bounds")
                # Adjust window to fit within bounds
                col_off = max(0, min(col_off, src.width - patch_size))
                row_off = max(0, min(row_off, src.height - patch_size))
                
                if col_off < 0 or row_off < 0:
                    print(f"    Error: Image too small for patch")
                    return None, None, None
            
            # Define window
            window = Window(col_off, row_off, patch_size, patch_size)
            
            # Read data from window
            patch_data = src.read(window=window)
            
            # Get transform for the patch
            patch_transform = src.window_transform(window)
            
            return patch_data, patch_transform, src.crs
            
    except Exception as e:
        print(f"    Error extracting patch: {e}")
        return None, None, None

def find_geotiff_in_zip(zip_path: str) -> list:
    """
    Find GeoTIFF files within a Sentinel-3 zip file.
    
    Parameters:
    -----------
    zip_path : str
        Path to the Sentinel-3 zip file
        
    Returns:
    --------
    list : List of GeoTIFF file paths within the zip
    """
    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            # Look for .nc files (NetCDF) which Sentinel-3 uses
            nc_files = [f for f in z.namelist() if f.endswith('.nc') and 'radiance' in f.lower()]
            return nc_files
    except Exception as e:
        print(f"    Error reading zip: {e}")
        return []

def process_sentinel2_zip(
    zip_path: str,
    lat: float,
    lon: float,
    output_path: str,
    patch_size: int = PATCH_SIZE
) -> bool:
    """
    Extract a patch from a Sentinel-2 zip file.
    
    Parameters:
    -----------
    zip_path : str
        Path to the Sentinel-2 zip file
    lat : float
        Latitude of center point
    lon : float
        Longitude of center point
    output_path : str
        Path to save the extracted patch
    patch_size : int
        Size of patch in pixels
        
    Returns:
    --------
    bool : True if successful, False otherwise
    """
    # Create temporary directory for extraction
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            # Extract zip file
            print(f"    Extracting zip file...")
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(temp_dir)
            
            # Find the .SAFE directory
            safe_dirs = [d for d in os.listdir(temp_dir) if d.endswith('.SAFE')]
            if not safe_dirs:
                print(f"    Error: No .SAFE directory found")
                return False
            
            safe_path = os.path.join(temp_dir, safe_dirs[0])
            granule_path = os.path.join(safe_path, 'GRANULE')
            
            if not os.path.exists(granule_path):
                print(f"    Error: GRANULE directory not found")
                return False
            
            # Find granule subdirectory
            granules = [d for d in os.listdir(granule_path) if os.path.isdir(os.path.join(granule_path, d))]
            if not granules:
                print(f"    Error: No granule subdirectory found")
                return False
            
            img_data_path = os.path.join(granule_path, granules[0], 'IMG_DATA')
            
            # For L2A, bands are in R10m, R20m, R60m subdirectories
            r10m_path = os.path.join(img_data_path, 'R10m')
            r20m_path = os.path.join(img_data_path, 'R20m')
            
            # Find a reference band (use B04 - Red at 10m) to get coordinates
            ref_band_files = glob.glob(os.path.join(r10m_path, '*_B04_10m.jp2'))
            if not ref_band_files:
                # Try without R10m subdirectory (older format)
                ref_band_files = glob.glob(os.path.join(img_data_path, '*_B04.jp2'))
            
            if not ref_band_files:
                print(f"    Error: Reference band B04 not found")
                return False
            
            ref_band_path = ref_band_files[0]
            print(f"    Using reference band: {os.path.basename(ref_band_path)}")
            
            # Open reference band to get geolocation
            with rasterio.open(ref_band_path) as src:
                # Convert lat/lon to pixel coordinates
                row, col = rowcol(src.transform, lon, lat)
                
                print(f"    Image dimensions: {src.height} rows x {src.width} cols")
                print(f"    Image bounds: {src.bounds}")
                print(f"    Target location: lat={lat:.4f}, lon={lon:.4f}")
                print(f"    Found center at pixel ({row}, {col})")
                
                # Calculate window boundaries (centered on point)
                half_size = patch_size // 2
                col_off = int(col) - half_size
                row_off = int(row) - half_size
                
                # Check if window is within image bounds
                if (col_off < 0 or row_off < 0 or 
                    col_off + patch_size > src.width or 
                    row_off + patch_size > src.height):
                    print(f"    Adjusting patch to fit within bounds...")
                    col_off = max(0, min(col_off, src.width - patch_size))
                    row_off = max(0, min(row_off, src.height - patch_size))
                    
                    if col_off < 0 or row_off < 0:
                        print(f"    Error: Image too small for {patch_size}x{patch_size} patch")
                        return False
                
                # Define window
                window = Window(col_off, row_off, patch_size, patch_size)
                
                # Get bounds of the patch
                patch_transform = src.window_transform(window)
                patch_bounds = rasterio.windows.bounds(window, src.transform)
                
                print(f"    Extracting patch: rows {row_off}-{row_off+patch_size}, cols {col_off}-{col_off+patch_size}")
                print(f"    Patch bounds: {patch_bounds}")
                
                crs = src.crs
            
            # Read all 10m bands
            print(f"    Reading 10m resolution bands...")
            band_data_10m = []
            band_names = []
            
            for band in BANDS_10M:
                band_files = glob.glob(os.path.join(r10m_path, f'*_{band}_10m.jp2'))
                if not band_files:
                    band_files = glob.glob(os.path.join(img_data_path, f'*_{band}.jp2'))
                
                if band_files:
                    try:
                        with rasterio.open(band_files[0]) as band_src:
                            band_array = band_src.read(1, window=window)
                            band_data_10m.append(band_array)
                            band_names.append(band)
                            print(f"      Read band {band}")
                    except Exception as e:
                        print(f"      Warning: Could not read {band}: {e}")
            
            # Read all 20m bands (need to resample to 10m resolution)
            print(f"    Reading 20m resolution bands...")
            for band in BANDS_20M:
                band_files = glob.glob(os.path.join(r20m_path, f'*_{band}_20m.jp2'))
                if not band_files:
                    band_files = glob.glob(os.path.join(img_data_path, f'*_{band}.jp2'))
                
                if band_files:
                    try:
                        with rasterio.open(band_files[0]) as band_src:
                            # Calculate corresponding window at 20m resolution
                            # 20m bands are half the resolution, so adjust window
                            window_20m = Window(col_off // 2, row_off // 2, patch_size // 2, patch_size // 2)
                            band_array = band_src.read(
                                1,
                                window=window_20m,
                                out_shape=(patch_size, patch_size),
                                resampling=rasterio.enums.Resampling.bilinear
                            )
                            band_data_10m.append(band_array)
                            band_names.append(band)
                            print(f"      Read and resampled band {band}")
                    except Exception as e:
                        print(f"      Warning: Could not read {band}: {e}")
            
            if not band_data_10m:
                print(f"    Error: No bands could be read")
                return False
            
            # Stack bands into a single array
            patch_array = np.stack(band_data_10m, axis=0)
            
            # Check data type and statistics
            print(f"    Patch data type: {patch_array.dtype}")
            print(f"    Patch data shape: {patch_array.shape} ({len(band_names)} bands)")
            print(f"    Patch data range: {patch_array.min()} to {patch_array.max()}")
            
            # Check for nodata values
            # Sentinel-2 typically uses 0 as nodata for L2A products
            # Also check for extremely low values or all zeros
            nodata_mask = (patch_array == 0)
            nodata_percentage = np.sum(nodata_mask) / patch_array.size * 100
            
            # Check if patch contains all nodata values
            if np.all(nodata_mask):
                print(f"    Warning: Patch contains all nodata values (zeros), skipping...")
                return "nan"
            
            # Check if patch contains mostly nodata values (e.g., > 50%)
            if nodata_percentage > 50:
                print(f"    Warning: Patch contains {nodata_percentage:.1f}% nodata values, skipping...")
                return "nan"
            
            # Additional check: if all bands have very low values (all < 100), likely bad data
            if np.all(patch_array < 100):
                print(f"    Warning: Patch has suspiciously low values (all < 100), likely bad data, skipping...")
                return "nan"
            
            # Print statistics
            print(f"    Nodata percentage: {nodata_percentage:.2f}%")
            print(f"    Valid pixels: {np.sum(~nodata_mask)} / {patch_array.size}")
            print(f"    Bands included: {', '.join(band_names)}")
            
            # Save patch as GeoTIFF
            with rasterio.open(
                output_path,
                'w',
                driver='GTiff',
                height=patch_array.shape[1],
                width=patch_array.shape[2],
                count=patch_array.shape[0],
                dtype=patch_array.dtype,
                crs=crs,
                transform=patch_transform,
                compress='lzw'
            ) as dst:
                dst.write(patch_array)
                # Add band descriptions
                for i, band_name in enumerate(band_names, 1):
                    dst.set_band_description(i, band_name)
            
            print(f"    ✓ Patch saved successfully")
            return True
            
        except Exception as e:
            print(f"    Error processing Sentinel-2 zip: {e}")
            import traceback
            traceback.print_exc()
            return False

# === Main Processing ===
print("=" * 60)
print("Sentinel-2 Patch Extraction")
print("=" * 60)

# Create output directory
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# Load metadata
print(f"\nLoading metadata from {METADATA_FILE}...")
df = pd.read_csv(METADATA_FILE)
print(f"Found {len(df)} records\n")

# Process each record
successful = 0
failed = 0
skipped_nan = 0

for idx, row in df.iterrows():
    obs_date = row['observation_date']
    obs_lat = row['observation_lat']
    obs_lon = row['observation_lon']
    image_filename = row['image_filename']
    
    image_path = os.path.join(INPUT_DIR, image_filename)
    
    # Create output filename
    output_filename = f"patch_{idx:04d}_{obs_date}_{obs_lat:.4f}_{obs_lon:.4f}.tif"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    print(f"[{idx+1}/{len(df)}] Processing: {image_filename}")
    print(f"  Location: ({obs_lat:.4f}, {obs_lon:.4f})")
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"  ✗ Image not found: {image_path}")
        failed += 1
        continue
    
    # Check if patch already exists
    if os.path.exists(output_path):
        print(f"  ✓ Patch already exists, skipping...")
        successful += 1
        continue
    
    # Extract patch
    success = process_sentinel2_zip(
        image_path, obs_lat, obs_lon, output_path, PATCH_SIZE
    )
    
    if success == True:
        print(f"  ✓ Patch saved: {output_filename}")
        successful += 1
    elif success == "nan":
        print(f"  ⊘ Skipped due to NaN values")
        skipped_nan += 1
    else:
        print(f"  ✗ Failed to extract patch")
        failed += 1
    
    print()

# Summary
print("=" * 60)
print("=== Summary ===")
print(f"Total records: {len(df)}")
print(f"Successful extractions: {successful}")
print(f"Skipped (NaN values): {skipped_nan}")
print(f"Failed extractions: {failed}")
print(f"\nPatches saved to: {os.path.abspath(OUTPUT_DIR)}/")
print("=" * 60)
