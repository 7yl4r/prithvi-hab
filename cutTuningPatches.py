#!/usr/bin/env python3
"""
Extract 224x224 pixel patches from Sentinel-3 images around observation points.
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

# =====================================================================
# === Configuration
# =====================================================================
PATCH_SIZE = 224  # Size of patch in pixels (224x224)
INPUT_DIR = "sentinel3_images"  # Directory with downloaded Sentinel-3 images
OUTPUT_DIR = "patches"  # Directory to save extracted patches
METADATA_FILE = "downloaded_images_metadata.csv"  # CSV with observation points
BAND_PATTERN = "Oa*_reflectance.nc"  # Pattern for Sentinel-3 OLCI bands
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

def process_sentinel3_zip(
    zip_path: str,
    lat: float,
    lon: float,
    output_path: str,
    patch_size: int = PATCH_SIZE
) -> bool:
    """
    Extract a patch from a Sentinel-3 zip file.
    
    Parameters:
    -----------
    zip_path : str
        Path to the Sentinel-3 zip file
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
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(temp_dir)
            
            # Find the .SEN3 directory
            sen3_dirs = [d for d in os.listdir(temp_dir) if d.endswith('.SEN3')]
            if not sen3_dirs:
                print(f"    Error: No .SEN3 directory found")
                return False
            
            sen3_path = os.path.join(temp_dir, sen3_dirs[0])
            
            # Find reflectance NetCDF files
            nc_files = [f for f in os.listdir(sen3_path) 
                       if f.endswith('_reflectance.nc') and f.startswith('Oa')]
            
            if not nc_files:
                print(f"    Error: No reflectance files found")
                return False
            
            # Sort bands numerically
            nc_files.sort()
            
            # Read geo_coordinates.nc for lat/lon grids
            geo_file = os.path.join(sen3_path, 'geo_coordinates.nc')
            if not os.path.exists(geo_file):
                print(f"    Error: geo_coordinates.nc not found")
                return False
            
            # Open geo_coordinates to get latitude/longitude arrays
            with rasterio.open(f"netcdf:{geo_file}:latitude") as lat_src:
                lat_data = lat_src.read(1)
                
            with rasterio.open(f"netcdf:{geo_file}:longitude") as lon_src:
                lon_data = lon_src.read(1)
            
            # Check if coordinates are in microdegrees (scaled by 1e6)
            # Sentinel-3 OLCI often stores coordinates this way
            if lat_data.max() > 360 or lat_data.min() < -360:
                print(f"    Detected microdegree coordinates, converting to degrees...")
                lat_data = lat_data / 1e6
                lon_data = lon_data / 1e6
            
            print(f"    Image dimensions: {lat_data.shape[0]} rows x {lat_data.shape[1]} cols")
            print(f"    Image lat range: {lat_data.min():.4f} to {lat_data.max():.4f}")
            print(f"    Image lon range: {lon_data.min():.4f} to {lon_data.max():.4f}")
            print(f"    Target location: lat={lat:.4f}, lon={lon:.4f}")
            
            # Find the closest pixel to our target lat/lon
            # Calculate distance from each pixel to target point
            dist = np.sqrt((lat_data - lat)**2 + (lon_data - lon)**2)
            min_idx = np.unravel_index(np.argmin(dist), dist.shape)
            center_row, center_col = min_idx
            min_distance = dist[center_row, center_col]
            
            print(f"    Found center at pixel ({center_row}, {center_col})")
            print(f"    Distance from target: {min_distance:.4f} degrees (~{min_distance * 111:.1f} km)")
            print(f"    Actual center location: lat={lat_data[center_row, center_col]:.4f}, lon={lon_data[center_row, center_col]:.4f}")
            
            # Warn if the distance is too large
            if min_distance > 0.1:  # More than ~11 km away
                print(f"    WARNING: Center point is {min_distance * 111:.1f} km from target - may not contain observation!")
            
            # Calculate patch boundaries
            half_size = patch_size // 2
            row_start = max(0, center_row - half_size)
            col_start = max(0, center_col - half_size)
            
            # Ensure we get exactly patch_size x patch_size if possible
            row_end = row_start + patch_size
            col_end = col_start + patch_size
            
            # Adjust if patch extends beyond bounds
            if row_end > lat_data.shape[0]:
                row_end = lat_data.shape[0]
                row_start = max(0, row_end - patch_size)
            
            if col_end > lat_data.shape[1]:
                col_end = lat_data.shape[1]
                col_start = max(0, col_end - patch_size)
            
            actual_height = row_end - row_start
            actual_width = col_end - col_start
            
            print(f"    Extracting patch: rows {row_start}-{row_end}, cols {col_start}-{col_end}")
            print(f"    Patch size: {actual_height} x {actual_width}")
            
            # Get lat/lon bounds of the actual patch
            patch_lat = lat_data[row_start:row_end, col_start:col_end]
            patch_lon = lon_data[row_start:row_end, col_start:col_end]
            print(f"    Patch lat range: {patch_lat.min():.4f} to {patch_lat.max():.4f}")
            print(f"    Patch lon range: {patch_lon.min():.4f} to {patch_lon.max():.4f}")
            print(f"    Patch center: lat={patch_lat[actual_height//2, actual_width//2]:.4f}, lon={patch_lon[actual_height//2, actual_width//2]:.4f}")
            
            if actual_height < patch_size or actual_width < patch_size:
                print(f"    Warning: Image too small, patch will be {actual_height}x{actual_width} instead of {patch_size}x{patch_size}")
            
            # Read all bands for this patch
            print(f"    Reading {len(nc_files)} bands...")
            band_data = []
            
            for nc_file in nc_files:
                nc_path = os.path.join(sen3_path, nc_file)
                # Extract band name from filename (e.g., 'Oa01' from 'Oa01_reflectance.nc')
                band_name = nc_file.split('_')[0]
                
                try:
                    with rasterio.open(f"netcdf:{nc_path}:{band_name}_reflectance") as src:
                        # Read the patch window
                        window = Window(col_start, row_start, actual_width, actual_height)
                        band = src.read(1, window=window)
                        band_data.append(band)
                except Exception as e:
                    print(f"    Warning: Could not read {nc_file}: {e}")
            
            if not band_data:
                print(f"    Error: No bands could be read")
                return False
            
            # Stack bands into a single array
            patch_array = np.stack(band_data, axis=0)
            
            # Check if we need to flip the array vertically
            # If latitude decreases with increasing row index, we need to flip
            if patch_lat[0, 0] < patch_lat[-1, 0]:
                print(f"    Flipping patch vertically (lat increases with row)")
                patch_array = np.flip(patch_array, axis=1)
                patch_lat = np.flip(patch_lat, axis=0)
                patch_lon = np.flip(patch_lon, axis=0)
            
            # Print statistics about the data
            print(f"    Patch data shape: {patch_array.shape}")
            print(f"    Patch data range: {patch_array.min():.4f} to {patch_array.max():.4f}")
            print(f"    Patch mean reflectance: {patch_array.mean():.4f}")
            
            # Count valid (non-fill) pixels in first band
            valid_pixels = np.sum(~np.isnan(patch_array[0]) & (patch_array[0] >= 0) & (patch_array[0] < 1.5))
            total_pixels = patch_array[0].size
            print(f"    Valid pixels: {valid_pixels}/{total_pixels} ({100*valid_pixels/total_pixels:.1f}%)")
            
            # Create proper geotransform using the actual lat/lon coordinates
            # Calculate approximate pixel size (not perfectly regular for OLCI)
            # Use corners to estimate resolution
            lon_min = patch_lon.min()
            lon_max = patch_lon.max()
            lat_min = patch_lat.min()
            lat_max = patch_lat.max()
            
            # Pixel size (note: lat increases upward, so pixel height is negative)
            pixel_width = (lon_max - lon_min) / actual_width
            pixel_height = -(lat_max - lat_min) / actual_height  # Negative because lat decreases downward in image
            
            # Transform: top-left corner coordinates
            from rasterio.transform import from_bounds
            transform = from_bounds(lon_min, lat_min, lon_max, lat_max, actual_width, actual_height)
            
            # Use WGS84 CRS (EPSG:4326)
            from rasterio.crs import CRS
            crs = CRS.from_epsg(4326)
            
            print(f"    Geotransform: origin=({lon_min:.4f}, {lat_max:.4f}), pixel_size=({pixel_width:.6f}, {pixel_height:.6f})")
            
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
                transform=transform,
                compress='lzw'
            ) as dst:
                dst.write(patch_array)
                # Add band descriptions
                for i, nc_file in enumerate(nc_files[:len(band_data)], 1):
                    band_name = nc_file.split('_')[0]
                    dst.set_band_description(i, band_name)
            
            # Save lat/lon coordinates as separate files for verification
            coord_base = output_path.replace('.tif', '')
            np.save(f"{coord_base}_lat.npy", patch_lat)
            np.save(f"{coord_base}_lon.npy", patch_lon)
            print(f"    Saved coordinate files: {coord_base}_lat.npy and {coord_base}_lon.npy")
            
            return True
            
        except Exception as e:
            print(f"    Error processing Sentinel-3 zip: {e}")
            import traceback
            traceback.print_exc()
            return False

# === Main Processing ===
print("=" * 60)
print("Sentinel-3 Patch Extraction")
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
    success = process_sentinel3_zip(
        image_path, obs_lat, obs_lon, output_path, PATCH_SIZE
    )
    
    if success:
        print(f"  ✓ Patch saved: {output_filename}")
        successful += 1
    else:
        print(f"  ✗ Failed to extract patch")
        failed += 1
    
    print()

# Summary
print("=" * 60)
print("=== Summary ===")
print(f"Total records: {len(df)}")
print(f"Successful extractions: {successful}")
print(f"Failed extractions: {failed}")
print(f"\nPatches saved to: {os.path.abspath(OUTPUT_DIR)}/")
print("=" * 60)
