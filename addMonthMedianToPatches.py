#!/usr/bin/env python3
"""
Add monthly median composite bands to existing patch files.

For each patch in ./patches/, this script:
1. Extracts the observation date from the filename
2. Loads the corresponding monthly median composite from ./monthly_medians/
3. Extracts the same spatial region from the monthly median
4. Appends those bands to the existing patch file
5. Saves the enhanced patch with all bands combined

This adds temporal context to each observation patch by including the
monthly climatology/baseline for that location.
"""

import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
import numpy as np
from pathlib import Path
import glob
import re
from datetime import datetime

# =====================================================================
# === Configuration
# =====================================================================
PATCHES_DIR = "patches"  # Directory with existing patches
MONTHLY_MEDIANS_DIR = "monthly_medians"  # Directory with monthly median composites
OUTPUT_DIR = "patches_with_medians"  # Directory to save enhanced patches
# =====================================================================

def extract_date_from_filename(filename: str) -> datetime:
    """
    Extract observation date from patch filename.
    Expected format: patch_XXXX_YYYY-MM-DD_lat_lon.tif
    """
    match = re.search(r'(\d{4}-\d{2}-\d{2})', filename)
    if match:
        return datetime.strptime(match.group(1), '%Y-%m-%d')
    raise ValueError(f"Could not extract date from filename: {filename}")

def get_monthly_median_path(month: int, medians_dir: str = MONTHLY_MEDIANS_DIR) -> str:
    """
    Get the path to the monthly median composite for a given month.
    Expected format: s2_median_month{month}.tif where month is 1-12
    """
    median_path = Path(medians_dir) / f"s2_median_month{month}.tif"
    if not median_path.exists():
        raise FileNotFoundError(f"Monthly median not found: {median_path}")
    return str(median_path)

def extract_median_patch(median_path: str, patch_bounds: tuple, patch_transform, patch_shape: tuple) -> np.ndarray:
    """
    Extract a patch from the monthly median composite that matches the spatial extent
    of the observation patch.
    
    Parameters:
    -----------
    median_path : str
        Path to monthly median composite
    patch_bounds : tuple
        Bounds of the patch (left, bottom, right, top)
    patch_transform : Affine
        Geotransform of the patch
    patch_shape : tuple
        Shape of the patch (height, width)
        
    Returns:
    --------
    np.ndarray : Array with median bands, shape (n_bands, height, width)
    """
    with rasterio.open(median_path) as median_src:
        # Calculate the window in the median composite that corresponds to patch bounds
        window = from_bounds(*patch_bounds, median_src.transform)
        
        # Read all bands from the median composite, resampling to match patch resolution
        median_data = median_src.read(
            out_shape=(median_src.count, patch_shape[0], patch_shape[1]),
            window=window,
            resampling=Resampling.bilinear
        )
        
        return median_data

def process_patch(patch_path: str, output_path: str) -> bool:
    """
    Process a single patch: add monthly median bands and save.
    
    Parameters:
    -----------
    patch_path : str
        Path to input patch file
    output_path : str
        Path to save enhanced patch
        
    Returns:
    --------
    bool : True if successful, False otherwise
    """
    try:
        patch_filename = Path(patch_path).name
        
        # Extract date from filename
        obs_date = extract_date_from_filename(patch_filename)
        month = obs_date.month
        
        print(f"  Processing: {patch_filename}")
        print(f"  Observation date: {obs_date.strftime('%Y-%m-%d')} (month {month})")
        
        # Get monthly median path
        median_path = get_monthly_median_path(month)
        print(f"  Using median: {Path(median_path).name}")
        
        # Read existing patch
        with rasterio.open(patch_path) as patch_src:
            patch_data = patch_src.read()
            patch_profile = patch_src.profile.copy()
            patch_bounds = patch_src.bounds
            patch_transform = patch_src.transform
            patch_shape = (patch_src.height, patch_src.width)
            
            # Get band descriptions from original patch
            original_bands = []
            for i in range(1, patch_src.count + 1):
                desc = patch_src.get_band_description(i)
                original_bands.append(desc if desc else f"Band{i}")
            
            print(f"  Original patch: {patch_data.shape[0]} bands, shape {patch_data.shape[1:]}") 
        
        # Extract corresponding region from monthly median
        median_data = extract_median_patch(median_path, patch_bounds, patch_transform, patch_shape)
        print(f"  Median patch: {median_data.shape[0]} bands, shape {median_data.shape[1:]}")
        
        # Check for nodata in median
        median_nodata = (median_data == 0)
        median_nodata_pct = np.sum(median_nodata) / median_data.size * 100
        print(f"  Median nodata percentage: {median_nodata_pct:.2f}%")
        
        # Combine original patch and median bands
        combined_data = np.vstack([patch_data, median_data])
        print(f"  Combined: {combined_data.shape[0]} bands")
        
        # Update profile for combined data
        patch_profile.update({
            'count': combined_data.shape[0],
            'compress': 'lzw'
        })
        
        # Save combined patch
        with rasterio.open(output_path, 'w', **patch_profile) as dst:
            dst.write(combined_data)
            
            # Set band descriptions
            band_idx = 1
            for band_name in original_bands:
                dst.set_band_description(band_idx, f"{band_name}_obs")
                band_idx += 1
            
            # Add descriptions for median bands
            with rasterio.open(median_path) as median_src:
                for i in range(1, median_src.count + 1):
                    desc = median_src.get_band_description(i)
                    if not desc:
                        desc = f"Band{i}"
                    dst.set_band_description(band_idx, f"{desc}_month{month}_median")
                    band_idx += 1
        
        print(f"  ✓ Saved enhanced patch: {Path(output_path).name}")
        return True
        
    except Exception as e:
        print(f"  ✗ Error processing {patch_filename}: {e}")
        import traceback
        traceback.print_exc()
        return False

# === Main Processing ===
def main():
    print("=" * 70)
    print("Add Monthly Median Composites to Patches")
    print("=" * 70)
    
    # Create output directory
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir.absolute()}")
    
    # Check if monthly medians directory exists
    medians_dir = Path(MONTHLY_MEDIANS_DIR)
    if not medians_dir.exists():
        print(f"\n✗ Error: Monthly medians directory not found: {medians_dir.absolute()}")
        print("Please ensure monthly median composites are available.")
        return
    
    # List available monthly medians
    median_files = sorted(glob.glob(str(medians_dir / "s2_median_month*.tif")))
    if not median_files:
        print(f"\n✗ Error: No monthly median files found in {medians_dir}")
        print("Expected format: s2_median_month1.tif, s2_median_month2.tif, etc.")
        return
    
    print(f"\nFound {len(median_files)} monthly median composites:")
    for mf in median_files:
        print(f"  - {Path(mf).name}")
    
    # Get all patch files
    patches_dir = Path(PATCHES_DIR)
    if not patches_dir.exists():
        print(f"\n✗ Error: Patches directory not found: {patches_dir.absolute()}")
        return
    
    patch_files = sorted(glob.glob(str(patches_dir / "patch_*.tif")))
    if not patch_files:
        print(f"\n✗ Error: No patch files found in {patches_dir}")
        return
    
    print(f"\nFound {len(patch_files)} patches to process\n")
    
    # Process each patch
    successful = 0
    failed = 0
    
    for i, patch_path in enumerate(patch_files, 1):
        print(f"[{i}/{len(patch_files)}]")
        
        patch_filename = Path(patch_path).name
        output_path = output_dir / patch_filename
        
        # Skip if already processed
        if output_path.exists():
            print(f"  ⊙ Already processed: {patch_filename}")
            successful += 1
            print()
            continue
        
        # Process the patch
        success = process_patch(patch_path, str(output_path))
        
        if success:
            successful += 1
        else:
            failed += 1
        
        print()
    
    # Summary
    print("=" * 70)
    print("=== Summary ===")
    print(f"Total patches: {len(patch_files)}")
    print(f"Successfully processed: {successful}")
    print(f"Failed: {failed}")
    print(f"\nEnhanced patches saved to: {output_dir.absolute()}")
    print("=" * 70)

if __name__ == "__main__":
    main()


