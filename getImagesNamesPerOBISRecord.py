# =====================================================================
# === Configuration 
# =====================================================================
# HLS (Harmonized Landsat Sentinel-2) coverage parameters
TEMPORAL_WINDOW_DAYS = 3  # Search +/- 3 days from observation
SPATIAL_BUFFER_KM = 50  # Buffer around point for spatial coverage
MAX_CLOUD_COVER = 5.0  # Maximum cloud cover percentage (0-100)
# =====================================================================

import pandas as pd
from datetime import datetime, timedelta
import requests
from typing import List, Dict, Tuple
import time
import json
import hashlib
from pathlib import Path

# Load df from csv
df = pd.read_csv("kbrevis_bloom_records_obis.csv")

# limit to records with eventDate after launch of HLS (2013-04-11 for Landsat 8)
df = df[pd.to_datetime(df['eventDate'], errors='coerce', utc=True) > pd.to_datetime("2013-04-11", utc=True)]


# Copernicus Data Space Ecosystem API endpoint
CATALOG_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CACHE_FILE = ".sentinel2_search_cache.json"

# Load cache from disk
def load_cache():
    """Load the search cache from disk."""
    cache_path = Path(CACHE_FILE)
    if cache_path.exists():
        try:
            with open(cache_path, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}
    return {}

def save_cache(cache):
    """Save the search cache to disk."""
    try:
        with open(CACHE_FILE, 'w') as f:
            json.dump(cache, f, indent=2)
    except IOError as e:
        print(f"Warning: Could not save cache: {e}")

def get_cache_key(lat: float, lon: float, date: str, temporal_window: int, buffer_km: float) -> str:
    """Generate a cache key for the search parameters."""
    # Create a unique key based on search parameters
    key_string = f"{lat:.6f}_{lon:.6f}_{date}_{temporal_window}_{buffer_km}"
    return hashlib.md5(key_string.encode()).hexdigest()

# Initialize cache
search_cache = load_cache()

def search_hls_images(
    lat: float,
    lon: float,
    date: str,
    temporal_window: int = TEMPORAL_WINDOW_DAYS,
    buffer_km: float = SPATIAL_BUFFER_KM
) -> List[Dict]:
    """
    Search for HLS (Harmonized Landsat Sentinel-2) images near a given location and time.
    Uses a disk-based cache to avoid redundant API calls in subsequent runs.
    
    Parameters:
    -----------
    lat : float
        Latitude of observation
    lon : float
        Longitude of observation
    date : str
        Date of observation (YYYY-MM-DD format)
    temporal_window : int
        Days before/after to search
    buffer_km : float
        Spatial buffer in kilometers
        
    Returns:
    --------
    List[Dict] : List of matching HLS products
    """
    # Check cache first
    cache_key = get_cache_key(lat, lon, date, temporal_window, buffer_km)
    if cache_key in search_cache:
        return search_cache[cache_key]
    
    try:
        obs_date = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        # Try alternative date formats
        try:
            obs_date = datetime.strptime(date, "%Y/%m/%d")
        except ValueError:
            return []
    
    start_date = obs_date - timedelta(days=temporal_window)
    end_date = obs_date + timedelta(days=temporal_window)
    
    # Convert buffer to degrees (approximate)
    buffer_deg = buffer_km / 111.0  # 1 degree ≈ 111 km
    
    # Build OData query for Sentinel-2 Level-2A
    # Simplified query without cloud cover filter (can filter results later)
    filter_query = (
        f"Collection/Name eq 'SENTINEL-2' "
        f"and contains(Name,'MSIL2A') "
        f"and ContentDate/Start ge {start_date.strftime('%Y-%m-%dT00:00:00.000Z')} "
        f"and ContentDate/Start le {end_date.strftime('%Y-%m-%dT23:59:59.999Z')} "
        f"and OData.CSC.Intersects(area=geography'SRID=4326;POINT({lon} {lat})')"
    )
    
    params = {
        "$filter": filter_query,
        "$top": 100,  # Max results
        "$orderby": "ContentDate/Start asc",
        "$expand": "Attributes"  # Expand to include attributes like cloud cover
    }
    
    try:
        response = requests.get(
            CATALOG_URL,
            params=params,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            results = data.get('value', [])
            # Cache the results
            search_cache[cache_key] = results
            save_cache(search_cache)
            return results
        else:
            print(f"API Error: {response.status_code}")
            return []
            
    except requests.exceptions.RequestException as e:
        print(f"Request error: {e}")
        return []

def calculate_temporal_distance(obs_date: str, image_date: str) -> float:
    """Calculate temporal distance in days between observation and image."""
    try:
        obs = datetime.strptime(obs_date, "%Y-%m-%d")
        # Handle various ISO format variations
        img_str = image_date.replace('Z', '').split('.')[0]  # Remove Z and milliseconds
        img = datetime.fromisoformat(img_str)
        return abs((img - obs).total_seconds() / 86400)
    except Exception as e:
        print(f"    Date parsing error: {e} (obs: {obs_date}, img: {image_date})")
        return float('inf')

def get_cloud_cover(image: Dict) -> float:
    """Extract cloud cover percentage from image metadata."""
    try:
        # Debug: print structure of first few images
        # Uncomment to see the actual structure
        # print(f"    DEBUG - Image keys: {image.keys()}")
        # if 'Attributes' in image:
        #     print(f"    DEBUG - Attributes: {image['Attributes']}")
        
        # Try different possible locations for cloud cover
        # Option 1: Direct in Attributes array
        attributes = image.get('Attributes', [])
        if isinstance(attributes, list):
            for attr in attributes:
                if isinstance(attr, dict) and attr.get('Name') == 'cloudCover':
                    return float(attr.get('Value', 100.0))
        
        # Option 2: In a nested structure
        if isinstance(attributes, dict):
            cloud_cover = attributes.get('cloudCover')
            if cloud_cover is not None:
                return float(cloud_cover)
        
        # Option 3: Direct property
        if 'cloudCover' in image:
            return float(image['cloudCover'])
        
        # Option 4: In ContentDate or other metadata
        content_date = image.get('ContentDate', {})
        if isinstance(content_date, dict) and 'cloudCover' in content_date:
            return float(content_date['cloudCover'])
        
        return 100.0  # Default to 100% if not found
    except Exception as e:
        # print(f"    DEBUG - Cloud cover extraction error: {e}")
        return 100.0

def find_best_match(images: List[Dict], obs_date: str, max_cloud_cover: float = 50.0) -> Dict:
    """Find the image with the smallest temporal distance to observation and acceptable cloud cover."""
    if not images:
        return None
    
    # Filter by cloud cover first
    low_cloud_images = [img for img in images if get_cloud_cover(img) <= max_cloud_cover]
    
    if not low_cloud_images:
        print(f"    Warning: No images with cloud cover <= {max_cloud_cover}%, skipping record")
        return None
    
    best_image = min(
        low_cloud_images,
        key=lambda x: calculate_temporal_distance(
            obs_date,
            x.get('ContentDate', {}).get('Start', '')
        )
    )
    return best_image

# === Main Processing ===
print(f"Processing {len(df)} K. brevis bloom records...")
print(f"Temporal window: ±{TEMPORAL_WINDOW_DAYS} days")
print(f"Spatial buffer: {SPATIAL_BUFFER_KM} km")
print(f"Max cloud cover: {MAX_CLOUD_COVER}%")
print(f"Using Sentinel-2 Level-2A (30m resolution)")
print(f"Cache loaded: {len(search_cache)} entries from {CACHE_FILE}\n")

results = []

for idx, row in df.iterrows():
    # if idx > 30: # Limit for testing; TODO: remove or adjust as needed
    #     break
    # Extract location and date
    lat = row.get('decimalLatitude') or row.get('latitude')
    lon = row.get('decimalLongitude') or row.get('longitude')
    date = row.get('eventDate') or row.get('date')
    
    if pd.isna(lat) or pd.isna(lon) or pd.isna(date):
        print(f"Record {idx}: Missing data, skipping...")
        continue
    
    # Convert date to string if it's a timestamp
    if isinstance(date, pd.Timestamp):
        date = date.strftime("%Y-%m-%d")
    else:
        date = str(date).split('T')[0]  # Handle ISO format
    
    print(f"Record {idx}: Searching near ({lat}, {lon}) on {date}...")
    
    # Search for HLS/Sentinel-2 images
    images = search_hls_images(lat, lon, date)
    
    if images:
        best_match = find_best_match(images, date, max_cloud_cover=MAX_CLOUD_COVER)
        
        if best_match:  # Only add row if we found an acceptable match
            temporal_diff = calculate_temporal_distance(
                date,
                best_match.get('ContentDate', {}).get('Start', '')
            )
            cloud_cover = get_cloud_cover(best_match)
            
            results.append({
                'record_id': idx,
                'observation_date': date,
                'observation_lat': lat,
                'observation_lon': lon,
                'num_images_found': len(images),
                'best_match_id': best_match.get('Id'),
                'best_match_name': best_match.get('Name'),
                'best_match_date': best_match.get('ContentDate', {}).get('Start'),
                'temporal_difference_days': round(temporal_diff, 2),
                'cloud_cover_percentage': round(cloud_cover, 2),
                'download_url': f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products({best_match.get('Id')})/$value"
            })
            print(f"  ✓ Found {len(images)} images, best match: {temporal_diff:.2f} days, {cloud_cover:.1f}% clouds")
        else:
            print(f"  ✗ Found {len(images)} images but none with acceptable cloud cover")
    else:
        print(f"  ✗ No matching images found")
    
    # Rate limiting - be nice to the API
    time.sleep(0.5)

# Create results dataframe
results_df = pd.DataFrame(results)

# Save results
output_file = "sentinel2_images_per_obis_record.csv"
results_df.to_csv(output_file, index=False)
print(f"\n✓ Results saved to {output_file}")

# Summary statistics
print("\n=== Summary ===")
print(f"Total records processed: {len(results_df)}")
print(f"Records with matches: {(results_df['num_images_found'] > 0).sum()}")
print(f"Total images identified: {results_df['num_images_found'].sum()}")
if (results_df['temporal_difference_days'].notna()).any():
    print(f"Average temporal difference: {results_df['temporal_difference_days'].mean():.2f} days")
    print(f"Median temporal difference: {results_df['temporal_difference_days'].median():.2f} days")
if (results_df['cloud_cover_percentage'].notna()).any():
    print(f"Average cloud cover: {results_df['cloud_cover_percentage'].mean():.2f}%")
    print(f"Median cloud cover: {results_df['cloud_cover_percentage'].median():.2f}%")
