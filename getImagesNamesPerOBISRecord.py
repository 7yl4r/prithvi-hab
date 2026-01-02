# =====================================================================
# === Configuration 
# =====================================================================
# HLS (Harmonized Landsat Sentinel-2) coverage parameters
TEMPORAL_WINDOW_DAYS = 3  # Search +/- 3 days from observation
SPATIAL_BUFFER_KM = 50  # Buffer around point for spatial coverage
# =====================================================================

import pandas as pd
from datetime import datetime, timedelta
import requests
from typing import List, Dict, Tuple
import time

# Load df from csv
df = pd.read_csv("kbrevis_bloom_records_obis.csv")

# limit to records with eventDate after launch of HLS (2013-04-11 for Landsat 8)
df = df[pd.to_datetime(df['eventDate'], errors='coerce', utc=True) > pd.to_datetime("2013-04-11", utc=True)]


# Copernicus Data Space Ecosystem API endpoint
CATALOG_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"

def search_hls_images(
    lat: float,
    lon: float,
    date: str,
    temporal_window: int = TEMPORAL_WINDOW_DAYS,
    buffer_km: float = SPATIAL_BUFFER_KM
) -> List[Dict]:
    """
    Search for HLS (Harmonized Landsat Sentinel-2) images near a given location and time.
    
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
        "$orderby": "ContentDate/Start asc"
    }
    
    try:
        response = requests.get(
            CATALOG_URL,
            params=params,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            return data.get('value', [])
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

def find_best_match(images: List[Dict], obs_date: str) -> Dict:
    """Find the image with the smallest temporal distance to observation."""
    if not images:
        return None
    
    best_image = min(
        images,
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
print(f"Using Sentinel-2 Level-2A (30m resolution)\n")

results = []

for idx, row in df.iterrows():
    if idx > 10: 
        break  # TODO: remove after testing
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
    
    # Debug: show first image structure if found
    # if images and idx < 3:  # Only for first few records
    #     print(f"    DEBUG - Sample image data: {images[0]}")
    
    if images:
        best_match = find_best_match(images, date)
        temporal_diff = calculate_temporal_distance(
            date,
            best_match.get('ContentDate', {}).get('Start', '')
        )
        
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
            'download_url': f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products({best_match.get('Id')})/$value"
        })
        print(f"  ✓ Found {len(images)} images, best match: {temporal_diff:.2f} days difference")
    else:
        results.append({
            'record_id': idx,
            'observation_date': date,
            'observation_lat': lat,
            'observation_lon': lon,
            'num_images_found': 0,
            'best_match_id': None,
            'best_match_name': None,
            'best_match_date': None,
            'temporal_difference_days': None,
            'download_url': None
        })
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
print(f"Records without matches: {(results_df['num_images_found'] == 0).sum()}")
if (results_df['temporal_difference_days'].notna()).any():
    print(f"Average temporal difference: {results_df['temporal_difference_days'].mean():.2f} days")
    print(f"Median temporal difference: {results_df['temporal_difference_days'].median():.2f} days")